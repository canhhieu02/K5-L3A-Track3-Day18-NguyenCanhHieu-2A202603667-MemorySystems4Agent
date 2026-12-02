from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Callable

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    compose_answer,
    estimate_tokens,
    extract_profile_candidates,
    parse_profile,
)
from model_provider import build_chat_model, input_tokens_from_usage, message_text

# Prompt hệ thống cho live mode (bonus B3). Được tính vào prompt token khi chạy live.
LIVE_SYSTEM_PROMPT = (
    "Bạn là trợ lý có bộ nhớ dài hạn. Trả lời tiếng Việt, ngắn gọn, dựa trên hồ sơ người dùng "
    "dưới đây. Hồ sơ là sự thật hiện tại: nếu hồ sơ khác lịch sử cũ thì ưu tiên hồ sơ, "
    "không nhắc lại giá trị cũ đã bị đính chính. Nếu không có thông tin thì nói chưa biết."
)


# Lỗi tạm thời đáng thử lại: hết lượt (429) và server quá tải / quá hạn (500, 503, 504).
_RATE_LIMIT_HINTS = (
    "ratelimit", "resourceexhausted", "toomanyrequests", "429", "quota",
    "servererror", "deadline", "unavailable", "500", "503", "504", "timeout",
)
_last_live_call = [0.0]


def configure_live_model(model, provider: str):
    """Tắt retry ngầm của SDK + đặt timeout, để `invoke_live` tự retry có thông báo.

    Lý do: lần chạy thử thật, Gemini trả 504 DEADLINE_EXCEEDED và SDK tự thử lại ngầm
    khiến lệnh treo >13 phút không in gì. Gemini đọc `max_retries`/`timeout` lúc gọi;
    `max_retries=1` nghĩa là chỉ gọi 1 lần (0 bị SDK hiểu là dùng mặc định).
    """

    timeout = float(os.getenv("LIVE_TIMEOUT", "60") or 60)
    if provider == "gemini":
        model.max_retries = 1
        model.timeout = timeout
    return model


def _is_rate_limit(error: Exception) -> bool:
    # Xét cả lớp cha (vd GoogleRateLimitError → ModelRateLimitError) và mã HTTP nếu có.
    names = " ".join(cls.__name__ for cls in type(error).__mro__)
    codes = f"{getattr(error, 'status_code', '')} {getattr(error, 'code', '')}"
    text = f"{names} {codes}".replace("_", "").casefold()
    return any(hint in text for hint in _RATE_LIMIT_HINTS)


def invoke_live(model, messages, label: str, sleep: Callable[[float], None] = time.sleep):
    """Gọi LLM với giãn cách tối thiểu (`LIVE_MIN_INTERVAL` giây) và tự thử lại khi bị rate limit.

    Gói free (Gemini/OpenRouter/Groq) giới hạn số request/phút → chờ 10, 20, 40, 80 s rồi thử lại.
    Lỗi khác (sai key, sai model…) báo ngay. Thông báo lỗi chỉ gồm provider/model + tên loại lỗi.
    """

    min_interval = float(os.getenv("LIVE_MIN_INTERVAL", "0") or 0)
    retries = int(os.getenv("LIVE_MAX_RETRIES", "4") or 0)
    for attempt in range(retries + 1):
        wait = _last_live_call[0] + min_interval - time.monotonic()
        if wait > 0:
            sleep(wait)
        _last_live_call[0] = time.monotonic()
        try:
            return model.invoke(messages)
        except Exception as error:
            if _is_rate_limit(error) and attempt < retries:
                delay = 10 * 2 ** attempt
                print(f"[live] rate limit ({type(error).__name__}), chờ {delay}s rồi thử lại...", flush=True)
                sleep(delay)
                continue
            raise RuntimeError(f"Live call failed ({label}): {type(error).__name__}") from None


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B: ba lớp memory + ba mở rộng bonus.

    Memory:
    1. within-session: recent messages trong `CompactMemoryManager`
    2. persistent: `state_dir/profiles/<user>/User.md` (đọc lại được sau khi tạo instance mới)
    3. compact: phần lịch sử cũ của thread được nén thành summary khi vượt ngưỡng

    Bonus:
    - B1: chỉ ghi fact có confidence >= `config.confidence_threshold` vào User.md
    - B2: memory decay khi đặt `MEMORY_DECAY_DAYS` > 0 (mặc định tắt); `self.clock` có thể thay để test
    - B3: live mode khi `config.live_mode` và không `force_offline`: LLM thật sinh câu trả lời,
      memory vẫn do code quản lý (extract → User.md → compact)
    """

    # Field cốt lõi không bao giờ bị decay (quên tên người dùng là lỗi nặng hơn giữ thừa).
    DECAY_PROTECTED = {"name"}

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        # thread_id công khai → các khoá nội bộ "<user>\x1f<thread>" (tách user dùng chung tên thread).
        self._thread_keys: dict[str, list[str]] = {}

        # B1 / B2
        self.confidence_threshold = float(self.config.confidence_threshold)
        self.decay_days = float(os.getenv("MEMORY_DECAY_DAYS", "0") or 0)
        self.clock: Callable[[], float] = time.time
        self.skipped_low_confidence: list[tuple[str, str, float]] = []
        self.decayed: list[tuple[str, str]] = []

        # B3: live mode chỉ bật khi được phép và có credentials.
        self.provider_input_tokens: dict[str, int] = {}
        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    # ------------------------------------------------------------------ API

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Trả `{"response": str, ...}`. Offline mặc định; live khi đã bật bonus B3."""

        if self.langchain_agent is not None and not self.force_offline:
            return self._run_turn(user_id, thread_id, message, live=True)
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return sum(self.thread_tokens.get(k, 0) for k in self._thread_keys.get(thread_id, []))

    def prompt_token_usage(self, thread_id: str) -> int:
        return sum(self.thread_prompt_tokens.get(k, 0) for k in self._thread_keys.get(thread_id, []))

    def provider_input_token_usage(self, thread_id: str) -> int:
        """Input token do provider báo về (chỉ có ở live mode)."""

        return sum(self.provider_input_tokens.get(k, 0) for k in self._thread_keys.get(thread_id, []))

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return sum(self.compact_memory.compaction_count(k) for k in self._thread_keys.get(thread_id, []))

    # ------------------------------------------------------------- internals

    def _key(self, user_id: str, thread_id: str) -> str:
        key = f"{user_id}\x1f{thread_id}"
        keys = self._thread_keys.setdefault(thread_id, [])
        if key not in keys:
            keys.append(key)
        return key

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        return self._run_turn(user_id, thread_id, message, live=False)

    def _update_profile(self, user_id: str, message: str) -> dict[str, str]:
        """Bước 1–2: trích fact, lọc theo confidence (B1), ghi User.md, cập nhật metadata (B2)."""

        accepted: dict[str, str] = {}
        for key, (value, confidence) in extract_profile_candidates(message).items():
            if confidence >= self.confidence_threshold:
                accepted[key] = value
            else:
                self.skipped_low_confidence.append((key, value, confidence))
        if accepted:
            self.profile_store.upsert_facts(user_id, accepted)
            if self.decay_days > 0:
                self.profile_store.touch_facts(user_id, accepted, self.clock())
        return accepted

    def _run_turn(self, user_id: str, thread_id: str, message: str, live: bool) -> dict[str, Any]:
        key = self._key(user_id, thread_id)

        # 0. (B2) Quên các fact đã quá hạn trước khi dùng hồ sơ.
        if self.decay_days > 0:
            for field_name in self.profile_store.apply_decay(user_id, self.clock(), self.decay_days, self.DECAY_PROTECTED):
                self.decayed.append((user_id, field_name))

        # 1-2. Trích fact ổn định → ghi vào User.md (field đơn ghi đè = correction).
        accepted = self._update_profile(user_id, message)

        # 3. Đưa câu user vào compact memory (có thể kích hoạt nén).
        self.compact_memory.append(key, "user", message)

        # 4. Đo prompt của lượt này: (system nếu live) + profile + summary + recent.
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, key)
        if live:
            prompt_tokens += estimate_tokens(LIVE_SYSTEM_PROMPT)
        self.thread_prompt_tokens[key] = self.thread_prompt_tokens.get(key, 0) + prompt_tokens

        # 5. Sinh câu trả lời.
        if live:
            response = self._live_response(user_id, key)
        else:
            response = self._offline_response(user_id, key, message)

        # 6. Lưu câu trả lời vào thread.
        self.compact_memory.append(key, "assistant", response)

        # 7. Token hội thoại: chỉ user + assistant của lượt này.
        self.thread_tokens[key] = self.thread_tokens.get(key, 0) + estimate_tokens(message) + estimate_tokens(response)
        return {
            "response": response,
            "prompt_tokens": prompt_tokens,
            "mode": "live" if live else "offline",
            "facts_saved": accepted,
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        context = self.compact_memory.context(thread_id)
        profile_tokens = estimate_tokens(self.profile_store.read_text(user_id))
        summary_tokens = estimate_tokens(str(context["summary"]))
        recent_tokens = sum(estimate_tokens(m["content"]) for m in context["messages"])  # type: ignore[union-attr]
        return profile_tokens + summary_tokens + recent_tokens

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        # Nguồn sự thật = User.md. Summary của thread chỉ bổ sung field hồ sơ chưa có.
        facts = parse_profile(str(self.compact_memory.context(thread_id)["summary"]))
        facts.update(self.profile_store.facts(user_id))
        return compose_answer(message, facts)

    def _live_messages(self, user_id: str, thread_id: str) -> list[tuple[str, str]]:
        """Prompt live = system + User.md + summary + recent (câu user hiện tại nằm cuối recent)."""

        context = self.compact_memory.context(thread_id)
        profile = self.profile_store.read_text(user_id).strip() or "(chưa có)"
        summary = str(context["summary"]).strip() or "(chưa có)"
        system = f"{LIVE_SYSTEM_PROMPT}\n\n## Hồ sơ người dùng (User.md)\n{profile}\n\n## Tóm tắt hội thoại cũ\n{summary}"
        messages: list[tuple[str, str]] = [("system", system)]
        for item in context["messages"]:  # type: ignore[union-attr]
            messages.append(("human" if item["role"] == "user" else "ai", item["content"]))
        return messages

    def _live_response(self, user_id: str, thread_id: str) -> str:
        label = f"{self.config.model.provider}/{self.config.model.model_name}"
        result = invoke_live(self.langchain_agent, self._live_messages(user_id, thread_id), label)
        usage = input_tokens_from_usage([result])
        if usage is not None:
            self.provider_input_tokens[thread_id] = self.provider_input_tokens.get(thread_id, 0) + usage
        return message_text(result).strip()

    def _maybe_build_langchain_agent(self):
        """Bonus B3: chat model của provider trong config (openai/anthropic/gemini/…).

        Thiết kế: LLM chỉ SINH câu trả lời; memory (extract → User.md → compact) vẫn do code
        quản lý → hành vi nhớ giống offline, dễ so sánh và không phụ thuộc tool-calling.
        """

        return configure_live_model(build_chat_model(self.config.model), self.config.model.provider)
