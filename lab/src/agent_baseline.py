from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import LIST_FIELDS, compose_answer, estimate_tokens, extract_profile_updates, merge_list_values
from model_provider import build_chat_model, input_tokens_from_usage, message_text

LIVE_SYSTEM_PROMPT = (
    "Bạn là trợ lý. Trả lời tiếng Việt, ngắn gọn, chỉ dựa trên lịch sử của cuộc trò chuyện này. "
    "Nếu không có thông tin thì nói chưa biết."
)


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A: chỉ có within-session memory.

    - Lịch sử lưu theo thread (RAM), không có `User.md`, không compact.
    - Mỗi lượt "đọc lại" toàn bộ lịch sử thread → prompt load tăng tuyến tính theo số lượt.
    - Thread mới = trí nhớ trống, kể cả cùng user.
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        # Gắn user vào khoá nội bộ để hai user lỡ dùng chung thread_id không đọc lịch sử của nhau.
        self._session_keys: dict[str, list[str]] = {}

        # Bonus B3: live mode chỉ bật khi được phép và có credentials.
        self.provider_input_tokens: dict[str, int] = {}
        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Trả `{"response": str, ...}`. Offline mặc định; live khi đã bật bonus B3."""

        key = self._key(user_id, thread_id)
        if self.langchain_agent is not None and not self.force_offline:
            return self._reply_live(key, message)
        return self._reply_offline(key, message)

    def provider_input_token_usage(self, thread_id: str) -> int:
        return sum(self.provider_input_tokens.get(k, 0) for k in self._session_keys.get(thread_id, []))

    def _reply_live(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})
        prompt_tokens = estimate_tokens(LIVE_SYSTEM_PROMPT) + sum(estimate_tokens(m["content"]) for m in session.messages)
        session.prompt_tokens_processed += prompt_tokens
        messages = [("system", LIVE_SYSTEM_PROMPT)] + [
            ("human" if m["role"] == "user" else "ai", m["content"]) for m in session.messages
        ]
        from agent_advanced import invoke_live  # helper gọi live dùng chung (giãn cách + retry)

        result = invoke_live(self.langchain_agent, messages, f"{self.config.model.provider}/{self.config.model.model_name}")
        usage = input_tokens_from_usage([result])
        if usage is not None:
            self.provider_input_tokens[thread_id] = self.provider_input_tokens.get(thread_id, 0) + usage
        response = message_text(result).strip()
        session.messages.append({"role": "assistant", "content": response})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "live"}

    def token_usage(self, thread_id: str) -> int:
        return sum(self.sessions[k].token_usage for k in self._session_keys.get(thread_id, []))

    def prompt_token_usage(self, thread_id: str) -> int:
        return sum(self.sessions[k].prompt_tokens_processed for k in self._session_keys.get(thread_id, []))

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _key(self, user_id: str, thread_id: str) -> str:
        key = f"{user_id}\x1f{thread_id}"
        keys = self._session_keys.setdefault(thread_id, [])
        if key not in keys:
            keys.append(key)
        return key

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        # Prompt = toàn bộ lịch sử thread, message hiện tại đã nằm trong đó đúng một lần.
        prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)
        session.prompt_tokens_processed += prompt_tokens

        # "Nhớ" = đọc lại các câu user trong CHÍNH thread này, theo thứ tự (câu sau ghi đè câu trước).
        facts: dict[str, str] = {}
        for item in session.messages:
            if item["role"] != "user":
                continue
            for key, value in extract_profile_updates(item["content"]).items():
                if key in LIST_FIELDS and facts.get(key):
                    value = merge_list_values(facts[key], value)
                facts[key] = value

        response = compose_answer(message, facts)
        session.messages.append({"role": "assistant", "content": response})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _maybe_build_langchain_agent(self):
        """Bonus B3: chat model của provider trong config; lịch sử thread do agent tự giữ."""

        from agent_advanced import configure_live_model

        return configure_live_model(build_chat_model(self.config.model), self.config.model.provider)
