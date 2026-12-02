from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

# Field dạng danh sách: fact mới được GỘP (union) thay vì ghi đè, vì người dùng thường
# nhắc style/sở thích rải rác ở nhiều câu khác nhau.
LIST_FIELDS = {"response_style", "interests"}

PROFILE_HEADER = "# User Profile\n"


def estimate_tokens(text: str) -> int:
    """Ước lượng token: ~4 ký tự / token, 0 cho chuỗi rỗng. Dùng chung cho mọi agent."""

    stripped = (text or "").strip()
    if not stripped:
        return 0
    return max(1, math.ceil(len(stripped) / 4))


@dataclass
class UserProfileStore:
    """Lưu `User.md` cho từng user dưới `root_dir/<slug>/User.md`."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        raw = user_id or ""
        slug = re.sub(r"[^A-Za-z0-9_-]", "_", raw)
        if not slug.strip("_-"):
            raise ValueError(f"Unsafe or empty user id: {user_id!r}")
        if slug != raw:
            # ID đã bị làm sạch → thêm hash để hai ID khác nhau không dùng chung một file.
            slug = f"{slug}-{hashlib.sha1(raw.encode('utf-8')).hexdigest()[:8]}"
        root = Path(self.root_dir).resolve()
        path = (root / slug / "User.md").resolve()
        if not path.is_relative_to(root):  # chốt chặn cuối, phòng path traversal
            raise ValueError(f"User path escapes profile root: {user_id!r}")
        return path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        # newline="" để Windows không đổi \n thành \r\n → file_size khớp số byte UTF-8.
        with path.open("w", encoding="utf-8", newline="") as handle:
            handle.write(content)
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        current = self.read_text(user_id)
        if not search_text or search_text not in current:
            return False
        self.write_text(user_id, current.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0

    # ---- helper có cấu trúc (thêm mới, không thuộc interface bắt buộc) ----

    def facts(self, user_id: str) -> dict[str, str]:
        return parse_profile(self.read_text(user_id))

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> bool:
        """Ghi fact vào `User.md`: field đơn ghi đè (correction), field danh sách gộp lại.

        Trả True nếu file thay đổi. Giữ nguyên các dòng không phải fact.
        """

        if not updates:
            return False
        current = self.read_text(user_id)
        lines = current.splitlines() if current else [PROFILE_HEADER.strip(), ""]
        existing = parse_profile(current)
        for key, value in updates.items():
            if key in LIST_FIELDS and existing.get(key):
                value = merge_list_values(existing[key], value)
            new_line = f"- {key}: {value}"
            for index, line in enumerate(lines):
                if line.startswith(f"- {key}: "):
                    lines[index] = new_line
                    break
            else:
                lines.append(new_line)
            existing[key] = value
        content = "\n".join(lines) + "\n"
        if content == current:
            return False
        self.write_text(user_id, content)
        return True

    def remove_fact(self, user_id: str, key: str) -> bool:
        current = self.read_text(user_id)
        lines = current.splitlines()
        kept = [line for line in lines if not line.startswith(f"- {key}: ")]
        if len(kept) == len(lines):
            return False
        self.write_text(user_id, "\n".join(kept) + "\n")
        return True

    # ---- Bonus B2: metadata cho memory decay (file riêng, không nằm trong prompt) ----

    def meta_path(self, user_id: str) -> Path:
        return self.path_for(user_id).with_name("memory_meta.json")

    def read_meta(self, user_id: str) -> dict[str, dict[str, object]]:
        path = self.meta_path(user_id)
        if not path.exists():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    def write_meta(self, user_id: str, meta: dict[str, dict[str, object]]) -> None:
        path = self.meta_path(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")

    def touch_facts(self, user_id: str, updates: dict[str, str], now: float) -> None:
        """Ghi nhận fact vừa được nhắc: tăng `mentions`, cập nhật `last_seen`.

        Giá trị đổi (correction) → đếm lại từ 1, vì fact mới chưa được củng cố.
        """

        meta = self.read_meta(user_id)
        facts = self.facts(user_id)
        for key in updates:
            value = facts.get(key, updates[key])
            entry = meta.get(key)
            if entry and entry.get("value") == value and not entry.get("archived"):
                entry["mentions"] = int(entry.get("mentions", 0)) + 1
                entry["last_seen"] = now
            else:
                meta[key] = {"value": value, "mentions": 1, "last_seen": now}
        self.write_meta(user_id, meta)

    def apply_decay(self, user_id: str, now: float, decay_days: float, protected: set[str]) -> list[str]:
        """Xoá khỏi User.md các fact quá hạn; trả danh sách field đã bị quên."""

        if decay_days <= 0:
            return []
        meta = self.read_meta(user_id)
        expired = decayed_fields(meta, now, decay_days, protected)
        for key in expired:
            self.remove_fact(user_id, key)
            meta[key]["archived"] = True
        if expired:
            self.write_meta(user_id, meta)
        return expired


SECONDS_PER_DAY = 86400.0


def decayed_fields(meta: dict[str, dict[str, object]], now: float, decay_days: float, protected: set[str]) -> list[str]:
    """Fact hết hạn khi `tuổi (ngày) > decay_days × số lần được nhắc`.

    Nhắc càng nhiều → sống càng lâu (frequency), lâu không nhắc → bị quên (recency).
    Field trong `protected` (vd tên) không bao giờ decay.
    """

    expired = []
    for key, entry in sorted(meta.items()):
        if key in protected or entry.get("archived"):
            continue
        age_days = (now - float(entry.get("last_seen", now))) / SECONDS_PER_DAY
        if age_days > decay_days * max(int(entry.get("mentions", 1)), 1):
            expired.append(key)
    return expired


def parse_profile(text: str) -> dict[str, str]:
    """Đọc các dòng `- key: value` trong User.md / summary thành dict."""

    facts: dict[str, str] = {}
    for line in (text or "").splitlines():
        match = re.match(r"^- ([a-z_]+): (.+)$", line.strip())
        if match:
            facts[match.group(1)] = match.group(2).strip()
    return facts


def merge_list_values(old: str, new: str) -> str:
    items: list[str] = []
    for part in [*old.split(","), *new.split(",")]:
        part = part.strip()
        if part and part.casefold() not in {x.casefold() for x in items}:
            items.append(part)
    if any(x.casefold() == "3 bullet" for x in items):
        items = [x for x in items if x.casefold() != "bullet"]
    return ", ".join(items)


# ---------------------------------------------------------------------------
# Trích fact
# ---------------------------------------------------------------------------

_QUESTION_TAIL = re.compile(r"(là gì|là ai|ở đâu|thế nào|bao nhiêu|không|chưa)\s*[.!]*$", re.IGNORECASE)
_NEGATION = ("không còn", "không sống", "không phải", "chứ không", "trước đó", "lúc trước", "từng ở", "đừng")
_LOCATION_NOISE = ("họp", "công tác", "đùa", "du lịch", "ghé qua")
_PROFESSION_NOISE = ("đùa", "không còn", "đừng", "không phải", "thông tin cũ", "nghề cũ")
_PROFESSION = re.compile(
    r"(?:làm|là|sang)\s+((?:[A-Za-z][A-Za-z+.-]*\s+){0,3}?"
    r"(?:engineer|manager|developer|scientist|designer|analyst|researcher|architect))\b",
    re.IGNORECASE,
)
_NAME = re.compile(r"\btên (?:mình |của mình |tôi |em )?là\s+([^,.!?;:()]+)", re.IGNORECASE)
_DRINK = re.compile(r"đồ uống yêu thích(?: của mình)?(?: vẫn)? là\s+([^,.!?;]+)", re.IGNORECASE)
# (?<!đồ ) để "đồ uống yêu thích" (danh từ) không bị hiểu là động từ "uống <món>".
_DRINK_VERB = re.compile(r"(?<!đồ )\b(?:vẫn |hay |thích )?uống\s+(.+?)(?:\s+(?:như cũ|nhưng|mỗi|mỗi ngày|vào)\b|[,.!?;]|$)", re.IGNORECASE)
_FOOD = re.compile(r"món (?:ăn )?(?:yêu thích|ruột)(?: của mình)?(?: vẫn)? là\s+([^,.!?;]+)", re.IGNORECASE)
_PET = re.compile(r"\bnuôi (?:một |1 |hai |2 )?(?:bé |con |chú |em )?([^\W\d_]+(?: tên [^\W\d_]+)?)", re.IGNORECASE)
_STYLE_TRIGGERS = ("trả lời", "style", "giải thích", "trình bày")
_STYLE_KEYWORDS = ("ngắn gọn", "3 bullet", "bullet", "rõ ý", "có cấu trúc", "ví dụ thực tế", "ví dụ thực chiến", "trade-off")
_TECH_TERMS = ("Python", "AI", "MLOps", "RAG", "LangGraph", "LLM")
_QUESTION_VALUES = {"gì", "ai", "đâu", "nào", "gì vậy"}


def _is_question(sentence: str) -> bool:
    text = sentence.strip()
    return text.endswith("?") or bool(_QUESTION_TAIL.search(text))


def _clauses(sentence: str) -> list[str]:
    parts = re.split(r"[,;]|\bnhưng\b|\bchứ\b", sentence)
    return [p.strip() for p in parts if p and p.strip()]


def _extract_location(sentence: str) -> str | None:
    text = normalize_text(sentence)
    chosen = None
    for location, pos in find_known_locations(text):
        prefix = text[:pos].casefold()
        # Chỉ coi là nơi ở khi đứng ngay sau "ở"/"tại" (vd: "đang ở Huế", "sống ở Huế").
        if not re.search(r"(?:\bở|\btại)\s*$", prefix):
            continue
        window = prefix[-20:]
        if any(neg in window for neg in _NEGATION):  # "không còn ở Đà Nẵng"
            continue
        clause_end = re.split(r"[,;.]", text[pos:], maxsplit=1)[0].casefold()
        if any(noise in clause_end for noise in _LOCATION_NOISE):  # "ở Hà Nội để đi họp"
            continue
        chosen = location  # lấy địa danh hợp lệ cuối cùng trong câu
    return chosen


def _extract_name(sentence: str) -> str | None:
    match = _NAME.search(sentence)
    if not match:
        return None
    words = []
    for word in match.group(1).split():
        if word[:1].isupper():
            words.append(word)
        else:
            break
    return " ".join(words) or None


def _extract_profession(sentence: str) -> str | None:
    chosen = None
    for clause in _clauses(sentence):
        lowered = clause.casefold()
        if any(noise in lowered for noise in _PROFESSION_NOISE):
            continue
        for match in _PROFESSION.finditer(clause):
            chosen = match.group(1).strip()
    return chosen


def _clean_value(value: str) -> str | None:
    value = value.strip().strip("\"'")
    if not value or value.casefold() in _QUESTION_VALUES:
        return None
    return value


# ---- Bonus B1: độ tin cậy (confidence) của từng câu ----
# Câu mơ hồ / dự định / giả định → tin cậy thấp; câu khẳng định rõ hoặc đính chính → cao.
HEDGE_MARKERS = (
    "chắc là", "có lẽ", "hình như", "có thể sẽ", "dự định", "định chuyển", "sắp chuyển",
    "đang cân nhắc", "biết đâu", "không chắc",
)
# Không dùng "nếu": dataset có "Nếu bạn giải thích, hãy trả lời ngắn gọn" và "... nếu cần" — vẫn là
# fact/sở thích ổn định; đưa "nếu" vào làm B1 bỏ nhầm 2 fact thật (đã đo bằng `--bonus`).
STRONG_MARKERS = (
    "giờ mình", "hiện tại", "hiện ở", "đính chính", "từ tuần này", "nhớ là", "chắc chắn",
    "vẫn là", "vẫn ở",
)
DEFAULT_CONFIDENCE = 0.8
LOW_CONFIDENCE = 0.4
HIGH_CONFIDENCE = 0.95


def fact_confidence(sentence: str) -> float:
    """Điểm tin cậy 0–1 cho fact trích từ một câu (heuristic theo từ khoá)."""

    lowered = normalize_text(sentence).casefold()
    if any(marker in lowered for marker in HEDGE_MARKERS):
        return LOW_CONFIDENCE
    if any(marker in lowered for marker in STRONG_MARKERS):
        return HIGH_CONFIDENCE
    return DEFAULT_CONFIDENCE


def extract_profile_candidates(message: str) -> dict[str, tuple[str, float]]:
    """Như `extract_profile_updates` nhưng trả thêm độ tin cậy: `{key: (value, confidence)}`.

    Trong cùng một message, câu sau ghi đè câu trước (correction), trừ khi câu sau mơ hồ
    (tin cậy thấp) mà đã có giá trị từ câu chắc chắn hơn.
    """

    facts: dict[str, tuple[str, float]] = {}
    styles: list[str] = []
    interests: list[str] = []
    style_conf = interest_conf = 0.0

    def put(key: str, value: str | None, confidence: float) -> None:
        if not value:
            return
        if key in facts and confidence < 0.5 <= facts[key][1]:
            return
        facts[key] = (value, confidence)

    for sentence in split_sentences(message):
        if _is_question(sentence):
            continue
        lowered = sentence.casefold()
        confidence = fact_confidence(sentence)

        put("location", _extract_location(sentence), confidence)
        put("name", _extract_name(sentence), confidence)
        put("profession", _extract_profession(sentence), confidence)

        for pattern, key in ((_DRINK, "favorite_drink"), (_FOOD, "favorite_food")):
            match = pattern.search(sentence)
            if match:
                put(key, _clean_value(match.group(1)), confidence)
        if "favorite_drink" not in facts and "không uống" not in lowered:
            match = _DRINK_VERB.search(sentence)
            if match:
                put("favorite_drink", _clean_value(match.group(1)), confidence)

        match = _PET.search(sentence)
        if match and "không nuôi" not in lowered:
            put("pet", _clean_value(match.group(1)), confidence)

        if any(trigger in lowered for trigger in _STYLE_TRIGGERS):
            for keyword in _STYLE_KEYWORDS:
                if keyword in lowered and keyword not in styles:
                    styles.append(keyword)
                    style_conf = max(style_conf, confidence)

        # Câu có ý "thích/quan tâm" khẳng định → lấy thuật ngữ ở mọi mệnh đề KHÔNG phủ định
        # ("không thích Java, thích Python, AI" → Python, AI).
        positive = re.sub(r"không thích", "", lowered)
        has_interest = "thích" in positive or "quan tâm" in positive
        for clause in _clauses(sentence) if has_interest else []:
            if "không thích" in clause.casefold():
                continue
            for term in _TECH_TERMS:
                if re.search(rf"(?<!\w){re.escape(term)}(?!\w)", clause) and term not in interests:
                    interests.append(term)
                    interest_conf = max(interest_conf, confidence)

    if styles:
        if "3 bullet" in styles and "bullet" in styles:
            styles.remove("bullet")
        facts["response_style"] = (", ".join(styles), style_conf)
    if interests:
        facts["interests"] = (", ".join(interests), interest_conf)
    return facts


def extract_profile_updates(message: str) -> dict[str, str]:
    """Chuyển lời người dùng thành fact ổn định (key theo `PROFILE_FIELDS`).

    - Bỏ câu hỏi.
    - Nơi ở: chỉ nhận địa danh đứng sau "ở/tại", bỏ phủ định ("không còn ở") và nhiễu ("đi họp").
    - Nghề: bỏ mệnh đề chứa "đùa", "không còn", "đừng" → correction tự nhiên ghi đè fact cũ.
    - Style/sở thích: trả về danh sách từ khoá, khi ghi hồ sơ sẽ được gộp.
    Độ tin cậy (bonus B1) xem `extract_profile_candidates`; hàm này trả mọi fact tìm được.
    """

    return {key: value for key, (value, _confidence) in extract_profile_candidates(message).items()}


# ---------------------------------------------------------------------------
# Trả lời offline từ fact (dùng chung cho Baseline và Advanced)
# ---------------------------------------------------------------------------

# Từ khoá trong câu hỏi → field cần trả lời. Thứ tự = thứ tự in ra.
_FIELD_CUES: dict[str, tuple[str, ...]] = {
    "name": ("tên", "là ai", "về mình"),
    "location": ("ở đâu", "nơi ở", "sống", "còn ở", "đang ở"),
    "profession": ("nghề", "công việc", "làm gì"),
    "response_style": ("style", "kiểu trả lời", "cách trả lời", "trả lời như"),
    "interests": ("quan tâm", "sở thích", "thích gì"),
    "favorite_drink": ("đồ uống", "uống gì"),
    "favorite_food": ("món ăn", "ăn gì"),
    "pet": ("nuôi", "thú cưng", "con gì"),
}
_RECALL_VERBS = ("nhắc lại", "tóm tắt", "cho mình biết", "bạn biết", "bạn có biết")


def is_recall_request(message: str) -> bool:
    lowered = normalize_text(message).casefold()
    return "?" in lowered or any(verb in lowered for verb in _RECALL_VERBS) or bool(_QUESTION_TAIL.search(lowered))


def requested_fields(message: str) -> list[str]:
    lowered = normalize_text(message).casefold()
    return [key for key, cues in _FIELD_CUES.items() if any(cue in lowered for cue in cues)]


def compose_answer(message: str, facts: dict[str, str]) -> str:
    """Câu trả lời xác định (deterministic): chỉ nêu giá trị HIỆN TẠI của field được hỏi.

    Không liệt kê giá trị cũ → correction có ý nghĩa thật, không "ăn điểm" recall bằng cách
    nhắc cả Đà Nẵng lẫn Huế.
    """

    if not is_recall_request(message):
        return "Mình đã ghi nhận."
    fields = requested_fields(message)
    if not fields:
        return "Mình chưa rõ bạn muốn hỏi thông tin nào."
    parts = []
    for key in fields:
        label = PROFILE_FIELDS[key]
        value = facts.get(key)
        parts.append(f"{label}: {value}" if value else f"{label}: mình chưa có thông tin")
    return "; ".join(parts) + "."


# ---------------------------------------------------------------------------
# Compact memory
# ---------------------------------------------------------------------------

SUMMARY_NOTE_CHARS = 80


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Tóm tắt heuristic: fact ổn định (dòng `- key: value`) + vài ghi chú ngắn gần nhất.

    Message có role `summary` là summary cũ: fact và ghi chú của nó được kế thừa,
    fact mới hơn trong các message sau sẽ ghi đè (correction).
    """

    facts: dict[str, str] = {}
    notes: list[str] = []
    for message in messages:
        content = message.get("content", "")
        role = message.get("role", "")
        if role == "summary":
            for key, value in parse_profile(content).items():
                facts[key] = value
            notes.extend(line[2:] for line in content.splitlines() if line.startswith("* "))
            continue
        if role == "user":
            for key, value in extract_profile_updates(content).items():
                if key in LIST_FIELDS and facts.get(key):
                    value = merge_list_values(facts[key], value)
                facts[key] = value
        compact = normalize_text(content)
        if compact:
            snippet = compact if len(compact) <= SUMMARY_NOTE_CHARS else compact[:SUMMARY_NOTE_CHARS].rstrip() + "…"
            notes.append(f"{role}: {snippet}")
    lines = [f"- {key}: {value}" for key, value in facts.items()]
    lines += [f"* {note}" for note in notes[-max_items:]]
    return "\n".join(lines)


@dataclass
class CompactMemoryManager:
    """Giữ recent messages nguyên văn; khi vượt ngưỡng thì nén phần cũ vào summary."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _thread(self, thread_id: str) -> dict[str, object]:
        return self.state.setdefault(thread_id, {"messages": [], "summary": "", "compactions": 0})

    @staticmethod
    def _load(thread: dict[str, object]) -> int:
        messages = thread["messages"]
        return estimate_tokens(str(thread["summary"])) + sum(estimate_tokens(m["content"]) for m in messages)

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self._thread(thread_id)
        messages: list[dict[str, str]] = thread["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})
        keep = max(int(self.keep_messages), 0)
        if self._load(thread) <= self.threshold_tokens or len(messages) <= keep:
            return  # chưa vượt ngưỡng hoặc không có phần cũ để nén
        old = messages[: len(messages) - keep]
        recent = messages[len(messages) - keep:]
        source = ([{"role": "summary", "content": str(thread["summary"])}] if thread["summary"] else []) + old
        thread["summary"] = summarize_messages(source)
        thread["messages"] = recent
        thread["compactions"] = int(thread["compactions"]) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self.state.get(thread_id)
        if thread is None:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": [dict(m) for m in thread["messages"]],  # type: ignore[union-attr]
            "summary": str(thread["summary"]),
            "compactions": int(thread["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        return int(thread["compactions"]) if thread else 0
