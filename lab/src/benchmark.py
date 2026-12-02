from __future__ import annotations

import json
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


COLUMNS = [
    "Agent",
    "Agent tokens only",
    "Prompt tokens processed",
    "Cross-session recall",
    "Response quality",
    "Memory growth (bytes)",
    "Compactions",
]

QUALITY_FORMULA = (
    "quality = 5 × (0.7·recall + 0.2·length_ok + 0.1·no_dodge); "
    "length_ok = 1 nếu 10–300 ký tự, 0.5 nếu khác; no_dodge = 0 nếu câu trả lời chứa "
    "'chưa có thông tin'/'không biết', ngược lại 1; rỗng = 0"
)


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def recall_points(answer: str, expected: list[str]) -> float:
    """1 nếu có đủ mọi chuỗi kỳ vọng, 0.5 nếu có một phần, 0 nếu không có (hoặc expected rỗng)."""

    if not expected:
        return 0
    normalized = _norm(answer)
    hits = sum(1 for item in expected if _norm(item) in normalized)
    if hits == len(expected):
        return 1
    return 0.5 if hits else 0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Heuristic 0–5 (xem QUALITY_FORMULA). Không phải đánh giá ngữ nghĩa bởi model thật."""

    text = (answer or "").strip()
    if not text:
        return 0.0
    length_ok = 1.0 if 10 <= len(text) <= 300 else 0.5
    lowered = _norm(text)
    no_dodge = 0.0 if ("chưa có thông tin" in lowered or "không biết" in lowered) else 1.0
    score = 5 * (0.7 * recall_points(text, expected) + 0.2 * length_ok + 0.1 * no_dodge)
    return round(min(5.0, max(0.0, score)), 3)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Chạy một agent qua toàn bộ conversation của một suite theo giao thức trong contracts.md."""

    users = sorted({conv["user_id"] for conv in conversations})
    size_before = sum(agent.memory_file_size(user) for user in users)
    threads: list[str] = []
    recalls: list[float] = []
    qualities: list[float] = []

    for conv in conversations:
        user_id = conv["user_id"]
        train_thread = f"{conv['id']}::train"
        threads.append(train_thread)
        for turn in conv["turns"]:
            agent.reply(user_id, train_thread, turn)

        # Recall NGAY sau conversation; mỗi câu một thread mới chưa có message.
        for index, item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{conv['id']}::recall::{index}"
            threads.append(recall_thread)
            answer = agent.reply(user_id, recall_thread, item["question"])["response"]  # chỉ gửi câu hỏi
            expected = item.get("expected_contains", [])  # chỉ hàm chấm dùng expected
            recalls.append(recall_points(answer, expected))
            qualities.append(heuristic_quality(answer, expected))

    size_after = sum(agent.memory_file_size(user) for user in users)
    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(t) for t in threads),
        prompt_tokens_processed=sum(agent.prompt_token_usage(t) for t in threads),
        recall_score=round(sum(recalls) / len(recalls), 3) if recalls else 0.0,
        response_quality=round(sum(qualities) / len(qualities), 3) if qualities else 0.0,
        memory_growth_bytes=size_after - size_before,
        compactions=sum(agent.compaction_count(t) for t in threads),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Bảng markdown (định dạng GitHub) với đủ 6 chỉ số."""

    def cell(row: BenchmarkRow) -> list[str]:
        return [
            row.agent_name,
            str(row.agent_tokens_only),
            str(row.prompt_tokens_processed),
            f"{row.recall_score:.3f}",
            f"{row.response_quality:.3f}",
            str(row.memory_growth_bytes),
            str(row.compactions),
        ]

    lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "|".join("---" for _ in COLUMNS) + "|"]
    lines += ["| " + " | ".join(cell(row)) + " |" for row in rows]
    return "\n".join(lines)


def run_suite(title: str, conversations: list[dict[str, Any]], config) -> str:
    rows = []
    for name, cls in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
        # State tạm mới cho từng agent của từng suite; tự dọn khi xong → lần chạy sau luôn sạch.
        with tempfile.TemporaryDirectory(prefix="day18-bench-") as tmp:
            suite_config = replace(config, state_dir=Path(tmp))
            agent = cls(suite_config, force_offline=True)
            rows.append(run_agent_benchmark(name, agent, conversations, suite_config))
    turns = sum(len(c["turns"]) for c in conversations)
    questions = sum(len(c.get("recall_questions", [])) for c in conversations)
    header = f"## {title}\n\n{len(conversations)} conversation · {turns} lượt · {questions} câu recall"
    return f"{header}\n\n{format_rows(rows)}\n"


# ---------------------------------------------------------------------------
# Bonus B1 / B2: kịch bản xác định, so sánh trước/sau (offline, không cần key)
# ---------------------------------------------------------------------------

DAY = 86400.0


def _fresh_agent(tmp: str, config, threshold: float | None = None, decay_days: float = 0.0, now: list[float] | None = None):
    cfg = replace(config, state_dir=Path(tmp))
    if threshold is not None:
        cfg = replace(cfg, confidence_threshold=threshold)
    agent = AdvancedAgent(cfg, force_offline=True)
    agent.decay_days = decay_days
    if now is not None:
        agent.clock = lambda: now[0]  # đồng hồ giả → kết quả xác định
    return agent


def bonus_confidence_report(config, standard, stress) -> str:
    teach = [
        ("Mình đang sống ở Huế. Mình làm data engineer.", "câu khẳng định (0.8)"),
        ("Hình như tháng sau mình sẽ sống ở Đà Lạt.", "câu mơ hồ (0.4)"),
        ("Có lẽ mình sẽ chuyển sang làm product manager.", "câu mơ hồ (0.4)"),
    ]
    question = "Hiện tại mình đang ở đâu và làm nghề gì?"
    correction = "Giờ mình chuyển sang sống ở Đà Lạt rồi."
    lines = ["## B1 — Confidence threshold\n", "Hội thoại dạy:"]
    lines += [f"- `{text}` → {label}" for text, label in teach]
    lines += [f"- Sau đó (bước 2): `{correction}` → câu đính chính (0.95)", "",
              "| Ngưỡng | Hỏi thread mới sau 3 câu đầu | Sau câu đính chính | Fact bị bỏ qua |", "|---|---|---|---|"]
    for threshold in (0.0, 0.7):
        with tempfile.TemporaryDirectory(prefix="day18-b1-") as tmp:
            agent = _fresh_agent(tmp, config, threshold=threshold)
            for text, _ in teach:
                agent.reply("b1_user", "learn", text)
            first = agent.reply("b1_user", "ask1", question)["response"]
            agent.reply("b1_user", "learn", correction)
            second = agent.reply("b1_user", "ask2", question)["response"]
            skipped = ", ".join(f"{k}={v} ({c})" for k, v, c in agent.skipped_low_confidence) or "—"
        label = "0.0 (tắt — trước)" if threshold == 0 else "0.7 (bật — sau)"
        lines.append(f"| {label} | {first} | {second} | {skipped} |")

    lines += ["", "Ảnh hưởng lên benchmark bắt buộc (Advanced, ngưỡng 0.0 so với 0.7):", "",
              "| Suite | Ngưỡng | Recall | Prompt tokens | Memory growth (bytes) | Fact bị bỏ qua |", "|---|---|---|---|---|---|"]
    for title, convs in (("Standard", standard), ("Stress", stress)):
        for threshold in (0.0, 0.7):
            with tempfile.TemporaryDirectory(prefix="day18-b1s-") as tmp:
                agent = _fresh_agent(tmp, config, threshold=threshold)
                row = run_agent_benchmark("Advanced", agent, convs, agent.config)
                skipped = len(agent.skipped_low_confidence)
            lines.append(f"| {title} | {threshold} | {row.recall_score:.3f} | {row.prompt_tokens_processed} | "
                         f"{row.memory_growth_bytes} | {skipped} |")
    return "\n".join(lines) + "\n"


def bonus_decay_report(config) -> str:
    timeline = [
        (0, "Mình tên là Hải Yến. Mình đang sống ở Quy Nhơn."),
        (0, "Mình thích uống trà đào."),
        (5, "Mình vẫn ở Quy Nhơn nhé."),
        (10, "Mình vẫn ở Quy Nhơn, chưa chuyển."),
    ]
    question = "Tên mình là gì, mình đang ở đâu và đồ uống yêu thích là gì?"
    checkpoints = (20, 45, 120)
    lines = ["## B2 — Memory decay (MEMORY_DECAY_DAYS = 30)\n",
             "Quy tắc: fact bị quên khi `số ngày kể từ lần nhắc cuối > 30 × số lần nhắc`; `name` được bảo vệ.", "",
             "Dòng thời gian dạy (ngày: câu):"]
    lines += [f"- ngày {day}: `{text}`" for day, text in timeline]
    lines += ["", "→ location được nhắc 3 lần (hạn 90 ngày từ ngày 10), favorite_drink 1 lần (hạn 30 ngày từ ngày 0).", "",
              "| Ngày hỏi | Decay tắt (trước) | Decay bật (sau) | Field bị quên |", "|---|---|---|---|"]
    for day in checkpoints:
        answers = []
        forgotten = "—"
        for decay in (0.0, 30.0):
            with tempfile.TemporaryDirectory(prefix="day18-b2-") as tmp:
                now = [0.0]
                agent = _fresh_agent(tmp, config, decay_days=decay, now=now)
                for teach_day, text in timeline:
                    now[0] = teach_day * DAY
                    agent.reply("b2_user", "learn", text)
                now[0] = day * DAY
                answers.append(agent.reply("b2_user", f"ask-{day}", question)["response"])
                if decay:
                    forgotten = ", ".join(field for _, field in agent.decayed) or "—"
        lines.append(f"| {day} | {answers[0]} | {answers[1]} | {forgotten} |")
    lines += ["", "Rủi ro: ở ngày 45 đồ uống vẫn đúng nhưng đã bị quên vì chỉ được nhắc 1 lần → decay đổi recall lấy hồ sơ gọn."]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Bonus B3: live mode (cần API key trong .env; core không bao giờ gọi đến)
# ---------------------------------------------------------------------------


def _redact(text: str, config) -> str:
    for secret in (config.model.api_key, config.judge_model.api_key):
        if secret:
            text = text.replace(secret, "***")
    return text


def run_live(config, suites: list[tuple[str, list[dict[str, Any]]]]) -> int:
    import time

    if not config.live_mode:
        print(
            "Live mode chưa bật. Trong file .env ở root: đặt LAB_FORCE_OFFLINE=0, LLM_PROVIDER, LLM_MODEL và API key "
            "của provider; cài `pip install -r lab/config/requirements-live.txt` trong môi trường riêng."
        )
        return 2
    print("# Day18 Track3 — Bonus B3: offline vs live\n")
    print(f"provider={config.model.provider}, model={config.model.model_name}, temperature={config.model.temperature}")
    print("(API key không được in ra; mọi output đã qua bước redact)\n")
    for title, convs in suites:
        rows: list[BenchmarkRow] = []
        extra: list[str] = []
        for name, cls in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
            for live in (False, True):
                with tempfile.TemporaryDirectory(prefix="day18-live-") as tmp:
                    cfg = replace(config, state_dir=Path(tmp))
                    agent = cls(cfg, force_offline=not live)
                    started = time.perf_counter()
                    row = run_agent_benchmark(f"{name} ({'live' if live else 'offline'})", agent, convs, cfg)
                    elapsed = time.perf_counter() - started
                    threads = [f"{c['id']}::train" for c in convs] + [
                        f"{c['id']}::recall::{i}" for c in convs for i in range(len(c.get("recall_questions", [])))
                    ]
                    provider_tokens = sum(agent.provider_input_token_usage(t) for t in threads) if live else 0
                rows.append(row)
                calls = sum(len(c["turns"]) + len(c.get("recall_questions", [])) for c in convs) if live else 0
                extra.append(f"| {row.agent_name} | {calls} | {provider_tokens} | {elapsed:.1f} |")
        print(f"## {title}\n")
        print(_redact(format_rows(rows), config))
        print("\n| Agent | Số lời gọi API | Input tokens provider báo | Thời gian (s) |\n|---|---|---|---|")
        print(_redact("\n".join(extra), config) + "\n")
    print("Ghi chú: recall/quality dùng cùng hàm chấm chuỗi như offline; câu trả lời live không xác định 100% dù temperature=0.")
    return 0


def main() -> None:
    """Chạy hai suite Standard và Long-Context Stress, in hai bảng so sánh.

    Tuỳ chọn bonus: `--bonus` (B1/B2, offline), `--live [--suite stress|standard|all]` (B3).
    """

    import argparse

    parser = argparse.ArgumentParser(description="Day18 memory benchmark")
    parser.add_argument("--bonus", action="store_true", help="in báo cáo bonus B1/B2 (offline)")
    parser.add_argument("--live", action="store_true", help="so sánh offline với live (bonus B3, cần API key)")
    parser.add_argument("--suite", choices=("stress", "standard", "all"), default="stress",
                        help="suite dùng cho --live (mặc định stress để tiết kiệm chi phí)")
    args = parser.parse_args()

    config = load_config(Path(__file__).resolve().parents[2])
    data_dir = config.base_dir / "lab" / "raw-data"
    standard = load_conversations(data_dir / "conversations.json")
    stress = load_conversations(data_dir / "advanced_long_context.json")

    if args.bonus:
        print("# Day18 Track3 — Bonus B1/B2 (offline, deterministic)\n")
        print(bonus_confidence_report(config, standard, stress))
        print(bonus_decay_report(config))
        return
    if args.live:
        chosen = {"stress": [("Long-Context Stress", stress)], "standard": [("Standard", standard)],
                  "all": [("Standard", standard), ("Long-Context Stress", stress)]}[args.suite]
        raise SystemExit(run_live(config, chosen))

    print("# Day18 Track3 — Memory benchmark (offline, deterministic)\n")
    print(
        f"compact_threshold_tokens={config.compact_threshold_tokens}, "
        f"compact_keep_messages={config.compact_keep_messages}\n"
    )
    print(run_suite("Standard", standard, config))
    print(run_suite("Long-Context Stress", stress, config))
    print(f"Quality heuristic: {QUALITY_FORMULA}")


if __name__ == "__main__":
    main()
