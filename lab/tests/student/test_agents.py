from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import UserProfileStore, extract_profile_updates


def make_config(tmp_path: Path):
    """Config cô lập cho từng test: state trong tmp_path, ngưỡng compact nhỏ để nén sớm."""

    base = load_config(tmp_path)
    return replace(
        base,
        state_dir=tmp_path / "state",
        compact_threshold_tokens=80,
        compact_keep_messages=2,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """User.md: tạo, đọc lại từ instance mới, sửa đúng một lần, không lẫn user khác."""

    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("hai_yen") == ""  # chưa có file → rỗng, không lỗi

    path = store.write_text("hai_yen", "- location: Cần Thơ\n- note: Cần Thơ mùa nước nổi\n")
    store.write_text("quoc_bao", "- location: Vũng Tàu\n")
    assert path.name == "User.md" and path.exists()

    assert store.edit_text("hai_yen", "Cần Thơ", "Quy Nhơn") is True
    reopened = UserProfileStore(tmp_path / "profiles")  # giả lập khởi động lại
    assert reopened.read_text("hai_yen") == "- location: Quy Nhơn\n- note: Cần Thơ mùa nước nổi\n"
    assert reopened.edit_text("hai_yen", "Hải Phòng", "x") is False
    assert reopened.read_text("quoc_bao") == "- location: Vũng Tàu\n"
    assert reopened.file_size("hai_yen") == len(reopened.read_text("hai_yen").encode("utf-8"))

    # Correction qua upsert: ghi đè fact cũ, không còn giá trị cũ trong file.
    reopened.upsert_facts("quoc_bao", {"location": "Biên Hòa"})
    assert "Biên Hòa" in reopened.read_text("quoc_bao") and "Vũng Tàu" not in reopened.read_text("quoc_bao")


def test_compact_trigger(tmp_path: Path) -> None:
    """Thread dài phải nén: còn đúng recent messages, summary có fact cũ, thread khác không bị ảnh hưởng."""

    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    agent.reply("u", "long", "Mình tên là Hải Yến.")
    last = ""
    for index in range(12):
        last = ("Ghi chú vận hành pipeline rất dài để ép compact. " * 8) + str(index)
        agent.reply("u", "long", last)
    agent.reply("u", "short", "Xin chào")

    ctx = agent.compact_memory.context("u\x1flong")
    assert agent.compaction_count("long") >= 2
    assert ctx["compactions"] == agent.compaction_count("long")
    assert ctx["messages"][0] == {"role": "user", "content": last}  # recent giữ nguyên văn, đúng thứ tự
    assert ctx["messages"][1]["role"] == "assistant"
    assert "Hải Yến" in ctx["summary"]  # fact từ lượt đầu sống sót qua nhiều lần nén
    assert agent.compaction_count("short") == 0


def test_cross_session_recall(tmp_path: Path) -> None:
    """Advanced nhớ qua instance + thread mới và theo correction; Baseline quên ở thread mới."""

    config = make_config(tmp_path)
    writer = AdvancedAgent(config, force_offline=True)
    writer.reply("yen", "s1", "Mình tên là Hải Yến. Mình đang sống ở Cần Thơ và làm data engineer.")
    writer.reply("yen", "s1", "Mình không còn ở Cần Thơ nữa, giờ mình sống ở Quy Nhơn.")
    writer.reply("yen", "s1", "Bangkok chỉ là nơi mình đi công tác tuần trước.")
    writer.reply("yen", "s1", "Mình có còn ở Cần Thơ không?")  # câu hỏi không được ghi đè hồ sơ

    restarted = AdvancedAgent(config, force_offline=True)
    answer = restarted.reply("yen", "s2", "Tên mình là gì, mình đang ở đâu và làm nghề gì?")["response"]
    assert "Hải Yến" in answer and "Quy Nhơn" in answer and "data engineer" in answer
    assert "Cần Thơ" not in answer and "Bangkok" not in answer

    profiles_before = sorted(config.state_dir.rglob("User.md"))
    baseline = BaselineAgent(config, force_offline=True)
    baseline.reply("bao", "s1", "Mình tên là Hải Yến.")
    assert "Hải Yến" in baseline.reply("bao", "s1", "Mình tên gì?")["response"]
    assert "Hải Yến" not in baseline.reply("bao", "s2", "Mình tên gì?")["response"]
    assert sorted(config.state_dir.rglob("User.md")) == profiles_before  # Baseline không ghi hồ sơ

    # Extraction không phụ thuộc đúng câu chữ dataset.
    assert extract_profile_updates("Tôi tên là Quốc Bảo, hiện ở Vũng Tàu.") == {"name": "Quốc Bảo", "location": "Vũng Tàu"}


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Thread dài: prompt của Advanced phải nhỏ hơn Baseline, và chênh lệch tăng theo độ dài."""

    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    checkpoints = {}
    for index in range(30):
        text = ("Bối cảnh dài về hệ thống recommendation và log vận hành. " * 8) + str(index)
        baseline.reply("reader", "long", text)
        advanced.reply("reader", "long", text)
        if index in (9, 29):
            checkpoints[index] = (baseline.prompt_token_usage("long"), advanced.prompt_token_usage("long"))

    base_10, adv_10 = checkpoints[9]
    base_30, adv_30 = checkpoints[29]
    assert advanced.compaction_count("long") > 0
    assert 0 < adv_30 < base_30
    assert base_30 / adv_30 > base_10 / adv_10  # càng dài, compact càng có lợi
    # Token hội thoại (không lặp lịch sử) của hai agent cùng bậc, chỉ prompt mới khác xa.
    assert abs(baseline.token_usage("long") - advanced.token_usage("long")) < 0.1 * baseline.token_usage("long")
