"""Test bonus B1 (confidence), B2 (decay), B3 (live mode với fake model, không gọi mạng)."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import agent_advanced
import agent_baseline
from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import extract_profile_candidates
from model_provider import ProviderConfig

DAY = 86400.0
QUESTION = "Hiện tại mình đang ở đâu và làm nghề gì?"


def make_config(tmp_path: Path, **changes):
    base = load_config(tmp_path)
    return replace(base, state_dir=tmp_path / "state", compact_threshold_tokens=80, compact_keep_messages=2, **changes)


# ----------------------------------------------------------------------------- B1


def test_b1_confidence_scores_hedged_vs_confident() -> None:
    assert extract_profile_candidates("Hình như mình sẽ sống ở Đà Lạt.") == {"location": ("Đà Lạt", 0.4)}
    assert extract_profile_candidates("Mình đang sống ở Huế.")["location"][1] == 0.8
    assert extract_profile_candidates("Giờ mình ở Huế chứ không còn ở Đà Nẵng.")["location"] == ("Huế", 0.95)
    # Trong cùng message, câu mơ hồ không ghi đè câu chắc chắn.
    assert extract_profile_candidates("Mình ở Vinh. Chắc là sau này mình sống ở Huế.")["location"][0] == "Vinh"


def test_b1_threshold_blocks_low_confidence_before_after(tmp_path: Path) -> None:
    answers = {}
    for threshold in (0.0, 0.7):
        agent = AdvancedAgent(make_config(tmp_path / str(threshold), confidence_threshold=threshold), force_offline=True)
        agent.reply("u", "learn", "Mình đang sống ở Huế. Mình làm data engineer.")
        agent.reply("u", "learn", "Hình như tháng sau mình sẽ sống ở Đà Lạt.")
        agent.reply("u", "learn", "Có lẽ mình sẽ chuyển sang làm product manager.")
        answers[threshold] = agent.reply("u", "ask", QUESTION)["response"]
        if threshold == 0.7:
            assert {k for k, _, _ in agent.skipped_low_confidence} == {"location", "profession"}
            # Đính chính rõ ràng vẫn được ghi dù bật ngưỡng.
            agent.reply("u", "learn", "Giờ mình chuyển sang sống ở Đà Lạt rồi.")
            assert "Đà Lạt" in agent.reply("u", "ask2", QUESTION)["response"]

    assert "Đà Lạt" in answers[0.0] and "product manager" in answers[0.0]  # trước: bị ghi đè bởi câu mơ hồ
    assert "Huế" in answers[0.7] and "data engineer" in answers[0.7]  # sau: giữ fact chắc chắn
    assert "Đà Lạt" not in answers[0.7] and "product manager" not in answers[0.7]


# ----------------------------------------------------------------------------- B2


def _decay_agent(tmp_path: Path, decay_days: float, now: list[float]) -> AdvancedAgent:
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    agent.decay_days = decay_days
    agent.clock = lambda: now[0]
    return agent


def test_b2_decay_forgets_by_recency_and_frequency(tmp_path: Path) -> None:
    now = [0.0]
    agent = _decay_agent(tmp_path, 30, now)
    agent.reply("u", "learn", "Mình tên là Hải Yến. Mình đang sống ở Quy Nhơn.")
    agent.reply("u", "learn", "Mình thích uống trà đào.")
    for day in (5, 10):  # nhắc lại nơi ở → tổng 3 lần
        now[0] = day * DAY
        agent.reply("u", "learn", "Mình vẫn ở Quy Nhơn nhé.")
    meta = agent.profile_store.read_meta("u")
    assert meta["location"]["mentions"] == 3 and meta["favorite_drink"]["mentions"] == 1

    now[0] = 29 * DAY  # chưa quá hạn
    assert "trà đào" in agent.reply("u", "q1", "Đồ uống yêu thích của mình là gì?")["response"]

    now[0] = 45 * DAY  # đồ uống (1 lần, hạn 30 ngày) bị quên; nơi ở (3 lần, hạn 90 ngày) còn
    answer = agent.reply("u", "q2", "Tên mình là gì, mình đang ở đâu và đồ uống yêu thích là gì?")["response"]
    assert "Hải Yến" in answer and "Quy Nhơn" in answer and "trà đào" not in answer
    assert "favorite_drink" not in agent.profile_store.facts("u")

    now[0] = 120 * DAY  # quá 90 ngày kể từ ngày 10 → nơi ở bị quên, tên được bảo vệ
    answer = agent.reply("u", "q3", "Tên mình là gì và mình đang ở đâu?")["response"]
    assert "Hải Yến" in answer and "Quy Nhơn" not in answer
    assert ("u", "location") in agent.decayed


def test_b2_decay_disabled_keeps_facts_and_remention_revives(tmp_path: Path) -> None:
    now = [0.0]
    off = _decay_agent(tmp_path / "off", 0, now)
    off.reply("u", "learn", "Mình thích uống trà đào.")
    now[0] = 365 * DAY
    assert "trà đào" in off.reply("u", "q", "Đồ uống yêu thích của mình là gì?")["response"]
    assert not off.profile_store.meta_path("u").exists()  # tắt decay → không ghi metadata

    now[0] = 0.0
    on = _decay_agent(tmp_path / "on", 30, now)
    on.reply("u", "learn", "Mình thích uống trà đào.")
    now[0] = 40 * DAY
    assert "trà đào" not in on.reply("u", "q", "Đồ uống yêu thích của mình là gì?")["response"]
    on.reply("u", "learn", "Mình vẫn thích uống trà đào.")  # nhắc lại sau khi bị quên → học lại từ đầu
    now[0] = 60 * DAY
    assert "trà đào" in on.reply("u", "q2", "Đồ uống yêu thích của mình là gì?")["response"]


# ----------------------------------------------------------------------------- B3


class FakeChatModel:
    """Giả lập chat model LangChain: ghi lại prompt, trả lời có usage_metadata."""

    def __init__(self) -> None:
        self.calls: list[list[tuple[str, str]]] = []

    def invoke(self, messages):
        self.calls.append(list(messages))
        system = messages[0][1]
        reply = "Bạn ở Quy Nhơn." if "Quy Nhơn" in system else "Mình chưa biết."
        return SimpleNamespace(content=reply, usage_metadata={"input_tokens": 123, "output_tokens": 5})


def _live_config(tmp_path: Path):
    model = ProviderConfig("openai", "fake-model", 0.0, api_key="sk-test-not-real")
    return make_config(tmp_path, live_mode=True, model=model)


def test_b3_live_mode_uses_provider_and_memory(tmp_path: Path, monkeypatch) -> None:
    fake = FakeChatModel()
    built = []
    monkeypatch.setattr(agent_advanced, "build_chat_model", lambda cfg: built.append(cfg) or fake)
    config = _live_config(tmp_path)

    agent = AdvancedAgent(config, force_offline=False)
    assert built and built[0].model_name == "fake-model"  # dùng provider config
    first = agent.reply("u", "learn", "Mình đang sống ở Quy Nhơn.")
    assert first["mode"] == "live" and first["facts_saved"] == {"location": "Quy Nhơn"}

    restarted = AdvancedAgent(config, force_offline=False)
    result = restarted.reply("u", "fresh", "Mình đang ở đâu?")
    assert result["response"] == "Bạn ở Quy Nhơn."
    system_prompt = fake.calls[-1][0][1]
    assert "- location: Quy Nhơn" in system_prompt  # User.md được đưa vào prompt live
    assert fake.calls[-1][-1] == ("human", "Mình đang ở đâu?")
    assert restarted.provider_input_token_usage("fresh") == 123
    assert restarted.prompt_token_usage("fresh") > 0
    assert "sk-test-not-real" not in repr(fake.calls)  # không đưa secret vào prompt


def test_b3_retry_on_rate_limit_only() -> None:
    class ResourceExhausted(Exception):
        pass

    class Flaky:
        def __init__(self, failures):
            self.failures, self.calls = failures, 0

        def invoke(self, messages):
            self.calls += 1
            if self.calls <= self.failures:
                raise ResourceExhausted("429 quota")
            return SimpleNamespace(content="ok", usage_metadata={})

    waits: list[float] = []
    flaky = Flaky(failures=2)
    result = agent_advanced.invoke_live(flaky, [("human", "hi")], "gemini/x", sleep=waits.append)
    assert result.content == "ok" and flaky.calls == 3
    assert waits == [10, 20]  # backoff 10s, 20s (sleep giả → test không phải chờ)

    always = Flaky(failures=99)
    try:
        agent_advanced.invoke_live(always, [("human", "hi")], "gemini/x", sleep=lambda s: None)
    except RuntimeError as error:
        assert "ResourceExhausted" in str(error) and always.calls == 5  # 1 lần + 4 lần thử lại
    else:
        raise AssertionError("should give up after retries")


def test_b3_force_offline_never_builds_model_and_errors_hide_secret(tmp_path: Path, monkeypatch) -> None:
    def explode(cfg):
        raise AssertionError("must not build a live model when force_offline=True")

    monkeypatch.setattr(agent_advanced, "build_chat_model", explode)
    monkeypatch.setattr(agent_baseline, "build_chat_model", explode)
    config = _live_config(tmp_path)
    assert AdvancedAgent(config, force_offline=True).reply("u", "t", "Xin chào")["mode"] == "offline"
    assert BaselineAgent(config, force_offline=True).reply("u", "t", "Xin chào")["mode"] == "offline"

    class Failing:
        def invoke(self, messages):
            raise ConnectionError("401 for key sk-test-not-real")

    monkeypatch.setattr(agent_baseline, "build_chat_model", lambda cfg: Failing())
    baseline = BaselineAgent(config, force_offline=False)
    try:
        baseline.reply("u", "t", "Xin chào")
    except RuntimeError as error:
        assert "sk-test-not-real" not in str(error) and "ConnectionError" in str(error)
    else:
        raise AssertionError("live failure should raise")
