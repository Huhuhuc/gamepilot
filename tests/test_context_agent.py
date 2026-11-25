import json

import numpy as np
import pytest

from gamepilot.llm_agent.controller import TaskAgent
from gamepilot.llm_agent.evaluator import evaluate_episode
from gamepilot.llm_agent.provider import ChatResult
from gamepilot.tasks import TASK_DIR, load_task


class RecordingProvider:
    def __init__(self):
        self.payloads = []

    def call_tool(self, messages, *, max_repeat):
        self.payloads.append(json.loads(messages[-1]["content"]))
        return ChatResult("step_game", {"move": 0, "shoot": 8, "repeat": 1}, {},
                          {"prompt_tokens": 2, "completion_tokens": 1})


def _history(count=4):
    return [{"action": {"move": index, "shoot": 8},
             "before": {"health": 5}, "after": {"health": 5},
             "delta": {"damage": 1 if index == 0 else 0,
                       "kills": index, "pickups_collected": 0},
             "task_status": "running", "task_reason": "continue"}
            for index in range(count)]


def test_disabled_prompt_history_preserves_full_existing_records():
    provider = RecordingProvider()
    agent = TaskAgent(provider)
    agent.history = _history()

    assert agent._prompt_history() == agent.history
    agent.decide(load_task(TASK_DIR / "kill_target.json"), np.zeros(76),
                 {"seconds": 0}, decision_index=4)
    assert provider.payloads[0]["recent_history"] == agent.history
    assert not any(key.startswith("history_tokens_") for key in agent.usage)


@pytest.mark.parametrize("kwargs", [
    {"history_token_budget": 0}, {"history_token_budget": -1},
    {"history_token_budget": True}, {"history_token_budget": 1.5},
    {"keep_recent": -1}, {"keep_recent": 17}, {"keep_recent": True},
])
def test_task_agent_rejects_invalid_compression_settings(kwargs):
    with pytest.raises(ValueError):
        TaskAgent(object(), **kwargs)


def test_opt_in_compression_sends_summary_and_reports_usage():
    provider = RecordingProvider()
    agent = TaskAgent(provider, history_token_budget=10_000, keep_recent=1)
    agent.history = _history()
    _, call_usage = agent.decide(load_task(TASK_DIR / "kill_target.json"),
        np.zeros(76), {"seconds": 0}, decision_index=4)

    compressed = provider.payloads[0]["recent_history"]
    assert len(compressed["kept_recent"]) == 1
    assert compressed["summaries"][0]["episodes"] == 3
    assert compressed["key_events"][0]["history_index"] == 0
    assert call_usage["history_tokens_before"] > 0
    assert call_usage["history_tokens_saved"] == max(
        0, call_usage["history_tokens_before"] - call_usage["history_tokens_after"])
    assert call_usage["history_over_budget"] is False
    assert call_usage["history_items_dropped"] == 0
    assert agent.usage["history_tokens_before"] == call_usage["history_tokens_before"]


def test_compression_metrics_reach_episode_rows_and_traces_only_when_enabled(tmp_path, monkeypatch):
    class FakeEnv:
        def __init__(self, **_kwargs):
            pass

        def reset(self, *, seed):
            return np.zeros(76, dtype=np.float32), {
                "seed": seed, "seconds": 0.0, "health": 5, "damage": 0,
                "kills": 0, "pickups_collected": 0, "outcome": "running"}

        def step(self, _action):
            return np.zeros(76, dtype=np.float32), 0.0, True, False, {
                "seconds": 1.0, "health": 5, "damage": 0, "kills": 20,
                "pickups_collected": 0, "outcome": "success", "is_success": True}

        def close(self):
            pass

    monkeypatch.setattr("gamepilot.llm_agent.evaluator.PilotEnv", FakeEnv)
    task = load_task(TASK_DIR / "kill_target.json")
    enabled_path = tmp_path / "enabled.json"
    enabled = evaluate_episode(TaskAgent(RecordingProvider(), history_token_budget=128),
        task, seed=2000, trace_path=enabled_path)
    enabled_trace = json.loads(enabled_path.read_text(encoding="utf-8"))
    assert "history_tokens_before" in enabled
    assert "history_tokens_after" in enabled
    assert "history_tokens_saved" in enabled_trace["decisions"][0]
    assert "history_over_budget" in enabled_trace["decisions"][0]

    disabled_path = tmp_path / "disabled.json"
    disabled = evaluate_episode(TaskAgent(RecordingProvider()), task,
                                seed=2000, trace_path=disabled_path)
    disabled_trace = json.loads(disabled_path.read_text(encoding="utf-8"))
    assert "history_tokens_before" not in disabled
    assert "history_tokens_before" not in disabled_trace["decisions"][0]
