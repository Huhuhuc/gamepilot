import csv
import json
import sys

import pytest

from gamepilot import experiment
from gamepilot.llm_agent.provider import ChatResult
from gamepilot.tasks import TASK_DIR, load_task


@pytest.mark.parametrize("enabled", [False, True])
def test_cli_writes_policy_interventions_and_threshold(tmp_path, monkeypatch, enabled):
    from test_llm_agent import _install_shield_test_env
    _install_shield_test_env(monkeypatch)
    class Provider:
        def __init__(self, settings):
            pass
        def call_tool(self, *args, **kwargs):
            return ChatResult("step_game", dict(move=1, shoot=8, repeat=3), {}, {})
    monkeypatch.setattr(experiment, "ChatProvider", Provider)
    monkeypatch.setenv("GAMEPILOT_LLM_PROVIDER", "ollama")
    monkeypatch.setenv("GAMEPILOT_LLM_MODEL", "test")
    out = tmp_path / "out"
    args = ["gamepilot", "evaluate-llm", "--task-id", "kill_target", "--episodes", "1",
            "--start-seed", "2000", "--output", str(out)]
    if enabled:
        args.append("--safety-shield")
    monkeypatch.setattr(sys, "argv", args)
    experiment.main()
    result = json.loads((out / "results.json").read_text())
    policy = "llm_safety_shield" if enabled else "llm"
    assert result["policy"] == policy
    assert result["safety_shield"] is enabled
    assert result["shield_danger_radius_px"] == 64.0
    assert result["tasks"][0]["total_shield_interventions"] == int(enabled)
    with (out / "episodes.csv").open(encoding="utf-8-sig", newline="") as f:
        row = next(csv.DictReader(f))
    assert row["policy"] == policy
    assert row["shield_interventions"] == str(int(enabled))
    report = (out / "report.html").read_text(encoding="utf-8")
    assert policy in report
    assert "干预" in report


@pytest.mark.parametrize("provider", ["deepseek", "openai"])
def test_cloud_configuration_fails_before_output_or_game_start(tmp_path, monkeypatch, provider):
    monkeypatch.setenv("GAMEPILOT_LLM_PROVIDER", provider)
    monkeypatch.setenv("GAMEPILOT_LLM_MODEL", "explicit-test-model")
    monkeypatch.delenv("GAMEPILOT_LLM_API_KEY", raising=False)
    output = tmp_path / "must-not-exist"
    monkeypatch.setattr(sys, "argv", ["gamepilot", "evaluate-llm", "--task-id", "kill_target",
        "--episodes", "1", "--output", str(output)])

    def unexpected_game_start(*_args, **_kwargs):
        raise AssertionError("game evaluation must not start with missing cloud credentials")

    monkeypatch.setattr(experiment, "evaluate_task_agent", unexpected_game_start)
    with pytest.raises(ValueError, match="API_KEY"):
        experiment.main()
    assert not output.exists()


def test_cli_runs_and_reports_survival_guard(tmp_path, monkeypatch):
    from test_llm_agent import _install_shield_test_env
    _install_shield_test_env(monkeypatch)

    class StationaryProvider:
        def __init__(self, settings):
            pass
        def call_tool(self, *_args, **_kwargs):
            return ChatResult("step_game", {"move": 0, "shoot": 8, "repeat": 3}, {}, {})

    monkeypatch.setattr(experiment, "ChatProvider", StationaryProvider)
    monkeypatch.setattr("gamepilot.llm_agent.safety.rule_action", lambda _obs: [5, 8])
    monkeypatch.setenv("GAMEPILOT_LLM_PROVIDER", "ollama")
    monkeypatch.setenv("GAMEPILOT_LLM_MODEL", "test")
    output = tmp_path / "survival-guard"
    monkeypatch.setattr(sys, "argv", ["gamepilot", "evaluate-llm", "--task-id", "kill_target",
        "--episodes", "1", "--start-seed", "2000", "--survival-guard",
        "--output", str(output)])

    experiment.main()

    result = json.loads((output / "results.json").read_text())
    assert result["policy"] == "llm_survival_guard"
    assert result["survival_guard"] is True
    assert result["tasks"][0]["total_survival_guard_interventions"] == 1
    with (output / "episodes.csv").open(encoding="utf-8-sig", newline="") as file:
        row = next(csv.DictReader(file))
    assert row["policy"] == "llm_survival_guard"
    assert row["survival_guard_interventions"] == "1"
    assert row["movement_interventions"] == "1"
    assert "llm_survival_guard" in (output / "report.html").read_text(encoding="utf-8")


def test_cli_runs_exact_frozen_manifest_and_writes_behavior_cost_report(tmp_path, monkeypatch):
    from test_llm_agent import _install_shield_test_env
    _install_shield_test_env(monkeypatch)

    class Provider:
        def __init__(self, settings):
            pass
        def call_tool(self, *_args, **_kwargs):
            return ChatResult("step_game", {"move": 1, "shoot": 8, "repeat": 3}, {},
                              {"prompt_tokens": 3, "completion_tokens": 2})

    task = load_task(TASK_DIR / "kill_target.json")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({
        "benchmark_id": "cli-test-v1", "schema_version": 1,
        "purpose": "exact seed plumbing",
        "tasks": [{"task_id": task.task_id, "task_sha256": task.sha256,
                   "seeds": [2012, 2014]}],
    }), encoding="utf-8")
    monkeypatch.setattr(experiment, "ChatProvider", Provider)
    monkeypatch.setenv("GAMEPILOT_LLM_PROVIDER", "ollama")
    monkeypatch.setenv("GAMEPILOT_LLM_MODEL", "test")
    output = tmp_path / "frozen-run"
    monkeypatch.setattr(sys, "argv", ["gamepilot", "evaluate-llm",
        "--benchmark-manifest", str(manifest_path), "--output", str(output)])

    experiment.main()

    result = json.loads((output / "results.json").read_text(encoding="utf-8"))
    assert result["benchmark_id"] == "cli-test-v1"
    assert result["evaluation_manifest_sha256"]
    assert [row["seed"] for row in result["tasks"][0]["rows"]] == [2012, 2014]
    assert (output / "benchmark-manifest.json").exists()
    report = (output / "report.html").read_text(encoding="utf-8")
    assert "预算内完成" in report and "有效局成功" in report
    assert "静止请求" in report and "Token/成功" in report


def test_cli_rejects_manifest_with_seed_overrides_before_output(tmp_path, monkeypatch):
    task = load_task(TASK_DIR / "kill_target.json")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({
        "benchmark_id": "cli-test-v1", "schema_version": 1,
        "purpose": "conflicting arguments",
        "tasks": [{"task_id": task.task_id, "task_sha256": task.sha256, "seeds": [2000]}],
    }), encoding="utf-8")
    output = tmp_path / "must-not-exist"
    monkeypatch.setattr(sys, "argv", ["gamepilot", "evaluate-llm",
        "--benchmark-manifest", str(manifest_path), "--start-seed", "2001",
        "--output", str(output)])
    with pytest.raises(ValueError, match="cannot be combined"):
        experiment.main()
    assert not output.exists()
