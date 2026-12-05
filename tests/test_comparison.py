import json

import pytest

from gamepilot.comparison import compare_task_runs, wilson_interval, write_comparison


def _write(path, policy, seeds, *, task_hash="task-v1", provider=None, model=None):
    path.write_text(json.dumps({"provider": provider, "model": model, "tasks": [{
        "task_id": "kill_target", "task_version": 1, "task_sha256": task_hash,
        "policy": policy, "rows": seeds,
    }]}), encoding="utf-8")


def _row(seed, status, reason=None):
    return {"seed": seed, "task_status": status, "task_reason": reason,
            "seconds": 20.0, "damage": 1, "kills": 10}


def test_wilson_interval_handles_empty_and_small_samples():
    assert wilson_interval(0, 0) is None
    low, high = wilson_interval(1, 1)
    assert low == pytest.approx(0.2065, abs=0.001)
    assert high == 1.0


def test_comparison_pairs_seeds_and_excludes_invalid_from_rates(tmp_path):
    baseline = tmp_path / "baseline.json"
    llm = tmp_path / "llm.json"
    _write(baseline, "rule", [
        _row(2000, "success", "objectives_met"),
        _row(2001, "failure", "player_death"),
        _row(2002, "invalid", "execution_error"),
    ])
    _write(llm, "llm", [
        _row(2000, "failure", "player_death"),
        _row(2001, "success", "objectives_met"),
        _row(2002, "invalid", "provider_transport_error"),
    ], provider="ollama", model="test-model")

    result = compare_task_runs(baseline, llm, task_id="kill_target")
    assert result["seed_count"] == 3
    assert result["baseline"]["success_rate"] == 0.5
    assert result["llm"]["success_rate"] == 0.5
    assert result["baseline"]["invalid_or_incomplete"] == 1
    assert result["paired"] == {"valid_pairs": 2, "llm_only_successes": 1,
        "baseline_only_successes": 1, "ties": 0, "success_rate_delta": 0.0}

    output = tmp_path / "comparison"
    write_comparison(result, output)
    assert {path.name for path in output.iterdir()} == {"comparison.json", "episodes.csv", "report.html"}
    assert "Wilson" in (output / "report.html").read_text(encoding="utf-8")


@pytest.mark.parametrize("left_hash,right_hash", [("v1", "v2"), ("v1", "v1")])
def test_comparison_rejects_task_or_seed_mismatch(tmp_path, left_hash, right_hash):
    baseline = tmp_path / "baseline.json"
    llm = tmp_path / "llm.json"
    _write(baseline, "rule", [_row(2000, "success")], task_hash=left_hash)
    llm_seed = 2001 if left_hash == right_hash else 2000
    _write(llm, "llm", [_row(llm_seed, "success")], task_hash=right_hash)
    expected = "episode seed sets differ" if left_hash == right_hash else "task definition hashes differ"
    with pytest.raises(ValueError, match=expected):
        compare_task_runs(baseline, llm, task_id="kill_target")


def test_comparison_rejects_duplicate_seed_rows(tmp_path):
    baseline = tmp_path / "baseline.json"
    llm = tmp_path / "llm.json"
    _write(baseline, "rule", [_row(2000, "success"), _row(2000, "failure")])
    _write(llm, "llm", [_row(2000, "success")])
    with pytest.raises(ValueError, match="duplicate seeds"):
        compare_task_runs(baseline, llm, task_id="kill_target")


@pytest.mark.parametrize("right_code", [None, "other-code", ""])
def test_rule_llm_comparison_rejects_unverifiable_game_version(tmp_path, right_code):
    paths = [tmp_path / 'rule.json', tmp_path / 'llm.json']
    for path, policy, code in zip(paths, ['rule', 'llm'], ['code-v1', right_code]):
        _write(path, policy, [_row(2000, 'success')])
        data = json.loads(path.read_text())
        if code is not None:
            data['code_sha256'] = code
        path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='code_sha256'):
        compare_task_runs(*paths, task_id='kill_target')


def _llm_pair(tmp_path):
    paths = [tmp_path / "raw.json", tmp_path / "shield.json"]
    for path, policy, interventions in zip(paths, ["llm", "llm_safety_shield"], [0, 2]):
        rows = [_row(2000, "success"), _row(2001, "invalid", "agent_request_budget_exhausted")]
        for row in rows:
            row.update(llm_decisions=4, shield_interventions=interventions,
                       model_requests=4, prompt_tokens=100, completion_tokens=20,
                       model_latency_seconds=2.5)
        _write(path, policy, rows, provider="ollama", model="qwen3:4b")
        data = json.loads(path.read_text())
        data.update(code_sha256="same-code", max_repeat=30, history_window=4,
                    request_budget_per_episode=8, token_budget_per_episode=30000,
                    request_timeout_seconds=90, max_completion_tokens_per_request=768)
        path.write_text(json.dumps(data))
    return paths


def test_compare_task_runs_accepts_shield_policy_pair(tmp_path):
    raw, shield = _llm_pair(tmp_path)
    result = compare_task_runs(raw, shield, task_id="kill_target",
                              baseline_policy="llm", llm_policy="llm_safety_shield")
    assert result["llm_policy"] == "llm_safety_shield"
    assert result["paired"]["valid_pairs"] == 1
    assert result["llm"]["invalid_or_incomplete"] == 1
    assert result["llm"]["total_shield_interventions"] == 4
    assert result["llm"]["shield_intervention_rate"] == 0.5
    assert result["llm"]["total_prompt_tokens"] == 200
    assert result["baseline"]["total_model_latency_seconds"] == 5.0
    out = tmp_path / "report"
    write_comparison(result, out)
    report = (out / "report.html").read_text(encoding="utf-8")
    assert "llm_safety_shield" in report
    assert "Token" in report
    assert "shield_interventions" in (out / "episodes.csv").read_text(encoding="utf-8-sig")


def test_llm_pair_rejects_endpoint_mismatch_and_mislabeled_policy(tmp_path):
    raw, shield = _llm_pair(tmp_path)
    data = json.loads(raw.read_text())
    data["base_url"] = "http://127.0.0.1:11434"
    raw.write_text(json.dumps(data))
    data = json.loads(shield.read_text())
    data["base_url"] = "http://localhost:11434"
    shield.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="base_url"):
        compare_task_runs(raw, shield, task_id="kill_target",
            baseline_policy="llm", llm_policy="llm_safety_shield")

    data["base_url"] = "http://127.0.0.1:11434"
    data["policy"] = "llm"
    shield.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="declared policy"):
        compare_task_runs(raw, shield, task_id="kill_target",
            baseline_policy="llm", llm_policy="llm_safety_shield")


def test_compare_task_runs_accepts_survival_guard_pair(tmp_path):
    raw, guard = _llm_pair(tmp_path)
    data = json.loads(guard.read_text())
    data["tasks"][0]["policy"] = "llm_survival_guard"
    for row in data["tasks"][0]["rows"]:
        row.update(shield_interventions=0, survival_guard_interventions=2,
                   movement_interventions=2)
    guard.write_text(json.dumps(data))

    result = compare_task_runs(raw, guard, task_id="kill_target",
        baseline_policy="llm", llm_policy="llm_survival_guard")

    assert result["llm_policy"] == "llm_survival_guard"
    assert result["llm"]["total_survival_guard_interventions"] == 4
    assert result["llm"]["total_movement_interventions"] == 4
    assert result["llm"]["movement_intervention_rate"] == 0.5
    output = tmp_path / "guard-comparison"
    write_comparison(result, output)
    assert "llm_survival_guard" in (output / "report.html").read_text(encoding="utf-8")


def test_comparison_requires_matching_manifests_and_reports_zero_success_cost_as_unknown(tmp_path):
    raw, guard = _llm_pair(tmp_path)
    for path in (raw, guard):
        data = json.loads(path.read_text())
        data["evaluation_manifest_sha256"] = "manifest-a"
        for row in data["tasks"][0]["rows"]:
            row.update(task_status="invalid", task_reason="agent_token_budget_exhausted",
                       raw_stationary_ratio=0.5, executed_stationary_ratio=0.25,
                       no_target_fire_ratio=None, post_damage_movement_ratio=None,
                       objective_progress_ratio=0.0, no_progress_windows_10=2)
        path.write_text(json.dumps(data))

    result = compare_task_runs(raw, guard, task_id="kill_target",
        baseline_policy="llm", llm_policy="llm_safety_shield")
    assert result["paired"]["valid_pairs"] == 0
    assert result["paired"]["success_rate_delta"] is None
    assert result["llm"]["budget_qualified_success_rate"] == 0
    assert result["llm"]["mean_reported_tokens_per_success"] is None
    assert result["llm"]["mean_raw_stationary_ratio_per_episode"] == 0.5
    assert result["llm"]["total_no_progress_windows_10"] == 4

    data = json.loads(guard.read_text())
    data["evaluation_manifest_sha256"] = "manifest-b"
    guard.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="manifest hashes differ"):
        compare_task_runs(raw, guard, task_id="kill_target",
            baseline_policy="llm", llm_policy="llm_safety_shield")


@pytest.mark.parametrize("key", ["provider", "model", "code_sha256", "max_repeat", "history_window",
    "request_budget_per_episode", "token_budget_per_episode", "request_timeout_seconds",
    "max_completion_tokens_per_request"])
def test_shield_comparison_rejects_different_experiment_settings(tmp_path, key):
    raw, shield = _llm_pair(tmp_path)
    data = json.loads(shield.read_text())
    data[key] = "different"
    shield.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=key):
        compare_task_runs(raw, shield, task_id="kill_target",
                          baseline_policy="llm", llm_policy="llm_safety_shield")
