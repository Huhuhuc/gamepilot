import json

import pytest

from gamepilot.benchmark import behavior_metrics, load_benchmark
from gamepilot.tasks import load_tasks


def _manifest(tasks):
    return {
        "benchmark_id": "test-benchmark-v1",
        "schema_version": 1,
        "purpose": "unit test",
        "tasks": [{"task_id": task.task_id, "task_sha256": task.sha256,
                   "seeds": [2000, 2001]} for task in tasks[:2]],
    }


def test_benchmark_manifest_is_validated_and_fingerprinted_deterministically(tmp_path):
    tasks = load_tasks()
    path = tmp_path / "benchmark.json"
    path.write_text(json.dumps(_manifest(tasks)), encoding="utf-8")

    first = load_benchmark(path, tasks)
    second = load_benchmark(path, tasks)

    assert first.sha256 == second.sha256
    assert first.benchmark_id == "test-benchmark-v1"
    assert [(task.task_id, task.seeds) for task in first.tasks] == [
        (item["task_id"], tuple(item["seeds"])) for item in _manifest(tasks)["tasks"]]


@pytest.mark.parametrize("mutate, error", [
    (lambda data: data["tasks"][0].update(task_sha256="stale"), "hash mismatch"),
    (lambda data: data["tasks"][0].update(seeds=[2000, 2000]), "duplicate benchmark seeds"),
    (lambda data: data["tasks"][0].update(seeds=[True]), "non-negative 32-bit"),
    (lambda data: data["tasks"].append(data["tasks"][0].copy()), "duplicate benchmark task"),
    (lambda data: data["tasks"][0].update(task_id="unknown_task"), "unknown benchmark task"),
])
def test_benchmark_manifest_rejects_invalid_definitions(tmp_path, mutate, error):
    tasks = load_tasks()
    data = _manifest(tasks)
    mutate(data)
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match=error):
        load_benchmark(path, tasks)


def test_behavior_metrics_separate_requested_and_executed_actions():
    decisions = []
    for index in range(10):
        decisions.append({
            "raw_action": {"move": 0 if index < 5 else 1, "shoot": 1},
            "executed_action": {"move": 0 if index < 4 else 2, "shoot": 1},
            "observed_active_enemy_count": 0,
            "damage_since_previous_decision": index in {2, 4},
            "observed_objectives": {"kills": 0},
            "result_objectives": {"kills": 0},
        })

    result = behavior_metrics(decisions)

    assert result["raw_stationary_ratio"] == 0.5
    assert result["executed_stationary_ratio"] == 0.4
    assert result["no_target_fire_ratio"] == 1.0
    assert result["post_damage_movement_ratio"] == 0.5
    assert result["objective_progress_ratio"] == 0.0
    assert result["no_progress_windows_10"] == 1


def test_behavior_metrics_mark_missing_trace_data_unknown_and_do_not_mutate():
    decisions = [{"raw_action": {"move": 0}, "executed_action": {"move": 0}}]
    before = json.dumps(decisions, sort_keys=True)

    result = behavior_metrics(decisions)

    assert result["raw_stationary_ratio"] == 1.0
    assert result["no_target_fire_ratio"] is None
    assert result["post_damage_movement_ratio"] is None
    assert result["objective_progress_ratio"] is None
    assert result["no_progress_windows_10"] is None
    assert json.dumps(decisions, sort_keys=True) == before
    assert behavior_metrics([])["raw_stationary_ratio"] is None
