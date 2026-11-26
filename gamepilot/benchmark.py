"""Frozen evaluation manifests and descriptive trace behavior metrics."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Iterable

from .tasks import TaskSpec


@dataclass(frozen=True)
class BenchmarkTask:
    task_id: str
    task_sha256: str
    seeds: tuple[int, ...]


@dataclass(frozen=True)
class BenchmarkSpec:
    benchmark_id: str
    schema_version: int
    purpose: str
    tasks: tuple[BenchmarkTask, ...]
    sha256: str
    canonical_json: str


def load_benchmark(path: str | Path, available_tasks: Iterable[TaskSpec]) -> BenchmarkSpec:
    """Load a frozen manifest and validate it against current task definitions."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read benchmark manifest: {path}") from error
    required = {"benchmark_id", "schema_version", "purpose", "tasks"}
    if not isinstance(data, dict) or set(data) != required:
        raise ValueError(f"benchmark fields must be exactly: {', '.join(sorted(required))}")
    benchmark_id = data["benchmark_id"]
    if not isinstance(benchmark_id, str) or not re.fullmatch(r"[a-z][a-z0-9_-]{1,63}", benchmark_id):
        raise ValueError("benchmark_id must be a stable lowercase identifier")
    if type(data["schema_version"]) is not int or data["schema_version"] != 1:
        raise ValueError("schema_version must be 1")
    if not isinstance(data["purpose"], str) or not data["purpose"].strip():
        raise ValueError("purpose is required")
    if not isinstance(data["tasks"], list) or not data["tasks"]:
        raise ValueError("benchmark must contain at least one task")

    available = {task.task_id: task for task in available_tasks}
    benchmark_tasks = []
    task_ids = set()
    for item in data["tasks"]:
        if not isinstance(item, dict) or set(item) != {"task_id", "task_sha256", "seeds"}:
            raise ValueError("each benchmark task must contain task_id, task_sha256, and seeds")
        task_id, task_hash, seeds = item["task_id"], item["task_sha256"], item["seeds"]
        if not isinstance(task_id, str) or task_id not in available:
            raise ValueError(f"unknown benchmark task: {task_id}")
        if task_id in task_ids:
            raise ValueError(f"duplicate benchmark task: {task_id}")
        task_ids.add(task_id)
        if not isinstance(task_hash, str) or task_hash != available[task_id].sha256:
            raise ValueError(f"benchmark task hash mismatch: {task_id}")
        if not isinstance(seeds, list) or not seeds:
            raise ValueError(f"benchmark seeds are required: {task_id}")
        if any(type(seed) is not int or not 0 <= seed <= 2**31 - 1 for seed in seeds):
            raise ValueError(f"benchmark seeds must be non-negative 32-bit integers: {task_id}")
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"duplicate benchmark seeds: {task_id}")
        benchmark_tasks.append(BenchmarkTask(task_id, task_hash, tuple(seeds)))

    canonical = json.dumps(data, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return BenchmarkSpec(benchmark_id, data["schema_version"], data["purpose"].strip(),
                         tuple(benchmark_tasks), digest, canonical)


def behavior_metrics(decisions: list[dict]) -> dict:
    """Compute descriptive behavior markers from audited decision snapshots."""
    if not decisions:
        return {
            "behavior_observed_decisions": 0,
            "raw_stationary_ratio": None,
            "executed_stationary_ratio": None,
            "no_target_fire_ratio": None,
            "post_damage_movement_ratio": None,
            "objective_progress_ratio": None,
            "objective_progress_observed_decisions": 0,
            "no_progress_windows_10": None,
        }

    count = len(decisions)
    raw_stationary = sum(
        decision.get("raw_action", {}).get("move") == 0
        for decision in decisions if isinstance(decision.get("raw_action"), dict))
    raw_known = sum(isinstance(decision.get("raw_action"), dict)
                    and type(decision["raw_action"].get("move")) is int
                    for decision in decisions)
    executed_stationary = sum(
        decision.get("executed_action", {}).get("move") == 0
        for decision in decisions if isinstance(decision.get("executed_action"), dict))
    executed_known = sum(isinstance(decision.get("executed_action"), dict)
                         and type(decision["executed_action"].get("move")) is int
                         for decision in decisions)

    target_rows = [decision for decision in decisions
                   if type(decision.get("observed_active_enemy_count")) is int
                   and isinstance(decision.get("executed_action"), dict)
                   and type(decision["executed_action"].get("shoot")) is int]
    no_target_fire = sum(decision["observed_active_enemy_count"] == 0
                         and decision["executed_action"]["shoot"] != 0
                         for decision in target_rows)

    post_damage = [decision for decision in decisions
                   if decision.get("damage_since_previous_decision") is True
                   and isinstance(decision.get("executed_action"), dict)
                   and type(decision["executed_action"].get("move")) is int]
    post_damage_move = sum(decision["executed_action"]["move"] != 0
                           for decision in post_damage)

    def valid_objectives(value):
        return (isinstance(value, dict) and bool(value)
                and all(type(item) in (int, float) for item in value.values()))

    progress_rows = [decision for decision in decisions
                     if valid_objectives(decision.get("observed_objectives"))
                     and valid_objectives(decision.get("result_objectives"))
                     and decision["observed_objectives"].keys() == decision["result_objectives"].keys()]
    progressed = 0
    for decision in progress_rows:
        before = decision["observed_objectives"]
        after = decision["result_objectives"]
        if any(isinstance(before[key], (int, float))
               and isinstance(after[key], (int, float)) and after[key] > before[key]
               for key in before):
            progressed += 1

    no_progress_windows = None
    if len(progress_rows) == count and progress_rows:
        no_progress_windows = 0
        for start in range(0, count - 9, 10):
            before = progress_rows[start]["observed_objectives"]
            after = progress_rows[start + 9]["result_objectives"]
            if not any(isinstance(before[key], (int, float))
                       and isinstance(after[key], (int, float)) and after[key] > before[key]
                       for key in before):
                no_progress_windows += 1

    return {
        "behavior_observed_decisions": count,
        "raw_stationary_ratio": raw_stationary / raw_known if raw_known else None,
        "executed_stationary_ratio": executed_stationary / executed_known if executed_known else None,
        "no_target_fire_ratio": no_target_fire / len(target_rows) if target_rows else None,
        "post_damage_movement_ratio": post_damage_move / len(post_damage) if post_damage else None,
        "objective_progress_ratio": progressed / len(progress_rows) if progress_rows else None,
        "objective_progress_observed_decisions": len(progress_rows),
        "no_progress_windows_10": no_progress_windows,
    }
