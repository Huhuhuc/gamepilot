"""Run the bounded LLM policy against real tasks and preserve auditable traces."""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np

from ..env import PilotEnv
from ..benchmark import behavior_metrics
from ..tasks import TaskSpec, grade_task
from .controller import AgentDecisionError, TaskAgent, observation_summary
from .provider import ProviderError
from .safety import DANGER_RADIUS_PX, apply_safety_shield, apply_survival_guard


def evaluate_episode(agent: TaskAgent, task: TaskSpec, *, seed: int, visible: bool = False,
                     trace_path: str | Path | None = None,
                     safety_shield: bool = False,
                     survival_guard: bool = False) -> dict:
    if safety_shield and survival_guard:
        raise ValueError("only one movement override policy may be enabled")
    max_steps = int(np.ceil(task.deadline_seconds * 60 / 4)) + 2
    env = None
    started = time.monotonic()
    decisions = []
    actions = []
    rewards = []
    states = []
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "model_requests": 0,
             "repair_attempts": 0, "model_latency_seconds": 0.0}
    shield_interventions = 0
    survival_guard_interventions = 0
    policy = ("llm_survival_guard" if survival_guard else
              "llm_safety_shield" if safety_shield else "llm")

    def objective_values(episode_info: dict) -> dict:
        source = {"survive_seconds": "seconds", "kills": "kills", "pickups": "pickups_collected"}
        return {objective.type: episode_info.get(source[objective.type])
                for objective in task.objectives}

    def buff_timers(observation) -> dict:
        player = observation_summary(observation, {})["player"]
        return {"speed": player["speed_buff_fraction"],
                "rapid_fire": player["rapid_buff_fraction"],
                "form": player["form_buff_fraction"]}

    def pickup_delta(before: dict, after: dict) -> int | float | None:
        old = before.get("pickups_collected")
        new = after.get("pickups_collected")
        if (type(old) not in (int, float) or type(new) not in (int, float)):
            return None
        return new - old

    agent.reset_episode()
    error_category = None
    terminated = truncated = False
    info = {"seed": seed, "difficulty": task.difficulty, "seconds": 0.0,
            "health": None, "damage": None, "kills": 0, "pickups_collected": 0,
            "reward": 0.0, "outcome": "execution_error"}
    grade = {"status": "invalid", "reason": "execution_error", "completed_at": None}
    try:
        env = PilotEnv(difficulty=task.difficulty, visible=visible, max_steps=max_steps)
        obs, info = env.reset(seed=seed)
        previous_action = previous_grade = None
        damage_taken_recently = False
        decision_index = 0
        while True:
            before_obs = obs.copy()
            before_info = dict(info)
            enemy_slots = np.asarray(obs[12:60], dtype=float).reshape(6, 8)
            observed_active_enemy_count = int(np.count_nonzero(enemy_slots[:, 6] > 0.5))
            raw_action, call_usage = agent.decide(task, obs, info, decision_index=decision_index,
                                                  previous_action=previous_action,
                                                  previous_grade=previous_grade)
            if survival_guard:
                action, guard = apply_survival_guard(
                    raw_action, obs, damage_taken_recently=damage_taken_recently)
            else:
                action, guard = raw_action, {"intervened": False, "reason": "disabled",
                    "threat_clearance_px": None, "danger_radius_px": DANGER_RADIUS_PX}
            action, shield = apply_safety_shield(action, obs, enabled=safety_shield)
            shield_interventions += int(shield["intervened"])
            survival_guard_interventions += int(guard["intervened"])
            decision_record = {"decision_index": decision_index,
                "move": raw_action.move, "shoot": raw_action.shoot,
                "requested_repeat": raw_action.repeat,
                "raw_action": {"move": raw_action.move, "shoot": raw_action.shoot,
                               "repeat": raw_action.repeat},
                "executed_action": {"move": action.move, "shoot": action.shoot,
                                    "repeat": action.repeat},
                "shield_intervened": shield["intervened"],
                "shield_reason": shield["reason"],
                "shield_threat_clearance_px": shield["threat_clearance_px"],
                "shield_danger_radius_px": shield["danger_radius_px"],
                "survival_guard_intervened": guard["intervened"],
                "survival_guard_reason": guard["reason"],
                "survival_guard_threat_clearance_px": guard["threat_clearance_px"],
                "survival_guard_danger_radius_px": guard["danger_radius_px"],
                "observed_active_enemy_count": observed_active_enemy_count,
                "observed_objectives": objective_values(before_info),
                "pickups_collected_before": before_info.get("pickups_collected"),
                "buff_timers_before": buff_timers(before_obs),
                "damage_since_previous_decision": damage_taken_recently,
                **call_usage}
            decision_started = time.monotonic()
            decision_record["executed_repeat"] = 0
            decision_record["batch_stop_reason"] = "executing"
            decisions.append(decision_record)
            batch_stop_reason = "repeat_completed"
            for repeat_index in range(action.repeat):
                obs, reward, terminated, truncated, info = env.step(
                    np.asarray([action.move, action.shoot], dtype=np.int64))
                actions.append([action.move, action.shoot])
                decision_record["executed_repeat"] = repeat_index + 1
                rewards.append(float(reward))
                states.append([info.get(key) for key in
                               ("x", "y", "health", "kills", "pickups_collected", "seconds")])
                grade = grade_task(task, info, terminated=terminated, truncated=truncated)
                if grade["status"] != "running" or terminated or truncated:
                    batch_stop_reason = grade["reason"] or grade["status"]
                    break
                if (isinstance(before_info.get("damage"), (int, float))
                        and isinstance(info.get("damage"), (int, float))
                        and info["damage"] > before_info["damage"]):
                    batch_stop_reason = "damage_taken"
                    break
                collected = pickup_delta(before_info, info)
                if collected is not None and collected > 0:
                    batch_stop_reason = "pickup_collected"
                    break
            decision_record["executed_repeat"] = repeat_index + 1
            decision_record["batch_stop_reason"] = batch_stop_reason
            decision_record["execution_seconds"] = time.monotonic() - decision_started
            decision_record["result_objectives"] = objective_values(info)
            decision_record["pickups_collected_after"] = info.get("pickups_collected")
            decision_record["pickup_count_delta"] = pickup_delta(before_info, info)
            decision_record["buff_timers_after"] = buff_timers(obs)
            if isinstance(before_info.get("damage"), (int, float)) and isinstance(info.get("damage"), (int, float)):
                decision_record["damage_delta"] = info["damage"] - before_info["damage"]
            damage_taken_recently = (
                isinstance(before_info.get("damage"), (int, float))
                and isinstance(info.get("damage"), (int, float))
                and info["damage"] > before_info["damage"])
            agent.record_transition(before_obs=before_obs, before_info=before_info,
                action=raw_action, after_obs=obs, after_info=info, grade=grade,
                executed_action=action if shield["intervened"] else None, executed_repeat=repeat_index + 1)
            previous_action = {"move": action.move, "shoot": action.shoot,
                               "requested_repeat": raw_action.repeat,
                               "executed_repeat": repeat_index + 1}
            if shield["intervened"]:
                previous_action["raw_action"] = {"move": raw_action.move,
                                                "shoot": raw_action.shoot,
                                                "repeat": raw_action.repeat}
            previous_grade = grade
            decision_index += 1
            if grade["status"] != "running" or terminated or truncated:
                break
    except ProviderError as error:
        error_category = "provider_" + error.category
    except AgentDecisionError as error:
        error_category = "agent_" + error.category
    except Exception as error:
        error_category = "execution_" + type(error).__name__
    finally:
        if env is not None:
            env.close()
        usage = dict(agent.usage)

    if error_category is not None:
        grade = {"status": "invalid", "reason": error_category, "completed_at": None}
        if decisions and decisions[-1]["batch_stop_reason"] == "executing":
            decisions[-1]["batch_stop_reason"] = error_category
            decisions[-1]["execution_seconds"] = time.monotonic() - decision_started
    decision_count = len(decisions)
    row = {"policy": policy, "task_id": task.task_id, "task_version": task.version,
           "task_sha256": task.sha256, "seed": seed, "difficulty": task.difficulty,
           "task_status": grade["status"], "task_reason": grade["reason"],
           "task_completed_at": grade["completed_at"], "execution_error": error_category,
           "outcome": info.get("outcome"), "seconds": info.get("seconds"),
           "health": info.get("health"), "damage": info.get("damage"),
           "kills": info.get("kills"), "pickups_collected": info.get("pickups_collected"),
           "reward": info.get("reward"), **usage,
           "llm_decisions": decision_count,
           "shield_interventions": shield_interventions,
           "shield_intervention_rate": shield_interventions / decision_count if decision_count else 0.0,
           "survival_guard_interventions": survival_guard_interventions,
           "survival_guard_intervention_rate": survival_guard_interventions / decision_count if decision_count else 0.0,
           "movement_interventions": shield_interventions + survival_guard_interventions,
           "movement_intervention_rate": (shield_interventions + survival_guard_interventions) / decision_count if decision_count else 0.0,
           "wall_seconds": round(time.monotonic() - started, 3)}
    row.update(behavior_metrics(decisions))
    if trace_path:
        trace = {**row, "decisions": decisions, "actions": actions,
                 "rewards": rewards, "states": states,
                 "recent_action_outcomes": agent.history}
        Path(trace_path).write_text(json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8")
    return row


def _known_sum(rows: list[dict], key: str):
    values = [row.get(key) for row in rows]
    if not values or any(type(value) not in (int, float) for value in values):
        return None
    return sum(values)


def evaluate_task_agent(agent: TaskAgent, task: TaskSpec, *, seeds, visible: bool = False,
                        trace_directory: str | Path | None = None,
                        safety_shield: bool = False,
                        survival_guard: bool = False) -> dict:
    seeds = list(seeds)
    if not seeds:
        raise ValueError("at least one evaluation seed is required")
    trace_dir = Path(trace_directory) if trace_directory else None
    if trace_dir:
        trace_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in seeds:
        trace_path = trace_dir / f"{task.task_id}-seed-{seed}.json" if trace_dir else None
        rows.append(evaluate_episode(agent, task, seed=seed, visible=visible,
            trace_path=trace_path, safety_shield=safety_shield,
            survival_guard=survival_guard))
    eligible = [row for row in rows if row["task_status"] in {"success", "failure"}]
    success = sum(row["task_status"] == "success" for row in eligible)
    total_prompt_tokens = _known_sum(rows, "prompt_tokens")
    total_completion_tokens = _known_sum(rows, "completion_tokens")
    total_tokens = (total_prompt_tokens + total_completion_tokens
                    if total_prompt_tokens is not None and total_completion_tokens is not None else None)
    total_model_latency = _known_sum(rows, "model_latency_seconds")
    total_wall_seconds = _known_sum(rows, "wall_seconds")
    total_decisions = sum(row["llm_decisions"] for row in rows)
    total_interventions = sum(row["shield_interventions"] for row in rows)
    total_guard_interventions = sum(row["survival_guard_interventions"] for row in rows)
    policy = ("llm_survival_guard" if survival_guard else
              "llm_safety_shield" if safety_shield else "llm")
    record = {"task_id": task.task_id, "task_version": task.version, "task_sha256": task.sha256,
            "policy": policy,
            "episodes": len(rows), "eligible_episodes": len(eligible), "successes": success,
            "success_rate": success / len(eligible) if eligible else None,
            "budget_qualified_success_rate": success / len(rows),
            "invalid_episodes": len(rows) - len(eligible),
            "total_llm_decisions": total_decisions,
            "total_shield_interventions": total_interventions,
            "shield_intervention_rate": total_interventions / total_decisions if total_decisions else 0.0,
            "total_survival_guard_interventions": total_guard_interventions,
            "survival_guard_intervention_rate": total_guard_interventions / total_decisions if total_decisions else 0.0,
            "total_movement_interventions": total_interventions + total_guard_interventions,
            "movement_intervention_rate": ((total_interventions + total_guard_interventions) / total_decisions
                                            if total_decisions else 0.0),
            "mean_damage": float(np.mean([r["damage"] for r in rows if r["damage"] is not None])) if any(r["damage"] is not None for r in rows) else None,
            "mean_kills": float(np.mean([r["kills"] for r in rows if r["kills"] is not None])) if any(r["kills"] is not None for r in rows) else None,
            "mean_model_latency_seconds": float(np.mean([r["model_latency_seconds"] for r in rows])),
            "total_model_requests": sum(r["model_requests"] for r in rows),
            "total_prompt_tokens": total_prompt_tokens,
            "total_completion_tokens": total_completion_tokens,
            "total_reported_tokens": total_tokens,
            "mean_reported_tokens_per_requested_episode": total_tokens / len(rows) if total_tokens is not None else None,
            "mean_reported_tokens_per_eligible_episode": total_tokens / len(eligible) if total_tokens is not None and eligible else None,
            "mean_reported_tokens_per_success": total_tokens / success if total_tokens is not None and success else None,
            "total_model_latency_seconds": total_model_latency,
            "mean_model_latency_per_requested_episode": total_model_latency / len(rows) if total_model_latency is not None else None,
            "mean_model_latency_per_eligible_episode": total_model_latency / len(eligible) if total_model_latency is not None and eligible else None,
            "mean_model_latency_per_success": total_model_latency / success if total_model_latency is not None and success else None,
            "total_wall_seconds": total_wall_seconds,
            "mean_wall_seconds_per_requested_episode": total_wall_seconds / len(rows) if total_wall_seconds is not None else None,
            "mean_wall_seconds_per_eligible_episode": total_wall_seconds / len(eligible) if total_wall_seconds is not None and eligible else None,
            "mean_wall_seconds_per_success": total_wall_seconds / success if total_wall_seconds is not None and success else None,
            "mean_game_seconds_per_requested_episode": _known_sum(rows, "seconds") / len(rows)
                if _known_sum(rows, "seconds") is not None else None,
            "failure_reasons": {reason: sum(r["task_reason"] == reason for r in rows)
                                for reason in sorted({r["task_reason"] for r in rows if r["task_status"] == "failure"})},
            "invalid_reasons": {reason: sum(r["task_reason"] == reason for r in rows)
                                for reason in sorted({r["task_reason"] for r in rows if r["task_status"] == "invalid"})},
            "rows": rows}
    for metric in ("raw_stationary_ratio", "executed_stationary_ratio", "no_target_fire_ratio",
                   "post_damage_movement_ratio", "objective_progress_ratio"):
        values = [row[metric] for row in rows if type(row.get(metric)) in (int, float)]
        record[f"mean_{metric}_per_episode"] = float(np.mean(values)) if values else None
    known_windows = [row["no_progress_windows_10"] for row in rows
                     if type(row.get("no_progress_windows_10")) is int]
    record["total_no_progress_windows_10"] = sum(known_windows) if known_windows else None
    record["objective_progress_observed_decisions"] = sum(
        row["objective_progress_observed_decisions"] for row in rows)
    record["behavior_episode_count"] = sum(row["behavior_observed_decisions"] > 0 for row in rows)
    return record
