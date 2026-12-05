"""Validate seed-paired task runs and produce a compact comparison report."""
from __future__ import annotations

import csv
import html
import json
import math
from pathlib import Path


def _load(path: str | Path) -> dict:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read results JSON: {path}") from error
    if not isinstance(value, dict) or not isinstance(value.get("tasks"), list):
        raise ValueError(f"invalid task results file: {path}")
    return value


def _select(data: dict, task_id: str, policy: str) -> dict:
    matches = [record for record in data["tasks"]
               if record.get("task_id") == task_id and record.get("policy") == policy]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one {policy} record for task {task_id}")
    record = matches[0]
    rows = record.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{policy} record has no episode rows")
    if not record.get("task_sha256"):
        raise ValueError(f"{policy} record is missing task hash")
    seeds = [row.get("seed") for row in rows]
    if any(type(seed) is not int for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError(f"{policy} record contains invalid or duplicate seeds")
    return record


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054):
    if total <= 0:
        return None
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [max(0.0, center - margin), min(1.0, center + margin)]


def compare_task_runs(baseline_path: str | Path, llm_path: str | Path, *,
                      task_id: str, baseline_policy: str = "rule", llm_policy: str = "llm") -> dict:
    baseline_data = _load(baseline_path)
    llm_data = _load(llm_path)
    baseline = _select(baseline_data, task_id, baseline_policy)
    llm = _select(llm_data, task_id, llm_policy)
    if baseline["task_sha256"] != llm["task_sha256"]:
        raise ValueError("task definition hashes differ")
    # A task hash alone cannot prove that the underlying game implementation matches.
    if "code_sha256" in baseline_data or "code_sha256" in llm_data:
        left_code, right_code = baseline_data.get("code_sha256"), llm_data.get("code_sha256")
        if not isinstance(left_code, str) or not left_code or not isinstance(right_code, str) or not right_code:
            raise ValueError("comparison missing code_sha256")
        if left_code != right_code:
            raise ValueError("comparison settings differ: code_sha256")
    if baseline_data.get("evaluation_manifest_sha256") != llm_data.get("evaluation_manifest_sha256"):
        if baseline_data.get("evaluation_manifest_sha256") is not None or llm_data.get("evaluation_manifest_sha256") is not None:
            raise ValueError("evaluation manifest hashes differ")
    if baseline_policy in {"llm", "llm_safety_shield", "llm_survival_guard"}:
        for data, expected_policy, side in (
                (baseline_data, baseline_policy, "baseline"),
                (llm_data, llm_policy, "comparison")):
            declared_policy = data.get("policy")
            if declared_policy is not None and declared_policy != expected_policy:
                raise ValueError(f"{side} declared policy does not match selected policy")
        for key in ("provider", "model", "code_sha256", "max_repeat", "history_window",
                    "request_budget_per_episode", "token_budget_per_episode",
                    "request_timeout_seconds", "max_completion_tokens_per_request"):
            if key not in baseline_data or key not in llm_data:
                raise ValueError(f"LLM comparison missing setting: {key}")
            if baseline_data[key] != llm_data[key]:
                raise ValueError(f"LLM comparison settings differ: {key}")
        if ("base_url" in baseline_data or "base_url" in llm_data) and (
                baseline_data.get("base_url") != llm_data.get("base_url")):
            raise ValueError("LLM comparison settings differ: base_url")
    baseline_rows = {row["seed"]: row for row in baseline["rows"]}
    llm_rows = {row["seed"]: row for row in llm["rows"]}
    if set(baseline_rows) != set(llm_rows):
        raise ValueError("episode seed sets differ")

    pairs = []
    for seed in sorted(baseline_rows):
        b_row, l_row = baseline_rows[seed], llm_rows[seed]
        b_status = b_row.get("task_status")
        l_status = l_row.get("task_status")
        if b_status not in {"success", "failure", "invalid", "incomplete"}:
            raise ValueError(f"invalid baseline task status for seed {seed}")
        if l_status not in {"success", "failure", "invalid", "incomplete"}:
            raise ValueError(f"invalid LLM task status for seed {seed}")
        pairs.append({"seed": seed, "baseline_status": b_status,
                      "llm_status": l_status,
                      "baseline_reason": b_row.get("task_reason"),
                      "llm_reason": l_row.get("task_reason"),
                      "baseline_seconds": b_row.get("seconds"),
                      "llm_seconds": l_row.get("seconds"),
                      "baseline_damage": b_row.get("damage"),
                      "llm_damage": l_row.get("damage"),
                      "baseline_kills": b_row.get("kills"),
                      "llm_kills": l_row.get("kills")})
        for prefix, row in (("baseline", b_row), ("llm", l_row)):
            for key in ("shield_interventions", "survival_guard_interventions",
                        "movement_interventions", "llm_decisions", "model_requests",
                        "prompt_tokens", "completion_tokens", "model_latency_seconds",
                        "raw_stationary_ratio", "executed_stationary_ratio",
                        "no_target_fire_ratio", "post_damage_movement_ratio",
                        "objective_progress_ratio", "no_progress_windows_10"):
                pairs[-1][f"{prefix}_{key}"] = row.get(key)

    b_valid = [row for row in baseline_rows.values() if row.get("task_status") in {"success", "failure"}]
    l_valid = [row for row in llm_rows.values() if row.get("task_status") in {"success", "failure"}]
    b_successes = sum(row.get("task_status") == "success" for row in b_valid)
    l_successes = sum(row.get("task_status") == "success" for row in l_valid)
    paired = [pair for pair in pairs if pair["baseline_status"] in {"success", "failure"}
              and pair["llm_status"] in {"success", "failure"}]
    llm_only = sum(pair["llm_status"] == "success" and pair["baseline_status"] == "failure" for pair in paired)
    baseline_only = sum(pair["baseline_status"] == "success" and pair["llm_status"] == "failure" for pair in paired)
    b_rate = b_successes / len(b_valid) if b_valid else None
    l_rate = l_successes / len(l_valid) if l_valid else None
    paired_delta = (sum(pair["llm_status"] == "success" for pair in paired) / len(paired)
                    - sum(pair["baseline_status"] == "success" for pair in paired) / len(paired)) if paired else None
    return {"task_id": task_id, "task_sha256": baseline["task_sha256"],
            "benchmark_id": baseline_data.get("benchmark_id"),
            "evaluation_manifest_sha256": baseline_data.get("evaluation_manifest_sha256"),
            "baseline_policy": baseline_policy, "llm_policy": llm_policy,
            "llm_provider": llm_data.get("provider"),
            "llm_model": llm_data.get("model"), "seed_count": len(pairs),
            "baseline": {"episodes": len(baseline_rows), "valid_episodes": len(b_valid),
                "invalid_or_incomplete": len(baseline_rows) - len(b_valid),
                "successes": b_successes, "success_rate": b_rate,
                "budget_qualified_success_rate": b_successes / len(baseline_rows),
                "wilson_95": wilson_interval(b_successes, len(b_valid)),
                **_cost_summary(list(baseline_rows.values())),
                **_behavior_summary(list(baseline_rows.values()))},
            "llm": {"episodes": len(llm_rows), "valid_episodes": len(l_valid),
                "invalid_or_incomplete": len(llm_rows) - len(l_valid),
                "successes": l_successes, "success_rate": l_rate,
                "budget_qualified_success_rate": l_successes / len(llm_rows),
                "wilson_95": wilson_interval(l_successes, len(l_valid)),
                **_cost_summary(list(llm_rows.values())),
                **_behavior_summary(list(llm_rows.values()))},
            "paired": {"valid_pairs": len(paired), "llm_only_successes": llm_only,
                "baseline_only_successes": baseline_only,
                "ties": len(paired) - llm_only - baseline_only,
                "success_rate_delta": paired_delta},
            "episodes": pairs}


def _cost_summary(rows: list[dict]) -> dict:
    """Keep absent usage as unknown, and include invalid-episode costs."""
    totals = {}
    for key in ("shield_interventions", "survival_guard_interventions", "llm_decisions", "model_requests", "prompt_tokens",
                "completion_tokens", "model_latency_seconds", "wall_seconds", "seconds"):
        values = [row.get(key) for row in rows]
        totals[f"total_{key}"] = (sum(values) if all(isinstance(v, (int, float)) for v in values)
                                   else None)
    movement_values = [row.get("movement_interventions") if "movement_interventions" in row
                       else (row.get("shield_interventions", 0)
                             + row.get("survival_guard_interventions", 0)
                             if "shield_interventions" in row else None)
                       for row in rows]
    totals["total_movement_interventions"] = (
        sum(movement_values) if all(isinstance(value, (int, float)) for value in movement_values)
        else None)
    decisions = totals["total_llm_decisions"]
    shield_count = totals["total_shield_interventions"]
    movement_count = totals["total_movement_interventions"]
    totals["shield_intervention_rate"] = (None if shield_count is None or decisions is None else
                                         shield_count / decisions if decisions else 0.0)
    totals["movement_intervention_rate"] = (None if movement_count is None or decisions is None else
                                           movement_count / decisions if decisions else 0.0)
    prompt, completion = totals["total_prompt_tokens"], totals["total_completion_tokens"]
    reported_tokens = prompt + completion if prompt is not None and completion is not None else None
    episodes = len(rows)
    eligible = sum(row.get("task_status") in {"success", "failure"} for row in rows)
    successes = sum(row.get("task_status") == "success" for row in rows)
    totals["total_reported_tokens"] = reported_tokens
    totals["mean_reported_tokens_per_requested_episode"] = (
        reported_tokens / episodes if reported_tokens is not None and episodes else None)
    totals["mean_reported_tokens_per_eligible_episode"] = (
        reported_tokens / eligible if reported_tokens is not None and eligible else None)
    totals["mean_reported_tokens_per_success"] = (
        reported_tokens / successes if reported_tokens is not None and successes else None)
    latency = totals["total_model_latency_seconds"]
    totals["mean_model_latency_per_requested_episode"] = (
        latency / episodes if latency is not None and episodes else None)
    totals["mean_model_latency_per_eligible_episode"] = (
        latency / eligible if latency is not None and eligible else None)
    totals["mean_model_latency_per_success"] = (
        latency / successes if latency is not None and successes else None)
    wall = totals["total_wall_seconds"]
    totals["mean_wall_seconds_per_requested_episode"] = (
        wall / episodes if wall is not None and episodes else None)
    totals["mean_wall_seconds_per_eligible_episode"] = (
        wall / eligible if wall is not None and eligible else None)
    totals["mean_wall_seconds_per_success"] = (
        wall / successes if wall is not None and successes else None)
    game_seconds = totals["total_seconds"]
    totals["mean_game_seconds_per_requested_episode"] = (
        game_seconds / episodes if game_seconds is not None and episodes else None)
    return totals


def _behavior_summary(rows: list[dict]) -> dict:
    result = {}
    for key in ("raw_stationary_ratio", "executed_stationary_ratio", "no_target_fire_ratio",
                "post_damage_movement_ratio", "objective_progress_ratio"):
        values = [row[key] for row in rows if type(row.get(key)) in (int, float)]
        result[f"mean_{key}_per_episode"] = sum(values) / len(values) if values else None
    windows = [row["no_progress_windows_10"] for row in rows
               if type(row.get("no_progress_windows_10")) is int]
    result["total_no_progress_windows_10"] = sum(windows) if windows else None
    result["behavior_episode_count"] = sum(
        type(row.get("raw_stationary_ratio")) in (int, float) for row in rows)
    return result


def write_comparison(result: dict, output: str | Path) -> None:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    with (output / "episodes.csv").open("w", newline="", encoding="utf-8-sig") as file:
        columns = list(result["episodes"][0]) if result["episodes"] else []
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(result["episodes"])
    def rate_text(value):
        return "n/a" if value is None else f"{value:.1%}"
    def ci_text(value):
        return "n/a" if value is None else f"[{value[0]:.1%}, {value[1]:.1%}]"
    b, l, p = result["baseline"], result["llm"], result["paired"]
    report = ('<!doctype html><html lang="zh"><meta charset="utf-8"><title>GamePilot 配对任务对照</title>'
        '<style>body{background:#f5f0e8;color:#25221e;font:16px system-ui;margin:48px auto;max-width:1050px;padding:20px}'
        'h1{border-left:5px solid #c56b32;padding-left:16px}table{width:100%;border-collapse:collapse}'
        'td,th{text-align:left;padding:12px;border-bottom:1px solid #d5ccc0}</style>'
        f'<h1>GamePilot · 配对任务对照</h1><p>{html.escape(result["task_id"])} · '
        f'{html.escape(str(result.get("llm_model") or "LLM"))} · {result["seed_count"]} 个共同种子</p>'
        '<table><tr><th>策略</th><th>有效局</th><th>成功</th><th>有效局成功率</th><th>预算内完成率</th><th>Wilson 95% 区间</th><th>无效/截断</th></tr>'
        f'<tr><td>{html.escape(result["baseline_policy"])}</td><td>{b["valid_episodes"]}/{b["episodes"]}</td>'
        f'<td>{b["successes"]}</td><td>{rate_text(b["success_rate"])}</td><td>{rate_text(b["budget_qualified_success_rate"])}</td><td>{ci_text(b["wilson_95"])}</td><td>{b["invalid_or_incomplete"]}</td></tr>'
        f'<tr><td>{html.escape(result.get("llm_policy", "llm"))}</td><td>{l["valid_episodes"]}/{l["episodes"]}</td><td>{l["successes"]}</td>'
        f'<td>{rate_text(l["success_rate"])}</td><td>{rate_text(l["budget_qualified_success_rate"])}</td><td>{ci_text(l["wilson_95"])}</td><td>{l["invalid_or_incomplete"]}</td></tr></table>'
        f'<p>仅双方均有效的配对局：{p["valid_pairs"]}；LLM 单独成功 {p["llm_only_successes"]} 局，基线单独成功 {p["baseline_only_successes"]} 局；配对成功率差 {rate_text(p["success_rate_delta"])}。</p>'
        '<p>置信区间为各策略成功率的 Wilson 区间；配对差值为描述性统计，不代表显著性检验。逐局数据见 episodes.csv。</p>')
    report += ('<table><tr><th>策略</th><th>移动干预/决策</th><th>生存 guard 干预</th>'
               '<th>请求数</th><th>Prompt Token</th><th>Completion Token</th>'
               '<th>Token/请求局</th><th>Token/有效局</th><th>Token/成功</th>'
               '<th>静止请求</th><th>无目标开火</th><th>受伤后移动</th><th>目标进展</th>'
               '<th>无进展窗口</th><th>模型耗时/请求局</th><th>模型耗时/有效局</th>'
               '<th>总耗时/请求局</th><th>游戏秒数/请求局</th></tr>')
    def show(value):
        return '-' if value is None else html.escape(str(round(value, 3) if isinstance(value, float) else value))
    for label, metrics in ((result["baseline_policy"], b), (result.get("llm_policy", "llm"), l)):
        report += (f'<tr><td>{html.escape(label)}</td>'
                   f'<td>{show(metrics.get("total_movement_interventions"))}/{show(metrics.get("total_llm_decisions"))}</td>'
                   f'<td>{show(metrics.get("total_survival_guard_interventions"))}</td>'
                   + ''.join(f'<td>{show(metrics.get(key))}</td>' for key in (
                       "total_model_requests", "total_prompt_tokens", "total_completion_tokens",
                       "mean_reported_tokens_per_requested_episode",
                       "mean_reported_tokens_per_eligible_episode",
                       "mean_reported_tokens_per_success",
                       "mean_raw_stationary_ratio_per_episode",
                       "mean_no_target_fire_ratio_per_episode",
                       "mean_post_damage_movement_ratio_per_episode",
                       "mean_objective_progress_ratio_per_episode",
                       "total_no_progress_windows_10",
                       "mean_model_latency_per_requested_episode",
                       "mean_model_latency_per_eligible_episode",
                       "mean_wall_seconds_per_requested_episode",
                       "mean_game_seconds_per_requested_episode")) + '</tr>')
    report += '</table><p>成本包含无效局；缺失计数显示为 -。屏蔽策略为规则辅助，不能归因为基础模型能力提升。</p></html>'
    (output / "report.html").write_text(report, encoding="utf-8")
