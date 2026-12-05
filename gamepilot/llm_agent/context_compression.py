"""Deterministic prompt-history compression; offline utility, not production memory."""
from __future__ import annotations

import json
import math
from numbers import Real
from typing import Callable


HISTORY_FIELDS = ("action", "raw_action", "delta", "task_status", "task_reason")
SUMMARY_CHUNK_SIZE = 4
DELTA_FIELDS = ("damage", "kills", "pickups_collected")


def approx_token_count(value: object) -> int:
    """Estimate size as serialized characters / 4; this is not tokenizer output."""
    serialized = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return math.ceil(len(serialized) / 4)


def _project(entry: dict) -> dict:
    return {key: entry[key] for key in HISTORY_FIELDS if key in entry}


def _numeric(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, Real):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return True


def _is_key_event(entry: dict) -> bool:
    delta = entry.get("delta")
    damage = delta.get("damage") if isinstance(delta, dict) else None
    pickups = delta.get("pickups_collected") if isinstance(delta, dict) else None
    damaged = _numeric(damage) and damage > 0
    collected_pickup = _numeric(pickups) and pickups > 0
    status = entry.get("task_status")
    return bool(damaged or collected_pickup or (status is not None and status != "running"))


def _summary_chunk(history: list[dict], start: int, end: int) -> dict:
    entries = history[start:end]
    totals = {field: 0.0 for field in DELTA_FIELDS}
    action_counts: dict[str, tuple[dict, int, int]] = {}
    status_changes = []
    previous_status = history[start - 1].get("task_status") if start else None

    for index, entry in enumerate(entries, start=start):
        delta = entry.get("delta")
        if isinstance(delta, dict):
            for field in DELTA_FIELDS:
                value = delta.get(field)
                if _numeric(value):
                    totals[field] += value

        action = entry.get("action")
        if isinstance(action, dict):
            action_key = json.dumps(action, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            if action_key in action_counts:
                prior, count, first_index = action_counts[action_key]
                action_counts[action_key] = (prior, count + 1, first_index)
            else:
                action_counts[action_key] = (action, 1, index)

        status = entry.get("task_status")
        if status is not None and previous_status is not None and status != previous_status:
            status_changes.append({"history_index": index, "status": status})
        previous_status = status

    dominant_action = None
    if action_counts:
        dominant_action = min(action_counts.values(), key=lambda item: (-item[1], item[2]))[0]

    retained_key_events = sum(_is_key_event(entry) for entry in entries)
    return {"window": {"start": start, "end": end - 1},
            "episodes": len(entries),
            "damage_delta_sum": totals["damage"],
            "kills_delta_sum": totals["kills"],
            "pickups_delta_sum": totals["pickups_collected"],
            "dominant_action": dominant_action,
            "status_changes": status_changes,
            "dropped_items": len(entries) - retained_key_events}


def compress_history(history: list[dict], *, token_budget: int, keep_recent: int = 2,
                     counter: Callable[[object], int] | None = None) -> dict:
    """Compress projected action history with stable summaries and mandatory recent/key events.

    The returned size fields use an approximate character-count estimator unless a
    deterministic counter is injected. This mechanism is offline and not production memory.
    """
    if isinstance(token_budget, bool) or not isinstance(token_budget, int) or token_budget < 1:
        raise ValueError("token_budget must be a positive integer")
    if isinstance(keep_recent, bool) or not isinstance(keep_recent, int) or not 0 <= keep_recent <= 16:
        raise ValueError("keep_recent must be an integer between 0 and 16")

    count = counter or approx_token_count
    projected = [_project(entry) for entry in history]
    split_at = max(0, len(projected) - keep_recent)
    older = projected[:split_at]
    recent = projected[split_at:]
    summaries = [_summary_chunk(older, start, min(start + SUMMARY_CHUNK_SIZE, len(older)))
                 for start in range(0, len(older), SUMMARY_CHUNK_SIZE)]
    key_events = [{"history_index": index, "event": entry.copy()}
                  for index, entry in enumerate(projected) if _is_key_event(entry)]
    before = count(projected)
    dropped_items = 0

    def prompt_payload() -> dict:
        return {"kept_recent": recent, "summaries": summaries, "key_events": key_events}

    def prompt_content() -> object:
        if not summaries and not key_events:
            return recent
        return prompt_payload()

    estimated_after = count(prompt_content())
    while estimated_after > token_budget and summaries:
        removed = summaries.pop(0)
        start = removed["window"]["start"]
        end = removed["window"]["end"]
        retained_events = sum(start <= event["history_index"] <= end for event in key_events)
        dropped_items += removed["episodes"] - retained_events
        estimated_after = count(prompt_content())

    return {**prompt_payload(),
            "dropped_items": dropped_items,
            "estimated_tokens_before": before,
            "estimated_tokens_after": estimated_after,
            "compression_ratio": round(estimated_after / before, 6) if before else 1.0,
            "token_estimation": "approx_char_div_4",
            "over_budget": estimated_after > token_budget}
