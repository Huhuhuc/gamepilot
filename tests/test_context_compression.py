import copy
import math

import pytest

from gamepilot.llm_agent.context_compression import approx_token_count, compress_history


def _entry(index, *, move=None, damage=0, status="running", delta_extra=None):
    delta = {"damage": damage, "kills": index % 2, "pickups_collected": index % 3}
    if delta_extra:
        delta.update(delta_extra)
    return {"action": {"move": index % 3 if move is None else move, "shoot": 8},
            "delta": delta, "task_status": status, "task_reason": status}


def test_approx_token_count_uses_serialized_character_count_divided_by_four():
    value = {"文字": "abcde"}
    expected = math.ceil(len('{"文字": "abcde"}') / 4)
    assert approx_token_count(value) == expected


def test_keeps_recent_entries_in_order_and_preserves_missing_fields():
    history = [_entry(i) for i in range(5)]
    history[4].pop("delta")

    result = compress_history(history, token_budget=10_000, keep_recent=2)

    assert result["kept_recent"] == history[-2:]
    assert "delta" not in result["kept_recent"][-1]
    assert result["summaries"][0]["window"] == {"start": 0, "end": 2}
    assert result["summaries"][0]["episodes"] == 3


def test_empty_history_and_zero_recent_are_supported():
    empty = compress_history([], token_budget=20, keep_recent=0)
    assert empty["kept_recent"] == []
    assert empty["summaries"] == []
    assert empty["key_events"] == []
    assert empty["estimated_tokens_before"] == 1
    assert empty["over_budget"] is False

    result = compress_history([_entry(0), _entry(1, damage=1)], token_budget=10_000,
                              keep_recent=0)
    assert result["kept_recent"] == []
    assert [event["history_index"] for event in result["key_events"]] == [1]


def test_collected_pickup_is_retained_as_a_key_event():
    history = [_entry(i, delta_extra={"pickups_collected": 1 if i == 1 else 0})
               for i in range(8)]

    result = compress_history(history, token_budget=10_000, keep_recent=1)

    assert [event["history_index"] for event in result["key_events"]] == [1]
    assert result["key_events"][0]["event"]["delta"]["pickups_collected"] == 1


def test_summary_aggregates_numeric_deltas_and_resolves_action_ties_by_first_seen():
    history = [_entry(0, move=4, delta_extra={"kills": "unknown"}),
               _entry(1, move=5, status="success"),
               _entry(2, move=5), _entry(3, move=4)]

    result = compress_history(history, token_budget=10_000, keep_recent=0)
    summary = result["summaries"][0]

    assert summary["dominant_action"] == {"move": 4, "shoot": 8}
    assert summary["damage_delta_sum"] == 0
    assert summary["kills_delta_sum"] == 2
    assert summary["pickups_delta_sum"] == 3
    assert summary["dropped_items"] == 2
    assert summary["status_changes"] == [
        {"history_index": 1, "status": "success"},
        {"history_index": 2, "status": "running"}]
    assert [event["history_index"] for event in result["key_events"]] == [1, 2]


def test_status_transitions_at_summary_chunk_boundaries_are_retained():
    history = [_entry(i, status="success" if i == 4 else "running") for i in range(9)]

    result = compress_history(history, token_budget=10_000, keep_recent=0)

    assert result["summaries"][1]["status_changes"] == [
        {"history_index": 4, "status": "success"},
        {"history_index": 5, "status": "running"}]


def test_budget_prunes_oldest_summary_chunks_but_preserves_key_events_and_recent():
    history = [_entry(i, damage=1 if i == 1 else 0,
                      status="failure" if i == 7 else "running") for i in range(12)]
    roomy = compress_history(history, token_budget=10_000, keep_recent=2)
    budget = approx_token_count({"kept_recent": roomy["kept_recent"],
                                 "summaries": roomy["summaries"][-1:],
                                 "key_events": roomy["key_events"]})

    result = compress_history(history, token_budget=budget, keep_recent=2)

    assert result["kept_recent"] == history[-2:]
    assert [event["history_index"] for event in result["key_events"]] == [1, 2, 4, 5, 7, 8, 10, 11]
    assert result["dropped_items"] > 0
    assert result["estimated_tokens_after"] <= roomy["estimated_tokens_after"]
    assert result["over_budget"] is False


def test_small_budget_never_increases_size_and_reports_unavoidable_recent_overflow():
    history = [_entry(i) for i in range(6)]
    sizes = [compress_history(history, token_budget=budget, keep_recent=2)[
        "estimated_tokens_after"] for budget in (1, 20, 100, 10_000)]
    assert sizes == sorted(sizes)

    recent_only_size = approx_token_count(history[-2:])
    overflow = compress_history(history, token_budget=recent_only_size - 1, keep_recent=2)
    assert overflow["kept_recent"] == history[-2:]
    assert overflow["over_budget"] is True


def test_compression_is_deterministic_and_does_not_mutate_history():
    history = [_entry(i, damage=1 if i == 2 else 0) for i in range(9)]
    original = copy.deepcopy(history)

    first = compress_history(history, token_budget=200, keep_recent=2)
    second = compress_history(history, token_budget=200, keep_recent=2)

    assert first == second
    assert history == original
    assert first["token_estimation"] == "approx_char_div_4"
    assert first["estimated_tokens_before"] == approx_token_count(history)


@pytest.mark.parametrize("kwargs", [
    {"token_budget": 0}, {"token_budget": -1}, {"token_budget": True},
    {"token_budget": 10, "keep_recent": -1},
    {"token_budget": 10, "keep_recent": 17},
    {"token_budget": 10, "keep_recent": True},
])
def test_invalid_compression_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        compress_history([], **kwargs)
