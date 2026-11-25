import importlib

import numpy as np
import pytest

from gamepilot.llm_agent.controller import GameAction


def _filter():
    module = importlib.import_module("gamepilot.llm_agent.safety")
    return module.apply_safety_shield


def _survival_guard():
    module = importlib.import_module("gamepilot.llm_agent.safety")
    return module.apply_survival_guard


def _observation(*, enemy_x=None, enemy_y=0.0, enemy_radius=8.0):
    obs = np.zeros(76, dtype=np.float32)
    obs[68:76] = 1.0
    if enemy_x is not None:
        obs[12] = enemy_x / 256.0
        obs[13] = enemy_y / 256.0
        obs[18] = 1.0
        obs[19] = enemy_radius / 64.0
    return obs


def test_shield_intervenes_at_exact_surface_clearance_boundary():
    apply_safety_shield = _filter()
    obs = _observation(enemy_x=78.0)
    raw = GameAction(move=1, shoot=8, repeat=3)

    executed, metadata = apply_safety_shield(raw, obs, enabled=True)

    assert metadata["intervened"] is True
    assert metadata["reason"] == "near_threat_moving_toward_enemy"
    assert metadata["threat_clearance_px"] == pytest.approx(64.0)
    assert metadata["danger_radius_px"] == 64.0
    assert executed == GameAction(move=5, shoot=8, repeat=3)


@pytest.mark.parametrize(
    ("move", "enemy_x", "enemy_y", "reason"),
    [
        (1, 78.25, 0.0, "threat_outside_radius"),
        (0, 78.0, 0.0, "stationary_request"),
        (5, 78.0, 0.0, "movement_not_toward_threat"),
        (3, 78.0, 0.0, "movement_not_toward_threat"),
    ],
)
def test_shield_leaves_safe_or_nonmoving_requests_unchanged(move, enemy_x, enemy_y, reason):
    apply_safety_shield = _filter()
    raw = GameAction(move=move, shoot=4, repeat=7)

    executed, metadata = apply_safety_shield(
        raw, _observation(enemy_x=enemy_x, enemy_y=enemy_y), enabled=True)

    assert executed == raw
    assert metadata["intervened"] is False
    assert metadata["reason"] == reason


def test_shield_ignores_inactive_enemy_records():
    apply_safety_shield = _filter()
    raw = GameAction(move=1, shoot=2, repeat=5)

    executed, metadata = apply_safety_shield(raw, _observation(), enabled=True)

    assert executed == raw
    assert metadata["intervened"] is False
    assert metadata["reason"] == "no_active_enemy"
    assert metadata["threat_clearance_px"] is None


def test_disabled_shield_preserves_action_and_reports_disabled():
    apply_safety_shield = _filter()
    raw = GameAction(move=1, shoot=6, repeat=9)

    executed, metadata = apply_safety_shield(
        raw, _observation(enemy_x=78.0), enabled=False)

    assert executed == raw
    assert metadata["intervened"] is False
    assert metadata["reason"] == "disabled"


def test_shield_does_not_count_an_unchanged_rule_recommendation(monkeypatch):
    apply_safety_shield = _filter()
    monkeypatch.setattr(
        "gamepilot.llm_agent.safety.rule_action",
        lambda _obs: np.asarray([1, 8], dtype=np.int64),
    )
    raw = GameAction(move=1, shoot=8, repeat=3)

    executed, metadata = apply_safety_shield(
        raw, _observation(enemy_x=78.0), enabled=True)

    assert executed == raw
    assert metadata["intervened"] is False
    assert metadata["reason"] == "rule_policy_same_move"


def test_shield_preserves_shoot_repeat_when_rule_recommends_staying(monkeypatch):
    apply_safety_shield = _filter()
    monkeypatch.setattr("gamepilot.llm_agent.safety.rule_action", lambda obs: np.array([0, 2]))
    result, meta = apply_safety_shield(GameAction(1, 8, 60), _observation(enemy_x=78), enabled=True)
    assert result == GameAction(0, 8, 60)
    assert meta["intervened"] is True


def test_survival_guard_moves_stationary_action_near_threat(monkeypatch):
    apply_survival_guard = _survival_guard()
    monkeypatch.setattr("gamepilot.llm_agent.safety.rule_action", lambda _obs: np.array([5, 2]))
    raw = GameAction(move=0, shoot=8, repeat=17)

    executed, metadata = apply_survival_guard(
        raw, _observation(enemy_x=78.0), damage_taken_recently=False)

    assert executed == GameAction(move=5, shoot=8, repeat=17)
    assert metadata["intervened"] is True
    assert metadata["reason"] == "near_threat_stationary_request"
    assert metadata["threat_clearance_px"] == pytest.approx(64.0)


def test_survival_guard_uses_damage_trigger_for_toward_move(monkeypatch):
    apply_survival_guard = _survival_guard()
    monkeypatch.setattr("gamepilot.llm_agent.safety.rule_action", lambda _obs: np.array([5, 8]))
    raw = GameAction(move=1, shoot=8, repeat=4)

    executed, metadata = apply_survival_guard(
        raw, _observation(enemy_x=78.0), damage_taken_recently=True)

    assert executed == GameAction(move=5, shoot=8, repeat=4)
    assert metadata["intervened"] is True
    assert metadata["reason"] == "recent_damage_moving_toward_threat"


@pytest.mark.parametrize(("move", "damaged"), [(5, True), (3, True), (1, False)])
def test_survival_guard_preserves_away_tangential_or_untriggered_moves(move, damaged):
    apply_survival_guard = _survival_guard()
    raw = GameAction(move=move, shoot=2, repeat=6)

    executed, metadata = apply_survival_guard(
        raw, _observation(enemy_x=78.0), damage_taken_recently=damaged)

    assert executed == raw
    assert metadata["intervened"] is False


def test_survival_guard_does_not_intervene_outside_radius_or_without_enemy(monkeypatch):
    apply_survival_guard = _survival_guard()
    raw = GameAction(move=0, shoot=8, repeat=3)
    for obs, expected in [(_observation(enemy_x=78.25), "threat_outside_radius"),
                          (_observation(), "no_active_enemy")]:
        executed, metadata = apply_survival_guard(
            raw, obs, damage_taken_recently=True)
        assert executed == raw
        assert metadata["intervened"] is False
        assert metadata["reason"] == expected


def test_survival_guard_does_not_count_same_rule_move(monkeypatch):
    apply_survival_guard = _survival_guard()
    monkeypatch.setattr("gamepilot.llm_agent.safety.rule_action", lambda _obs: np.array([0, 2]))
    raw = GameAction(move=0, shoot=8, repeat=3)

    executed, metadata = apply_survival_guard(
        raw, _observation(enemy_x=78.0), damage_taken_recently=False)

    assert executed == raw
    assert metadata["intervened"] is False
    assert metadata["reason"] == "rule_policy_same_move"
