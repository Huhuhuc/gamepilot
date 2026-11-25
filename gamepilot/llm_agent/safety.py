"""Optional movement-only safety filtering for LLM game actions."""
from __future__ import annotations

import numpy as np

from ..policies import DIRECTIONS, rule_action
from .controller import GameAction


DANGER_RADIUS_PX = 64.0
PLAYER_COLLISION_RADIUS_PX = 6.0
POSITION_SCALE_PX = 256.0
ENEMY_RADIUS_SCALE_PX = 64.0


def apply_safety_shield(action: GameAction, obs, *, enabled: bool) -> tuple[GameAction, dict]:
    metadata = {"intervened": False, "reason": "disabled" if not enabled else None,
                "threat_clearance_px": None, "danger_radius_px": DANGER_RADIUS_PX}
    if not enabled:
        return action, metadata

    enemies = np.asarray(obs[12:60], dtype=float).reshape(6, 8)
    active = enemies[enemies[:, 6] > 0.5]
    if not len(active):
        metadata["reason"] = "no_active_enemy"
        return action, metadata

    nearest = active[0]
    relative = nearest[:2]
    center_distance = float(np.linalg.norm(relative) * POSITION_SCALE_PX)
    clearance = center_distance - nearest[7] * ENEMY_RADIUS_SCALE_PX - PLAYER_COLLISION_RADIUS_PX
    metadata["threat_clearance_px"] = float(clearance)
    if clearance > DANGER_RADIUS_PX:
        metadata["reason"] = "threat_outside_radius"
        return action, metadata
    if action.move == 0:
        metadata["reason"] = "stationary_request"
        return action, metadata
    if float(np.dot(DIRECTIONS[action.move], relative)) <= 0.0:
        metadata["reason"] = "movement_not_toward_threat"
        return action, metadata

    safe_move = int(rule_action(obs)[0])
    if safe_move == action.move:
        metadata["reason"] = "rule_policy_same_move"
        return action, metadata
    metadata["intervened"] = True
    metadata["reason"] = "near_threat_moving_toward_enemy"
    return GameAction(move=safe_move, shoot=action.shoot, repeat=action.repeat), metadata


def apply_survival_guard(action: GameAction, obs, *, damage_taken_recently: bool) -> tuple[GameAction, dict]:
    metadata = {"intervened": False, "reason": "no_active_enemy",
                "threat_clearance_px": None, "danger_radius_px": DANGER_RADIUS_PX}
    enemies = np.asarray(obs[12:60], dtype=float).reshape(6, 8)
    active = enemies[enemies[:, 6] > 0.5]
    if not len(active):
        return action, metadata

    nearest = active[0]
    relative = nearest[:2]
    center_distance = float(np.linalg.norm(relative) * POSITION_SCALE_PX)
    clearance = center_distance - nearest[7] * ENEMY_RADIUS_SCALE_PX - PLAYER_COLLISION_RADIUS_PX
    metadata["threat_clearance_px"] = float(clearance)
    if clearance > DANGER_RADIUS_PX:
        metadata["reason"] = "threat_outside_radius"
        return action, metadata

    if action.move == 0:
        reason = "near_threat_stationary_request"
    elif damage_taken_recently and float(np.dot(DIRECTIONS[action.move], relative)) > 0.0:
        reason = "recent_damage_moving_toward_threat"
    else:
        metadata["reason"] = "no_survival_trigger"
        return action, metadata

    safe_move = int(rule_action(obs)[0])
    if safe_move == action.move:
        metadata["reason"] = "rule_policy_same_move"
        return action, metadata
    metadata["intervened"] = True
    metadata["reason"] = reason
    return GameAction(move=safe_move, shoot=action.shoot, repeat=action.repeat), metadata
