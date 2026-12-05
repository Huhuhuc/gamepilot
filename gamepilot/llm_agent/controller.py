"""Task-aware prompting and strict validation for game-control tool calls."""
from __future__ import annotations

from dataclasses import dataclass
import json
import time

from ..tasks import TaskSpec
from .context_compression import compress_history


SYSTEM_PROMPT = """You control a real 2D survival shooter. You MUST call step_game exactly once and return no prose. The environment verifies task success. Direction indices: 0=stay/no shot, 1=right, 2=down-right, 3=down, 4=down-left, 5=left, 6=up-left, 7=up, 8=up-right; screen y increases downward. move and shoot are direction indices, not counts. 0 means do not move or fire. Each visible enemy includes aim_direction: the correct shoot index toward that enemy, and escape_direction: the direction away from it. Each visible pickup includes move_direction toward it. For a kill objective with a visible enemy, shoot using its aim_direction; do not choose 0. Do not remain still while a threat is close. If recent_history shows damage increased or health fell, move using the nearest enemy's escape_direction and reassess; do not repeat the same action that caused damage. Treat pickups as tactical opportunities on every task: speed maps to speed_buff_fraction, rapid_fire to rapid_buff_fraction, and spiral_shot to form_buff_fraction; these fractions are remaining normalized buff timers, so values near zero mean inactive or nearly expired. Compare each item's type and direction with the matching buff, task constraints, nearby enemies, and recent damage. If the task has a pickups objective, pursue enough pickups to satisfy it when consistent with survival. On other tasks, when the route is reasonably safe, prefer an available pickup that grants a currently inactive or nearly expired buff; otherwise prioritize survival and the task, and do not take dangerous detours merely to collect it. If you pursue one, move using its move_direction while continuing to make an appropriate combat choice. repeat is a batch of identical game actions, not a wait duration. To limit model round trips, usually choose the largest safe repeat allowed by tool_limits; choose a shorter batch only when the current state calls for a near-term reaction. The runner checks the task and terminal state after every individual game action and stops the batch immediately when needed. A new damage event or confirmed pickup also ends the current batch and returns the updated state for replanning. Use the current structured observation and bounded recent measured outcomes to complete the objective and preserve health. Missing entities are omitted from the nearest-enemy/pickup lists. Enemy and pickup types use names decoded from game enums."""
ENEMY_TYPES = {0: "basic", 1: "shelled", 2: "fast_small", 3: "bomber"}
PICKUP_TYPES = {0: "speed", 1: "rapid_fire", 2: "spiral_shot"}


def _direction_index(dx: float, dy: float) -> int:
    horizontal = 0 if abs(dx) < 1e-6 else (1 if dx > 0 else -1)
    vertical = 0 if abs(dy) < 1e-6 else (1 if dy > 0 else -1)
    return {(0, 0): 0, (1, 0): 1, (1, 1): 2, (0, 1): 3,
            (-1, 1): 4, (-1, 0): 5, (-1, -1): 6, (0, -1): 7,
            (1, -1): 8}[(horizontal, vertical)]


def _opposite_direction(direction: int) -> int:
    return {0: 0, 1: 5, 2: 6, 3: 7, 4: 8, 5: 1, 6: 2, 7: 3, 8: 4}[direction]


@dataclass(frozen=True)
class GameAction:
    move: int
    shoot: int
    repeat: int


class AgentDecisionError(RuntimeError):
    def __init__(self, category: str):
        super().__init__(category)
        self.category = category


def observation_summary(obs, info: dict) -> dict:
    values = [float(value) for value in obs]
    if len(values) != 76:
        raise ValueError("GamePilot observation must contain 76 values")
    enemies = []
    for index in range(6):
        row = values[12 + 8 * index:20 + 8 * index]
        if row[6] > 0.5:
            aim_direction = _direction_index(row[0], row[1])
            enemies.append({"relative_xy": row[0:2], "aim_direction": aim_direction,
                            "escape_direction": _opposite_direction(aim_direction),
                            "relative_velocity": row[2:4],
                            "health_fraction": row[4],
                            "type": ENEMY_TYPES.get(round(row[5] * 3), "unknown"),
                            "collision_radius": row[7]})
    pickups = []
    for index in range(2):
        row = values[60 + 4 * index:64 + 4 * index]
        if row[3] > 0.5:
            pickups.append({"relative_xy": row[0:2], "move_direction": _direction_index(row[0], row[1]),
                            "type": PICKUP_TYPES.get(round(row[2] * 2), "unknown")})
    return {"episode": {key: info.get(key) for key in
                ("seconds", "health", "damage", "kills", "pickups_collected", "reward")},
            "player": {"normalized_xy": values[0:2], "normalized_velocity": values[2:4],
                       "health_fraction": values[4], "invulnerability_fraction": values[5],
                       "shoot_cooldown_fraction": values[6], "remaining_time_fraction": values[7],
                       "speed_buff_fraction": values[8], "rapid_buff_fraction": values[9],
                       "form_buff_fraction": values[10], "shot_pattern_code": values[11]},
            "nearest_enemies": enemies, "nearest_pickups": pickups,
            "wall_distances": values[68:76]}


class TaskAgent:
    def __init__(self, provider, *, max_repeat: int = 60, repair_attempts: int = 1,
                 max_requests_per_episode: int = 60, max_tokens_per_episode: int | None = None,
                 history_window: int = 4, history_token_budget: int | None = None,
                 keep_recent: int = 2):
        if not 1 <= max_repeat <= 120:
            raise ValueError("max_repeat must be between 1 and 120")
        if repair_attempts not in (0, 1):
            raise ValueError("repair_attempts must be 0 or 1")
        if max_requests_per_episode < 1:
            raise ValueError("max_requests_per_episode must be positive")
        if max_tokens_per_episode is not None and max_tokens_per_episode < 1:
            raise ValueError("max_tokens_per_episode must be positive when set")
        if not 0 <= history_window <= 16:
            raise ValueError("history_window must be between 0 and 16")
        if history_token_budget is not None and (
                isinstance(history_token_budget, bool)
                or not isinstance(history_token_budget, int)
                or history_token_budget < 1):
            raise ValueError("history_token_budget must be a positive integer when set")
        if isinstance(keep_recent, bool) or not isinstance(keep_recent, int) or not 0 <= keep_recent <= 16:
            raise ValueError("keep_recent must be an integer between 0 and 16")
        self.provider = provider
        self.max_repeat = max_repeat
        self.repair_attempts = repair_attempts
        self.max_requests_per_episode = max_requests_per_episode
        self.max_tokens_per_episode = max_tokens_per_episode
        self.history_window = history_window
        self.history_token_budget = history_token_budget
        self.keep_recent = keep_recent
        self.reset_episode()

    def reset_episode(self):
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "model_requests": 0,
                      "repair_attempts": 0, "model_latency_seconds": 0.0}
        self.history = []

    @staticmethod
    def _memory_snapshot(obs, info):
        state = observation_summary(obs, info)
        return {"seconds": info.get("seconds"), "health": info.get("health"),
                "damage": info.get("damage"), "kills": info.get("kills"),
                "pickups_collected": info.get("pickups_collected"),
                "buff_timers": {"speed": state["player"]["speed_buff_fraction"],
                                "rapid_fire": state["player"]["rapid_buff_fraction"],
                                "form": state["player"]["form_buff_fraction"]},
                "nearest_enemy_types": [enemy["type"] for enemy in state["nearest_enemies"]],
                "nearest_pickup_types": [pickup["type"] for pickup in state["nearest_pickups"]]}

    def record_transition(self, *, before_obs, before_info, action, after_obs, after_info,
                          grade, executed_repeat, executed_action=None):
        if self.history_window == 0:
            return
        measured_action = executed_action or action
        before = self._memory_snapshot(before_obs, before_info)
        after = self._memory_snapshot(after_obs, after_info)
        deltas = {}
        for key in ("seconds", "health", "damage", "kills", "pickups_collected"):
            if isinstance(before[key], (int, float)) and isinstance(after[key], (int, float)):
                deltas[key] = after[key] - before[key]
        deltas["buff_timer_changes"] = {
            key: after["buff_timers"][key] - before["buff_timers"][key]
            for key in before["buff_timers"]}
        self.history.append({"action": {"move": measured_action.move,
                                         "shoot": measured_action.shoot,
                                         "requested_repeat": action.repeat,
                                         "executed_repeat": executed_repeat},
                             "before": before, "after": after, "delta": deltas,
                             "task_status": grade["status"], "task_reason": grade["reason"]})
        if executed_action is not None:
            self.history[-1]["raw_action"] = {"move": action.move, "shoot": action.shoot,
                                               "requested_repeat": action.repeat}
        self.history = self.history[-self.history_window:]

    def _prompt_history(self) -> list[dict] | dict:
        if self.history_token_budget is not None:
            return compress_history(self.history, token_budget=self.history_token_budget,
                                    keep_recent=self.keep_recent)
        fields = ("action", "raw_action", "delta", "task_status", "task_reason")
        return [{key: entry[key] for key in fields if key in entry}
                for entry in self.history]

    def decide(self, task: TaskSpec, obs, info: dict, *, decision_index: int,
               previous_action: dict | None = None, previous_grade: dict | None = None):
        objectives = [{"type": item.type, "target": item.target} for item in task.objectives]
        request_data = {"task": {"id": task.task_id, "title": task.title,
                                 "deadline_seconds": task.deadline_seconds,
                                 "objectives": objectives, "max_damage": task.max_damage},
                        "decision_index": decision_index,
                        "previous_action": previous_action,
                        "previous_task_status": previous_grade,
                        "recent_history": self._prompt_history(),
                        "state": observation_summary(obs, info),
                        "tool_limits": {"max_repeat": self.max_repeat}}
        history_compression = None
        if self.history_token_budget is not None:
            history_compression = request_data["recent_history"]
            request_data["recent_history"] = (
                {key: history_compression[key]
                 for key in ("kept_recent", "summaries", "key_events")}
                if history_compression["summaries"] or history_compression["key_events"]
                else history_compression["kept_recent"])
            metrics = {"history_tokens_before": history_compression["estimated_tokens_before"],
                       "history_tokens_after": history_compression["estimated_tokens_after"]}
            metrics["history_tokens_saved"] = max(
                0, metrics["history_tokens_before"] - metrics["history_tokens_after"])
            for key, value in metrics.items():
                self.usage[key] = self.usage.get(key, 0) + value
            self.usage["history_over_budget_decisions"] = (
                self.usage.get("history_over_budget_decisions", 0)
                + int(history_compression["over_budget"]))
            self.usage["history_items_dropped"] = (
                self.usage.get("history_items_dropped", 0) + history_compression["dropped_items"])
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": json.dumps(request_data, ensure_ascii=False)}]
        total_usage = {"prompt_tokens": 0, "completion_tokens": 0, "latency_seconds": 0.0}
        for attempt in range(self.repair_attempts + 1):
            current_prompt = self.usage["prompt_tokens"]
            current_completion = self.usage["completion_tokens"]
            token_total = (current_prompt + current_completion
                           if type(current_prompt) is int and type(current_completion) is int else None)
            if self.usage["model_requests"] >= self.max_requests_per_episode:
                raise AgentDecisionError("request_budget_exhausted")
            if self.max_tokens_per_episode is not None:
                if token_total is None:
                    raise AgentDecisionError("token_usage_unavailable")
                if token_total >= self.max_tokens_per_episode:
                    raise AgentDecisionError("token_budget_exhausted")
            started = time.monotonic()
            self.usage["model_requests"] += 1
            if attempt:
                self.usage["repair_attempts"] += 1
            try:
                response = self.provider.call_tool(messages, max_repeat=self.max_repeat)
            finally:
                latency = time.monotonic() - started
                self.usage["model_latency_seconds"] += latency
                total_usage["latency_seconds"] += latency
            response_prompt = response.usage.get("prompt_tokens")
            response_completion = response.usage.get("completion_tokens")
            for key, value in (("prompt_tokens", response_prompt),
                               ("completion_tokens", response_completion)):
                if type(value) is not int:
                    self.usage[key] = None
                    total_usage[key] = None
                else:
                    if self.usage[key] is not None:
                        self.usage[key] += value
                    if total_usage[key] is not None:
                        total_usage[key] += value
            if self.max_tokens_per_episode is not None and (
                    type(response_prompt) is not int or type(response_completion) is not int):
                raise AgentDecisionError("token_usage_unavailable")
            token_total = (self.usage["prompt_tokens"] + self.usage["completion_tokens"]
                           if type(self.usage["prompt_tokens"]) is int
                           and type(self.usage["completion_tokens"]) is int else None)
            if self.max_tokens_per_episode is not None and token_total > self.max_tokens_per_episode:
                raise AgentDecisionError("token_budget_exhausted")
            action, error = self._validate(response.tool_name, response.arguments)
            if error is None:
                if history_compression is not None:
                    return action, {**total_usage, "latency_seconds": total_usage["latency_seconds"],
                                    "repair_attempts": attempt,
                                    "history_tokens_before": metrics["history_tokens_before"],
                                    "history_tokens_after": metrics["history_tokens_after"],
                                    "history_tokens_saved": metrics["history_tokens_saved"],
                                    "history_over_budget": history_compression["over_budget"],
                                    "history_items_dropped": history_compression["dropped_items"]}
                return action, {**total_usage, "latency_seconds": total_usage["latency_seconds"],
                                "repair_attempts": attempt}
            if attempt == self.repair_attempts:
                raise AgentDecisionError(error)
            messages.extend([{"role": "assistant", "content": response.assistant_message.get("content", "")},
                             {"role": "user", "content": f"Tool call rejected: {error}. Call step_game once using only integer arguments within the declared limits."}])
        raise AgentDecisionError("invalid_tool_call")

    def _validate(self, name: str | None, arguments: object):
        if name != "step_game":
            return None, "missing_or_unknown_tool"
        if not isinstance(arguments, dict) or set(arguments) != {"move", "shoot", "repeat"}:
            return None, "invalid_tool_arguments"
        move, shoot, repeat = arguments["move"], arguments["shoot"], arguments["repeat"]
        if any(type(value) is not int for value in (move, shoot, repeat)):
            return None, "tool_arguments_must_be_integers"
        if not (0 <= move <= 8 and 0 <= shoot <= 8 and 1 <= repeat <= self.max_repeat):
            return None, "tool_argument_out_of_range"
        return GameAction(move, shoot, repeat), None
