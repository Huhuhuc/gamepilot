# Optional LLM Movement Safety Shield

Date: 2026-11-17
Status: Implemented and validated; see `docs/evaluation-protocol.md` for bounded live diagnostic results.

## Goal

Add an explicitly optional action filter to GamePilot's LLM game evaluator. When a nearby enemy poses an immediate movement risk and the LLM's requested movement heads toward that enemy, the filter may replace only the movement direction with the existing transparent rule policy's movement recommendation. The LLM's firing direction and requested repeat count remain unchanged. Results must identify this as a shielded hybrid policy, not pure LLM control.

## Scope and Non-goals

- Add a `--safety-shield` flag to `evaluate-llm`; the default remains off so existing evaluations retain their raw LLM behavior.
- Evaluate against the existing `kill_target` task and frozen seeds 2000-2004, with provider, model, task hash, repeat limit, request/token budgets, and history window held constant.
- Do not change the task definition, grader, Godot game, PPO policy, prompts, model, or baseline rule policy.
- Do not automatically combine shielded and unshielded episodes in one policy success rate.

## Observed State and Trigger

The environment exposes a 76-value observation. For each active enemy, relative position is stored in indices 0-1 of its 8-value record and normalized by 256 pixels; its collision radius is stored at index 7 and normalized by 64 pixels. The player's collision radius is 6 pixels. The first active enemy record is the nearest enemy because Godot sorts visible enemies by player distance.

For the nearest active enemy, compute center distance in pixels as `hypot(relative_x, relative_y) * 256`, then surface clearance as `center_distance - enemy_radius_normalized * 64 - 6`. The shield is eligible to intervene only when:

1. The nearest enemy is active and surface clearance is at most the fixed 64-pixel danger radius.
2. The requested move is non-zero and its direction has a positive dot product with the vector from player to that enemy, meaning the requested movement has a component toward the threat.

No active enemy, a threat outside the radius, a stationary request, or a movement that is not toward the nearest threat leaves the requested move unchanged. The fixed threshold is recorded in run metadata; this experiment does not tune it against the evaluation seeds.

## Action Filter and Data Flow

The evaluator receives the validated `GameAction`, observation, and shield setting. With the shield disabled it executes the existing action unchanged. With the shield enabled it evaluates the trigger above. On an eligible intervention, it obtains the move direction from the existing `rule_action(observation)` policy and constructs an execution action using that move and the original LLM `shoot` and `repeat` values. If the rule policy returns no movement, that is still the filter's recommendation and is recorded as such; the filter does not invent an alternate action. The policy recommendation counts as an intervention only if it changes the move. History receives raw-action metadata only after a real change; no-op enabled decisions preserve the unshielded model input contract.

The filter runs once per model decision, before the requested repeat batch begins. Existing per-step grading, terminal checks, and damage-triggered batch interruption remain in force. The firing decision is never altered by the shield.

## Trace and Aggregate Metrics

Each decision trace records:

- `raw_action`: validated LLM `move`, `shoot`, and `repeat`;
- `executed_action`: values actually sent to the environment;
- `shield_intervened`: boolean;
- `shield_reason`: `near_threat_moving_toward_enemy` when changed, otherwise a stable reason such as `disabled`, `no_active_enemy`, `threat_outside_radius`, `stationary_request`, `movement_not_toward_threat`, or `rule_policy_same_move`;
- `shield_threat_clearance_px`: computed surface clearance when an enemy is active;
- `shield_danger_radius_px`: configured threshold.

Per-episode and per-run output includes intervention count and intervention rate over LLM decisions. Run metadata identifies the policy as `llm` or `llm_safety_shield` and stores the threshold. Existing game outcomes, invalid episode counts, success rate, kills, damage, requests, tokens, and latency remain available for both runs. The paired comparison must show each run separately and must not present an invalid provider/budget episode as a game loss.

## Validation

The final-code fixed five-seed run on 2026-11-17 used Ollama `qwen3:4b`, task
`kill_target` v1, seeds 2000-2004, max repeat 30, eight requests and 30,000
tokens per episode, and history window 4. All ten raw/shielded episodes exhausted
the request budget; the raw run recorded 0/40 movement interventions, while the
hybrid recorded 1/40. There were no valid paired game outcomes, so this verifies
the intervention and trace path only, not task performance. Full metrics and
artifact paths are in `docs/evaluation-protocol.md`.

- Unit tests cover exact threshold boundary, active/inactive enemies, stationary requests, movement toward/away/tangential to a threat, and action preservation. They verify that only `move` can change and that shield-off behavior is byte-for-byte equivalent at the action level.
- Evaluator tests verify raw/executed action trace fields, intervention reasons/counts, unchanged `shoot`/`repeat` values, partial-error preservation, and identical model inputs when enabled but never intervening.
- Run all existing automated tests and `git diff --check`.
- Run raw LLM and shielded LLM with the same provider/model and seeds 2000-2004 using the existing conservative request/token caps. Preserve separate run directories and traces, then compare success, valid/invalid episodes, intervention count, tokens, and latency. If the configured model endpoint is unavailable, report the blocked live comparison and keep unit/integration evidence separate.

## Interpretation Limits

This filter is a hand-authored action shield backed by the existing rule policy, not a learned safety layer and not evidence of improved base-model capability. Five seeds provide diagnostic evidence only. Any reported change applies to the hybrid policy and the tested task, model, threshold, and seed set.
