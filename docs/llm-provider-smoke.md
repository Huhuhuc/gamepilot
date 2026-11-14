# Ollama JSON Schema Smoke

Run date: 2026-11-14 (Asia/Hong_Kong)  
Provider/model: Ollama `qwen3:4b`  
Task/seed: `kill_target` v1 / 2000  
Code fingerprint: `5982c791763b9750cce97401bdea6378d1a118f7d0fcb945dde41f9f263ca668`

## Result

The model returned four JSON actions that passed the runner's strict action validation. The runner executed all four actions in the real Godot game, advancing game time to 0.267 seconds. The fifth model response brought reported per-episode usage above the configured 6,000-token budget, so the runner stopped before executing that response and marked the episode `invalid` with `agent_token_budget_exhausted`.

| Metric | Value |
|---|---:|
| Valid executed actions | 4 |
| Model requests | 5 |
| Prompt tokens | 6,708 |
| Completion tokens | 111 |
| Model latency | 4.45 s total |
| Game time advanced | 0.267 s |
| Kills | 0 |
| Episode status | Invalid: token budget exhausted |

Raw outputs are in `runs/qwen3-4b-jsonschema-smoke-20261114-v2/`. The first response was slower while the local model loaded; subsequent responses were faster. Usage counters include the rejected fifth response, because the provider reports its token use only after generation.

## What This Verifies

- The Ollama `/api/chat` JSON Schema request is accepted by the installed model.
- Model JSON is parsed and checked by the runner before it becomes a game action.
- Valid actions reach the real Godot environment.
- A budget overrun stops the episode and is surfaced as an invalid reason in JSON and HTML reports.

This is a protocol and runner integration smoke only. The episode did not complete `kill_target`, is not an eligible game outcome, and provides no evidence that the model can complete the task or outperform a baseline. Do not quote it as a success rate or capability result.

## Tactical Direction Follow-up

After the first smoke, the structured observation was extended with an `aim_direction` for each enemy and `move_direction` for each pickup. The prompt now explains that `repeat` batches identical actions, recommends a safe batch to reduce model round trips, and states that the runner still checks the grader after every environment step.

On the same task and seed, `qwen3:4b` selected `shoot=2`, matching the visible enemy's derived aim direction. It executed four 10-step batches and 24 steps of a final 30-step batch before the game reported player death and the runner stopped the batch. The grader recorded one kill and `failure/player_death`; this is an eligible game outcome, unlike the budget-limited run above.

| Metric | Value |
|---|---:|
| Executed actions | 64 |
| Model requests | 5 |
| Prompt tokens | 8,048 |
| Completion tokens | 115 |
| Model latency | 4.53 s total |
| Game time | 4.217 s |
| Kills | 1 / 20 |
| Damage | 5 |
| Episode status | Failure: player death |

Trace: `runs/qwen3-4b-direction-hint-smoke-20261114/traces/kill_target-seed-2000.json`. The tactical cue changed the action from no firing to firing toward the target and produced a valid graded game result, but this single run does not establish a general improvement or task competence. The death also shows that the next policy work should address survival and repositioning while attacking; compare multiple frozen seeds before claiming an effect.

## Five-Seed Diagnostic Comparison

To check whether the single-seed behavior repeated, the same task hash and seeds 2000–2004 were run for the rule baseline and `qwen3:4b`. Each LLM episode had an 8-request cap, a 30,000-token cap, `max_repeat=30`, and history window 4. The rule baseline completed all five tasks. Four LLM episodes exhausted the request cap before a terminal game result; the remaining episode ended in player death. The paired comparator therefore had only one valid pair.

| Measure | Rule | Qwen3 4B |
|---|---:|---:|
| Episodes | 5 | 5 |
| Valid game outcomes | 5 | 1 |
| Task successes | 5 | 0 |
| Invalid episodes | 0 | 4 |
| Success rate among valid outcomes | 100% | 0% |
| Model requests | N/A | 39 |
| Prompt / completion tokens | N/A | 65,443 / 926 |
| Valid paired seeds | 1 | 1 |

The 100% and 0% rates each have very wide Wilson intervals at this sample size; the LLM rate excludes four invalid runs by definition. The result is a diagnostic comparison, not a stable estimate. It shows that action-direction cues made attacks legible to the model but did not address request-budget exhaustion or survival. Keep this report at `runs/paired-qwen3-direction-hint-5seed-20261114/`; do not quote it as a general model-versus-rule benchmark.
