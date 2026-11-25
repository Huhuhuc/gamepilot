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

## Damage-Triggered Replanning Diagnostic

Run date: 2026-11-16 (Asia/Hong_Kong)
Provider/model: Ollama `qwen3:4b`
Task/seeds: `kill_target` v1 / 2000–2004
Request budget: 60 per episode; `max_repeat=60`; history window 4

The evaluator now stops a requested action batch after the first new damage event and returns the updated observation to the model. Enemy observations include a deterministic `escape_direction`; the prompt tells the model to move away after losing health. The runner does not rewrite the model's action. This is an observation/replanning aid, not an action shield.

| Measure | Rule baseline | Qwen3 4B |
|---|---:|---:|
| Episodes | 5 | 5 |
| Valid game outcomes | 5 | 4 |
| Task successes | 5 | 0 |
| Invalid episodes | 0 | 1 |
| Success rate among valid outcomes | 100% | 0% |
| Mean kills | 20 | 4.8 |
| Total model requests | N/A | 230 |
| Prompt / completion tokens | N/A | 499,257 / 5,511 |
| Valid paired seeds | 4 | 4 |

The paired report is in `runs/paired-qwen3-damage-replan-5seed-20261116/`. All four valid pairs were rule-only successes; the fifth LLM episode exhausted its request budget. This does not support an LLM task-capability claim. The single-seed run before the change reached 4.48 seconds and 0 kills before death; after the change it reached 8.70 seconds and 3 kills, but this per-seed trace is diagnostic only. Across the fixed five seeds, the policy still failed to complete the objective, frequently remained stationary, and incurred high prompt-token cost. The next experiment should test an explicitly labeled optional safety shield against the raw LLM policy, with the same frozen seeds and intervention counts; it must remain distinguishable from pure LLM control.

The optional rule-assisted movement shield was then added and tested in `runs/paired-qwen3-safety-shield-5seed-20261117-v2/`. Its five-seed raw/shielded runs are documented in `docs/evaluation-protocol.md`. All ten episodes exhausted the eight-request cap, so there are zero valid paired outcomes; do not interpret its single movement intervention as evidence of a success-rate or base-model improvement. The shield is an opt-in hybrid policy and is described in the README and evaluation protocol.

## Named Cloud Provider Support and Multi-Provider Diagnostic

DeepSeek and OpenAI named presets now use their Chat Completions endpoints and
the existing forced `step_game` function schema. Their fake-HTTP tests validate
endpoint construction, bearer authorization, strict action schema, response
parsing, provider usage accounting, missing-key rejection, and secret-safe
metadata. The current live diagnostic used local Ollama `qwen3:4b`; DeepSeek was
not run because no API key was configured in the current process or Windows user
environment. API key values are never printed or copied into this report.

The latest Qwen raw/shielded five-seed outputs and paired report are preserved
in `runs/raw-qwen3-multi-provider-shield-5seed-20261117/`,
`runs/shielded-qwen3-multi-provider-shield-5seed-20261117/`, and
`runs/paired-qwen3-multi-provider-shield-5seed-20261117/`. All five episodes in
both runs exhausted the 30,000 provider-reported token budget. The raw run used
77 requests, 153,006 prompt tokens, and 1,842 completion tokens; the shielded
run used 76 requests, 150,459 prompt tokens, and 1,826 completion tokens. The
shield changed movement once across 71 decisions. There were zero valid paired
seeds, so the run verifies provider integration and trace/report generation,
not a game-performance improvement.

## Compact History Follow-up (2026-11-21)

Prompt construction now omits duplicated `before` and `after` memory snapshots;
the model receives action fields, numeric deltas, and task status/reason for
recent transitions. The full snapshots remain in the local trace. The focused
history test verifies both the reduced model payload and preserved audit state,
and the full suite passed (86 tests).

On a new Qwen `qwen3:4b` five-seed diagnostic with the same task, seed set, and
budgets, raw usage averaged approximately 1,485 prompt tokens per request, down
from approximately 1,987 in the earlier batch. Three raw episodes reached a
valid game result and all three failed by player death; two exhausted the token
budget. The shielded batch had zero valid outcomes and no movement interventions.
Because the two policies did not produce valid paired seeds and provider sampling
is not fixed, this run does not demonstrate shield or gameplay improvement.
Detailed metrics and output paths are in `docs/evaluation-protocol.md`.

## Survival Guard Follow-up (2026-11-21)

Added a separate `llm_survival_guard` policy: within 64 px, it changes a
stationary move; immediately after a damage event it also changes a stationary
or toward-threat move. The guard preserves `shoot` and `repeat`, records raw and
executed actions, and is mutually exclusive with the earlier
`llm_safety_shield`. All 98 automated tests passed after this implementation.

In its five-seed Qwen diagnostic, the guard intervened 14 times in 96 decisions,
reducing stationary executed actions from 66 requested to 52. All five episodes
still exhausted the token budget, leaving no valid paired outcomes. The raw
run had one player-death outcome and four token-budget invalid episodes. The
guard run therefore verifies its trigger and trace path; it does not yet show
better survival or task completion. See `docs/evaluation-protocol.md` and the
ignored run output directories for full reports and traces.
