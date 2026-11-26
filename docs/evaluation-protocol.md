# Evaluation Protocol

## Task Policy Comparison

Use the task JSON as the frozen objective source. A comparison must use identical task ID/version/hash and seed list for random, rule, PPO (when a trained model is available), and LLM policies. Do not choose seeds after looking at model results.

For non-LLM policies:

```powershell
.\.venv\Scripts\python.exe -m gamepilot.experiment evaluate-tasks --task-id kill_target --episodes 30 --start-seed 2000 --output runs/rule-random-kill-v1
```

For the LLM policy, configure a provider/model and repeat the same task/seed arguments:

```powershell
.\.venv\Scripts\python.exe -m gamepilot.experiment evaluate-llm --task-id kill_target --episodes 30 --start-seed 2000 --output runs/llm-kill-v1
```

Then validate and report the paired comparison:

```powershell
.\.venv\Scripts\python.exe -m gamepilot.experiment compare-task-runs --baseline runs/rule-random-kill-v1/results.json --llm runs/llm-kill-v1/results.json --task-id kill_target --baseline-policy rule --output runs/paired-kill-v1
```

The comparison command refuses different task hashes, missing/duplicate seeds, and unequal seed sets. It reports Wilson intervals for per-policy success rates, plus the paired success-rate difference among seeds where both episodes have a valid game outcome. Invalid and incomplete episodes do not become losses; their counts remain visible. Paired wins/losses and the rate delta are descriptive only, with no p-value or claim of statistical significance.

Each command refuses to overwrite an existing output directory. Keep each policy's output with the task hash, code hash, model identity, and run date. Do not combine data across code or task hashes without an explicit migration.

For LLM runs, also keep `history_window`, `max_repeat`, per-call completion limit, request/token budgets, and provider timeout from `results.json` with the benchmark. These settings change the agent's context and interaction budget, so comparisons must hold them fixed when measuring model or prompt changes.

## Metrics

- Task success rate is `success / (success + failure)`. Invalid provider/engine runs and externally truncated episodes are excluded and reported separately.
- Include failure reasons, completion time, damage, kills, pickups, request count, latency, and provider-reported token counts.
- Report invalid-episode rate beside task success rate. A model that frequently times out must not look artificially strong because failed requests disappeared from the denominator.
- Preserve invalid reasons separately from game failure reasons; budget exhaustion, provider errors, and execution faults are not game losses.
- Model requests are counted before transport, so failed HTTP calls and repair attempts are included.
- Token budgets use provider-reported usage. Providers that omit token usage are still bounded by request and timeout limits; do not infer unreported tokens.
- A one-seed run is an integration smoke only. Use the task's default 30 episodes as a first comparison set, then add seeds for uncertainty analysis before making broad capability claims.

## Optional Movement Shield Diagnostic

`evaluate-llm --safety-shield` enables the explicitly labeled `llm_safety_shield`
hybrid policy. The default is off (`llm`). At the beginning of each model decision,
the filter checks the nearest observed enemy's surface clearance (64 px or less)
and whether the requested nonzero movement points toward it. Only then may it use
the rule policy's movement direction. Firing and requested repeat are preserved.
Stationary requests, perpendicular/away movement, and farther threats are not
overridden. This is a heuristic, not a collision-safety guarantee; it does not
recheck threat proximity within the batch. Existing damage and terminal stops remain.

Each trace records `raw_action`, `executed_action`, `shield_reason`, clearance,
threshold, and actual executed repeats. Intervention count means **move changed**,
not merely that the filter was evaluated. Its denominator is validated model
decisions, including a decision interrupted by an engine error; zero decisions
give a zero rate. A rule recommendation equal to the model move is not an intervention.
After an intervention, history reports the executed action alongside the original request. When no action changes, model inputs remain identical to the unshielded path for the same game state and prior history.
Disabled mode retains the original prompt/history contract.

Use the same installed model and settings in the same shell for both runs:

```powershell
$env:GAMEPILOT_LLM_PROVIDER = 'ollama'
$env:GAMEPILOT_LLM_MODEL = 'qwen3:4b'
$env:GAMEPILOT_LLM_BASE_URL = 'http://127.0.0.1:11434'
$env:GAMEPILOT_LLM_TIMEOUT_SECONDS = '90'
$env:GAMEPILOT_LLM_MAX_COMPLETION_TOKENS = '768'
.\.venv\Scripts\python.exe -m gamepilot.experiment evaluate-llm --task-id kill_target --episodes 5 --start-seed 2000 --max-repeat 30 --max-requests-per-episode 8 --max-tokens-per-episode 30000 --history-window 4 --output runs/raw-qwen3-safety-shield-5seed-20261117-v2
.\.venv\Scripts\python.exe -m gamepilot.experiment evaluate-llm --safety-shield --task-id kill_target --episodes 5 --start-seed 2000 --max-repeat 30 --max-requests-per-episode 8 --max-tokens-per-episode 30000 --history-window 4 --output runs/shielded-qwen3-safety-shield-5seed-20261117-v2
.\.venv\Scripts\python.exe -m gamepilot.experiment compare-task-runs --baseline runs/raw-qwen3-safety-shield-5seed-20261117-v2/results.json --llm runs/shielded-qwen3-safety-shield-5seed-20261117-v2/results.json --task-id kill_target --baseline-policy llm --llm-policy llm_safety_shield --output runs/paired-qwen3-safety-shield-5seed-20261117-v2
```

The LLM-to-LLM comparator requires equal model/provider, code fingerprint, task
hash and seed sets, request/token budgets, repeat/history limits, timeout, and
completion limit. Both sides' requests, tokens, latency and interventions include
invalid episodes. Missing historical metrics stay unknown rather than becoming 0.
Eight requests is a bounded diagnostic budget, not a full capability benchmark;
budget exhaustion may leave too few valid pairs to estimate a success-rate change.
Do not compare these numbers directly to the earlier 60-request diagnostic.

### Bounded Live Run (2026-11-17)

The final-code run used Ollama `qwen3:4b` (`359d7dd4...`), the same frozen task
hash and seeds 2000-2004, max repeat 30, request cap 8, token cap 30,000 per
episode, and history window 4. The game environment seeds were matched; model
sampling is not explicitly seeded by the provider, so trajectories may still
vary across reruns. The model was warmed before timing. Raw and
shielded outputs, traces, and the paired report are preserved under the `-v2`
directories above.

| Measure | Raw LLM | Shielded hybrid |
|---|---:|---:|
| Episodes / valid game outcomes | 5 / 0 | 5 / 0 |
| Eligible successes | 0 | 0 |
| Invalid: request budget exhausted | 5 | 5 |
| LLM decisions / model requests | 40 / 40 | 40 / 40 |
| Movement interventions / decisions | 0 / 40 (0%) | 1 / 40 (2.5%) |
| Prompt / completion tokens | 71,406 / 954 | 71,488 / 965 |
| Aggregate model latency | 39.24 s | 46.78 s |
| Valid paired seeds | - | 0 |

No task success-rate comparison is available: every episode was invalid at the
request cap, and the single intervention is too sparse to assess behavior. This
run verifies that the opt-in path can alter movement once and preserve the audit
trace; it does not show an improvement. The next useful experiment needs a larger
predeclared request budget and enough valid paired game outcomes. The first,
pre-fix run without the `-v2` suffix is retained only as debugging output and is
not part of these results.

## Existing Baseline Evidence

`docs/task-suite-smoke.md` records one real-Godot seed for each task and random/rule policy. A separate adapter smoke used rule logic behind the LLM tool interface. Those runs validate environment integration and grader behavior only; they do not measure an LLM model and do not establish general policy performance.

## Multi-Provider Shield Diagnostic

Run raw and shielded policies separately for each provider. Keep provider, model,
task hash, seeds, code fingerprint, repeat/history settings, timeout, completion
limit, and request/token budgets identical within each pair. Never compare a
DeepSeek run directly against Qwen using the paired comparator. The matrix is a
descriptive cross-provider view, not a pooled score or causal shield estimate.

For local Qwen, start Ollama and select the installed `qwen3:4b` model:

```powershell
$env:GAMEPILOT_LLM_PROVIDER = 'ollama'
$env:GAMEPILOT_LLM_MODEL = 'qwen3:4b'
$env:GAMEPILOT_LLM_BASE_URL = 'http://127.0.0.1:11434'
.\.venv\Scripts\python.exe -m gamepilot.experiment evaluate-llm --task-id kill_target --episodes 5 --start-seed 2000 --max-repeat 30 --max-requests-per-episode 30 --max-tokens-per-episode 30000 --history-window 4 --output runs/raw-qwen3-multi-provider-shield-5seed-20261117
.\.venv\Scripts\python.exe -m gamepilot.experiment evaluate-llm --safety-shield --task-id kill_target --episodes 5 --start-seed 2000 --max-repeat 30 --max-requests-per-episode 30 --max-tokens-per-episode 30000 --history-window 4 --output runs/shielded-qwen3-multi-provider-shield-5seed-20261117
.\.venv\Scripts\python.exe -m gamepilot.experiment compare-task-runs --baseline runs/raw-qwen3-multi-provider-shield-5seed-20261117/results.json --llm runs/shielded-qwen3-multi-provider-shield-5seed-20261117/results.json --task-id kill_target --baseline-policy llm --llm-policy llm_safety_shield --output runs/paired-qwen3-multi-provider-shield-5seed-20261117
```

For DeepSeek, configure the exact model available to the API account and make
the key available to this PowerShell process through a secret manager or the
Windows user environment. Do not paste the value into this document, a command
history, or a report. A non-printing check is
`[bool]$env:GAMEPILOT_LLM_API_KEY`; it reveals only whether a value is present.

```powershell
$env:GAMEPILOT_LLM_PROVIDER = 'deepseek'
$env:GAMEPILOT_LLM_MODEL = 'deepseek-chat' # use the exact model configured for the account
# Set GAMEPILOT_LLM_API_KEY in the current process through your approved local secret source.
.\.venv\Scripts\python.exe -m gamepilot.experiment evaluate-llm --task-id kill_target --episodes 5 --start-seed 2000 --max-repeat 30 --max-requests-per-episode 30 --max-tokens-per-episode 30000 --history-window 4 --output runs/raw-deepseek-multi-provider-shield-5seed-20261117
.\.venv\Scripts\python.exe -m gamepilot.experiment evaluate-llm --safety-shield --task-id kill_target --episodes 5 --start-seed 2000 --max-repeat 30 --max-requests-per-episode 30 --max-tokens-per-episode 30000 --history-window 4 --output runs/shielded-deepseek-multi-provider-shield-5seed-20261117
.\.venv\Scripts\python.exe -m gamepilot.experiment compare-task-runs --baseline runs/raw-deepseek-multi-provider-shield-5seed-20261117/results.json --llm runs/shielded-deepseek-multi-provider-shield-5seed-20261117/results.json --task-id kill_target --baseline-policy llm --llm-policy llm_safety_shield --output runs/paired-deepseek-multi-provider-shield-5seed-20261117
```

For each provider/policy report eligible successes and failures, invalid reasons,
valid paired seeds, interventions, kills, damage, requests, provider-reported
prompt/completion tokens, and model latency. Budget exhaustion remains invalid.
Five seeds are diagnostic only. If Ollama is unavailable or cloud configuration
is missing, record that provider as not run and retain its test evidence; do not
substitute a different model or fabricate a result. An intervention count alone
does not show that the game outcome improved.

### Observed Multi-Provider Diagnostic (2026-11-17)

The local Qwen pair used `qwen3:4b`, the same `kill_target` v1 hash and seeds
2000–2004, max repeat 30, 30 requests and 30,000 reported tokens per episode,
history window 4, 90-second timeout, and 768 completion tokens per request.
The exact raw, shielded, and paired outputs are preserved under
`runs/*-qwen3-multi-provider-shield-5seed-20261117/`.

| Provider/model | Raw | Shielded | Valid pairs | Live status |
|---|---:|---:|---:|---|
| Ollama / `qwen3:4b` | 5/5 invalid | 5/5 invalid | 0/5 | Completed; all episodes hit token cap |
| DeepSeek / not configured | Not run | Not run | - | Skipped; API key absent at preflight |

| Measure | Raw Qwen | Shielded Qwen |
|---|---:|---:|
| Episodes / eligible outcomes | 5 / 0 | 5 / 0 |
| Successes | 0 | 0 |
| Invalid: token budget exhausted | 5 | 5 |
| Decisions / requests | 72 / 77 | 71 / 76 |
| Movement interventions / decisions | 0 / 72 (0%) | 1 / 71 (1.41%) |
| Prompt / completion tokens | 153,006 / 1,842 | 150,459 / 1,826 |
| Model latency | 81.45 s | 79.55 s |
| Valid paired seeds | - | 0 |

No game success-rate delta is available because all ten episodes were invalid
at the provider-reported token cap. The single shield intervention verifies the
auditable hybrid path only; it is not evidence of improved play. DeepSeek live
evaluation was not run because `GAMEPILOT_LLM_API_KEY` was absent from both the
evaluation process and the Windows user environment at preflight. Its fake-HTTP,
settings, schema, response, and usage tests passed. No key value was read or
recorded.

### Compact History Follow-up (2026-11-21)

To reduce repeated context, model requests now receive each recent transition's
action, raw action when applicable, numeric delta, and task result. The local
trace still stores full before/after state snapshots. The same Qwen model, task
hash, seeds, and request/token limits were used for a new raw/shielded batch;
model sampling is not seeded, so this is a diagnostic follow-up rather than a
deterministic replay of the previous batch.

| Measure | Raw Qwen | Shielded hybrid |
|---|---:|---:|
| Episodes / eligible outcomes | 5 / 3 | 5 / 0 |
| Successes / failures | 0 / 3 | 0 / 0 |
| Invalid: token budget exhausted | 2 | 5 |
| Decisions / requests | 76 / 78 | 96 / 101 |
| Movement interventions / decisions | 0 / 76 (0%) | 0 / 96 (0%) |
| Prompt / completion tokens | 115,837 / 1,883 | 153,013 / 2,434 |
| Mean model latency per episode | 13.95 s | 16.98 s |
| Valid paired seeds | - | 0 |

Raw prompt usage averaged about 1,485 tokens per request, versus about 1,987
in the previous raw batch (153,006 tokens over 77 requests), a descriptive
reduction of roughly 25%. The shielded run averaged about 1,515 prompt tokens
per request. Raw had three valid game failures, while the shielded batch remained
budget-invalid for every seed; there are no valid paired outcomes, and model
sampling varied between runs. This supports lower repeated-history input cost
per request, but does not establish a gameplay improvement or a reliable change
in episode completion rate. Outputs are preserved under
`runs/raw-qwen3-compact-history-5seed-20261117-v1/`,
`runs/shielded-qwen3-compact-history-5seed-20261117-v1/`, and
`runs/paired-qwen3-compact-history-5seed-20261117-v1/`.

## Survival Guard Diagnostic

`--survival-guard` selects the separate `llm_survival_guard` hybrid. It uses the
same 64 px surface-clearance boundary. It intervenes when the model requests no
movement near an active threat, or when the immediately preceding action batch
increased damage and the new requested movement is stationary or points toward
the nearest active threat. It leaves away/tangential actions, shooting, and
repeat unchanged. `--survival-guard` and `--safety-shield` are mutually exclusive.
Decision traces record guard trigger, clearance, raw action, and executed action;
run and paired reports separate guard interventions from legacy shield
interventions.

Use a fresh raw run and survival-guard run with the same configuration and
seeds, then compare them using the named policy:

```powershell
$env:GAMEPILOT_LLM_PROVIDER = 'ollama'
$env:GAMEPILOT_LLM_MODEL = 'qwen3:4b'
$env:GAMEPILOT_LLM_BASE_URL = 'http://127.0.0.1:11434'
.\.venv\Scripts\python.exe -m gamepilot.experiment evaluate-llm --task-id kill_target --episodes 5 --start-seed 2000 --max-repeat 30 --max-requests-per-episode 30 --max-tokens-per-episode 30000 --history-window 4 --output runs/raw-qwen3-survival-guard-5seed
.\.venv\Scripts\python.exe -m gamepilot.experiment evaluate-llm --survival-guard --task-id kill_target --episodes 5 --start-seed 2000 --max-repeat 30 --max-requests-per-episode 30 --max-tokens-per-episode 30000 --history-window 4 --output runs/guarded-qwen3-survival-guard-5seed
.\.venv\Scripts\python.exe -m gamepilot.experiment compare-task-runs --baseline runs/raw-qwen3-survival-guard-5seed/results.json --llm runs/guarded-qwen3-survival-guard-5seed/results.json --task-id kill_target --baseline-policy llm --llm-policy llm_survival_guard --output runs/paired-qwen3-survival-guard-5seed
```

The comparison still requires identical provider/model, code fingerprint, task
hash, seeds, and request/token/context budgets. Invalid budget-limited episodes
remain outside the task success denominator. Five seeds are diagnostic only;
report survival time, valid outcomes, death/success, damage, kills, requests,
tokens, latency, and guard interventions together. The result measures a
rule-assisted policy, not an improvement to the base model.

### Observed Survival Guard Run (2026-11-21)

The first attempted raw baseline occurred while Ollama was starting and all five
episodes ended with `provider_transport_error` before a model decision. That
directory is retained for troubleshooting and excluded. After the local endpoint
reported healthy, raw and guard runs were repeated with the same current code
fingerprint, task hash, seeds 2000–2004, Qwen model, request/token budgets, repeat
limit, and history window. Results and traces are under
`runs/raw-qwen3-survival-guard-5seed-20261121-v2/`,
`runs/guarded-qwen3-survival-guard-5seed-20261121-v1/`, and
`runs/paired-qwen3-survival-guard-5seed-20261121-v2/`.

| Measure | Raw Qwen | Survival guard |
|---|---:|---:|
| Episodes / eligible outcomes | 5 / 1 | 5 / 0 |
| Valid outcomes | 1 player-death failure | 0 |
| Invalid: token budget exhausted | 4 | 5 |
| Decisions / requests | 97 / 101 | 96 / 101 |
| Guard interventions | 0 | 14 (14.58% of decisions) |
| Prompt / completion tokens | 151,108 / 2,416 | 151,963 / 2,431 |
| Mean damage / kills | 1.6 / 1.4 | 1.0 / 3.0 |
| Valid paired seeds | - | 0 |

Within the guard traces, 66 raw stationary requests became 52 executed stationary
actions after 14 movement changes. All 14 interventions were caused by the
near-threat stationary rule; no decision met the recent-damage/toward-threat
condition. Because the guard run had no eligible outcomes, there is no paired
survival or success comparison. The different damage/kill averages are
descriptive values from this five-seed run and do not establish improvement.

## Frozen Benchmark and Failure Analysis

`benchmarks/gamepilot-eval-v1.json` freezes the four versioned task hashes and
seeds 2000-2004 for each task. The manifest is validated before provider setup,
output creation, or Godot launch. A manifest-backed run records the manifest
ID/hash and copies the canonical manifest to its output directory. Explicit
task, episode-count, or start-seed overrides are rejected when a manifest is
selected.

Each report distinguishes budget-qualified completion (successes divided by
requested episodes) from game success rate (successes divided by eligible game
outcomes). Invalid and incomplete episodes retain their reason and remain
outside the eligible denominator. With zero eligible outcomes the game success
rate is `n/a`; it is never reported as zero.

Decision traces include active-enemy count and objective counters observed
before and after the action batch, plus whether the preceding batch incurred
damage. Derived behavior markers include requested/executed stationary ratios,
firing while no enemy is observable, movement after damage, objective progress
per decision, and non-overlapping 10-decision windows without objective-counter
progress. These are descriptive signals; they do not infer model intent or
cause. Reports include total prompt/completion tokens when supplied, model
latency, wall-clock and game time, plus usage per requested episode, eligible
outcome, and success where denominators exist. Missing usage remains unknown.
When a hard token budget is configured and the provider omits usage, the runner
stops before executing that response and marks the episode
`agent_token_usage_unavailable`.

### Fixed Qwen Diagnostic (2026-11-26)

The frozen manifest was run with Ollama `qwen3:4b` for raw LLM and
`llm_survival_guard`, each with max repeat 30, 30 requests, 30,000 reported
tokens per episode, and history window 4. Both used the same 20 task/seed cases
and code/manifest fingerprints. Full outputs and traces are retained locally at
`runs/qwen-raw-eval-v1-20261126/`,
`runs/qwen-guard-eval-v1-20261126/`, and per-task comparisons at
`runs/qwen-paired-eval-v1-20261126/`.

| Task | Raw valid / success | Guard valid / success | Raw invalid | Guard invalid | Guard interventions |
|---|---:|---:|---:|---:|---:|
| `survive_60` | 1 / 0 | 1 / 0 | 4 | 4 | 28 |
| `kill_target` | 0 / 0 | 0 / 0 | 5 | 5 | 41 |
| `survive_damage_limit` | 2 / 0 | 0 / 0 | 3 | 5 | 14 |
| `collect_and_survive` | 0 / 0 | 0 / 0 | 5 | 5 | 31 |
| **Total** | **3 / 0** | **1 / 0** | **17** | **19** | **114** |

All 40 requested episodes had zero task successes. The raw group had three
eligible game outcomes, all failures (two `damage_limit`, one `player_death`);
the guard group had one eligible game outcome, also `player_death`. There were
zero eligible seed pairs across all four tasks, so no paired gameplay effect is
estimable. The guard changed 114 of 355 decisions (32.1%); in `survive_60`, the
mean executed stationary ratio was 47.4% versus 82.2% raw requested stationary
actions, and in `kill_target` it was 44.4% versus 92.5%. These are observed
action changes, not evidence of improved survival or task success.

The raw group reported 582,609 total tokens and the guard group 611,868. Some
per-episode totals exceed the configured 30,000 cap because providers report
usage only after generating a response; the runner stops before executing an
over-budget response but cannot prevent that final generation cost. This
diagnostic therefore exposes a provider-side hard-budget limitation. It is a
five-seed-per-task diagnostic, not a general capability estimate or a
statistically powered comparison.

Raw and rule-assisted runs must match provider, model, code fingerprint,
manifest, task hash, seed set, and budgets. If no seeds are eligible on both
sides, the report retains per-run behavior and cost summaries but does not
produce a gameplay success delta. The manifest run command is:

```powershell
.\.venv\Scripts\python.exe -m gamepilot.experiment evaluate-llm --benchmark-manifest benchmarks/gamepilot-eval-v1.json --max-repeat 30 --max-requests-per-episode 30 --max-tokens-per-episode 30000 --history-window 4 --output runs/qwen-raw-v1
```
