# GamePilot Evaluation Benchmark and Failure Analysis

Date: 2026-11-26
Status: Implemented and verified 2026-11-26. Full suite: 137 passed; fixed Qwen diagnostic outputs are recorded in `docs/evaluation-protocol.md` and retained locally under `runs/`.

## Goal

Make GamePilot's LLM evaluation useful for model-data and game-agent work by
separating game behavior from provider, budget, and environment failures. The
benchmark should explain what happened in each episode and what resources it
used without presenting a small diagnostic run as a capability claim.

## Scope

- Freeze a benchmark manifest that references existing versioned tasks and
  explicit seeds. Do not silently change task definitions or select seeds from
  observed outcomes.
- Preserve the current raw LLM, safety-shield, and survival-guard policies and
  compare them only with compatible provider/model/configuration fingerprints.
- Add episode and aggregate reporting for task outcomes, invalid reasons,
  observable action behavior, model cost, and elapsed time.
- Keep all existing result files readable. New report fields are additive.
- Do not change prompts, model policy, guard rules, task grader, request budgets,
  or provider selection as part of the evaluation implementation.

## Benchmark Manifest

Add a versioned JSON manifest containing a benchmark ID, schema version, task
IDs and task hashes, fixed seed lists, and a short statement of the evaluation
purpose. Initially use the four existing tasks with seeds 2000-2004 per task.
The manifest is the source of truth for comparisons; each run records its
manifest hash alongside the existing code and task hashes.

Reject unknown task IDs, duplicate seeds, invalid seed values, and task-hash
mismatches before creating output directories or starting Godot. Model provider
settings and budgets remain explicit run inputs, not hidden manifest defaults.

## Outcome and Behavior Metrics

Keep the existing status categories (`success`, `failure`, `invalid`, and
`incomplete`) and reasons. Reports show both:

- budget-qualified completion: successes divided by all requested episodes;
- game success rate: successes divided by eligible game outcomes, with the
  eligible denominator shown explicitly.

Never count provider errors, budget exhaustion, missing evidence, or external
truncation as game losses. A zero eligible denominator produces `n/a`, not zero.

For each trace, compute transparent behavior markers from recorded states and
actions: stationary decision ratio (`move == 0`), consecutive 10-decision
windows without an increase in task-relevant kill/pickup counters, firing while
no active target is observable, movement on the first decision after new damage,
and objective-counter change per decision. For survival-only tasks the
counter-change metric uses elapsed game time and is labeled separately. Markers
are descriptive signals only; do not infer intent, cause, or policy quality from
a threshold alone. Record thresholds and source fields used by each marker in
report metadata.

Cost reporting includes provider requests, prompt and completion tokens when
reported, model latency, wall-clock episode duration, and observed game time.
Show cost per requested episode and per eligible outcome; show cost per success
only when at least one success exists. Unknown provider usage remains unknown,
not zero.

## Paired Comparisons

Compare raw and rule-assisted policies only when provider, model, code
fingerprint, manifest, task hash, seed set, and execution budgets match. Show
the count of common eligible seeds and paired outcomes. If there are no valid
pairs, report that no gameplay delta is estimable while retaining behavior and
cost summaries. Do not pool different providers or call descriptive differences
statistically significant.

## Output and Compatibility

Write the manifest, per-episode JSON/CSV, aggregate JSON/CSV, and a readable
HTML or Markdown report into a new run directory. Preserve raw traces for
replay. Keep credentials, full prompts, and hidden reasoning out of reports.
Legacy comparisons continue to work; manifest-backed reports add their fields
without changing old denominator semantics.

## Verification

- Validate manifest schema, task IDs/hashes, seed uniqueness, and deterministic
  manifest fingerprints.
- Test all outcome categories, zero eligible outcomes, and cost fields that are
  missing or unknown.
- Test each behavior marker at its boundary and verify it does not mutate traces.
- Test strict pair matching and ensure no-pair reports omit a success delta.
- Test old result fixtures and additive report compatibility.
- Run the complete GamePilot suite and existing real-Godot verification.
- Live model runs are separate diagnostics. Record the exact model, seeds,
  budgets, validity counts, costs, and limitations; do not increase budgets after
  inspecting outcomes or claim improvement from intervention counts alone.

## Non-Goals

This benchmark does not train or fine-tune a model, prove the best policy, add
visual perception, diagnose game bugs automatically, or make the optional guard
part of the base LLM policy. It does not convert behavior markers into ground
truth labels without independent review.
