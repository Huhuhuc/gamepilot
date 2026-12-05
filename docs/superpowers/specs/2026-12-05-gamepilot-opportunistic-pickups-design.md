# GamePilot Opportunistic Pickup Behavior

Date: 2026-12-05
Status: Approved by user; implemented and verified.

## Goal

Improve the LLM-controlled game agent so it notices visible dropped items, weighs their temporary buffs against travel and combat risk, and deliberately collects beneficial items when doing so is reasonable. After a pickup, the runner must expose evidence of the resulting state change and let the model replan from a fresh observation.

## Scope

- Apply opportunistic pickup behavior across all tasks, including tasks that do not require item collection.
- Use the existing pickup observation (type and relative direction), player buff timers, pickup counter, task constraints, and recent outcomes.
- Keep the model responsible for choosing whether and how to pursue a pickup; do not add a deterministic movement override that forces the player toward items.
- Stop the current repeated-action batch as soon as a pickup is confirmed, then make a new decision from the updated game state.
- Extend trace/history evidence to show pickup count changes and before/after buff state.
- Add focused offline tests and run the normal GamePilot verification.

## Design

### Model decision policy

Update the system prompt to treat a visible pickup as an optional tactical opportunity. The model should consider the pickup type, distance/direction, current matching buff timer, task objective and constraints, nearby threats, and recent damage. It should prefer an unexpired or inactive buff when the route is reasonably safe, and continue fighting or escaping when collecting would expose the player to immediate danger or conflict with the task. A pickup is not automatically mandatory outside a pickup objective. The model should use the existing `move_direction` field when it chooses to pursue an item and continue to select combat actions independently.

No new hard-coded pickup-chasing policy is introduced. Existing safety handling remains unchanged. This preserves the ability to evaluate the model's own pickup decisions rather than crediting a rule controller for them.

### Pickup confirmation and replanning

During each repeated-action batch, compare the current episode's `pickups_collected` counter with its value before the batch. When it increases, stop the batch with the reason `pickup_collected`, retain the actual number of executed steps, grade the current task state as usual, and return the fresh observation to the next model decision. Existing higher-priority terminal/task and damage stopping behavior remains intact for the event that occurs first.

Each decision trace will retain the before/after pickup count and the normalized speed, rapid-fire, and form buff timers from the observations. The transition history will include pickup-count and buff-state deltas so the next prompt can see whether the pickup was collected and which effect became active. The count is the authoritative collection event; buff timers provide effect evidence. Timer decreases caused by elapsed simulation time must be represented as state readings/deltas and not misreported as a newly gained buff.

### Data compatibility

Do not change the 76-value game observation, Godot pickup rules, task definitions, provider API, action schema, or benchmark task hashes. Existing traces remain readable; newly added pickup evidence is additive. No new task objective or reward is introduced.

## Failure handling

- Missing or non-numeric pickup counters do not trigger a pickup stop; the evaluator must continue using its existing task, terminal, damage, and time-limit checks.
- A collected pickup that does not produce an observable active timer is still recorded as a pickup event, with the buff readings preserved for diagnosis rather than assuming an effect.
- The agent may decline any pickup; safety and task constraints take precedence over optional benefits.
- No pickup is inferred solely from a disappearing item, because item expiry can also remove it.

## Validation

- Verify prompt instructions explicitly cover optional benefit, active buff state, threats, recent damage, and the existing movement direction.
- Verify the model can choose the observed pickup direction with a synthetic provider response and does not get a forced movement rewrite.
- Verify no pickup or a missing counter does not trigger the new stop condition.
- Verify a counter increase ends a repeated-action batch immediately, records the exact executed repeat and `pickup_collected` reason, and allows the next decision to receive current buff timers.
- Verify before/after trace and transition history contain pickup and buff evidence while existing task grading and damage-stop behavior remain correct.
- Run focused tests and the full `run.ps1 -Mode Verify` workflow where the configured Godot executable is available.

## Limitations

Prompt guidance alone does not guarantee an LLM will pursue an item. Synthetic tests validate wiring and trace integrity, not model competence. Any claim that pickup rate, survival, or task success improved requires a paired real-provider evaluation over fixed tasks and seeds, with provider, model, prompt revision, request/token cost, and failed or invalid episodes retained.
