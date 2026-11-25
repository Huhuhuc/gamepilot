# Agent Context Compression and Budget Control

Date: 2026-11-25
Status: Approved in conversation; written-spec review pending.

## Goal

Add an opt-in, deterministic way to fit earlier GamePilot action history into a bounded LLM prompt while preserving recent interactions and important damage or task-state events. The feature must expose its estimated input size and compression result for audit. With the feature disabled, current prompt history and evaluator outputs remain unchanged.

## Scope

- Add `gamepilot/llm_agent/context_compression.py` with history compression and character-based token estimation.
- Add optional `history_token_budget` and `keep_recent` constructor settings to `TaskAgent`; compression is disabled when the budget is `None`.
- Preserve the agent's full local history. Compression affects only the `recent_history` value sent to the model.
- When enabled, make before/after estimated size and savings available in decision usage and evaluator trace/row metadata without adding fields to disabled-path outputs.
- Add offline unit tests using synthetic histories. Do not call Godot, a model provider, or the network.

## Data and Compression Behavior

The existing prompt history projection contains `action`, optional `raw_action`, `delta`, `task_status`, and `task_reason`. The compressor consumes this projected history and returns a structured result with:

- `kept_recent`: the newest `keep_recent` entries, preserving their projected fields and order;
- `summaries`: deterministic summaries of older entries, including their chronological window, episode count, summed damage/kills/pickups deltas, dominant action, task status changes, and retained key events;
- `estimated_tokens_before` and `estimated_tokens_after`;
- `compression_ratio`, `token_estimation="approx_char_div_4"`, and `over_budget`.

Key events are entries with positive damage delta or a task status other than `running`. They remain individually retrievable in summary content. If the output exceeds budget, remove the oldest summary material first. Never remove the recent entries to satisfy the budget. If recent entries alone exceed the budget, return them intact and set `over_budget=True`.

Estimation uses `ceil(serialized_character_count / 4)` over deterministic JSON (`ensure_ascii=False`, sorted keys). This is explicitly a character-based approximation, not tokenizer-reported usage. Equal dominant-action counts are resolved by the first action in chronological order. Identical input and configuration always produce identical output.

## Runtime Integration and Compatibility

`TaskAgent.__init__` gains keyword-only `history_token_budget: int | None = None` and `keep_recent: int = 2`. A configured budget must be a positive integer; `keep_recent` must be in `[0, 16]`.

When `history_token_budget is None`, `_prompt_history()` follows the current projection exactly and returns the same list structure and values. When a budget is configured, `_prompt_history()` returns the compressor's structured representation for `recent_history`. `record_transition()`, `reset_episode()`, the full local history, the tool schema, task grading, and action execution remain unchanged.

Compression usage metadata is emitted only when compression is enabled. Existing runs without compression must retain their current result and trace field sets so strict evaluation and pairing consumers remain compatible.

## Failure Handling

- Invalid budget or keep-recent configuration raises `ValueError` at agent construction.
- Malformed history values are handled deterministically: missing optional fields remain absent, and non-numeric deltas do not contribute to numeric totals or key-event detection.
- A recent-history payload larger than budget is returned without destructive truncation and is marked `over_budget`.
- No summary operation may mutate the input history.

## Validation

- Default-disabled compatibility: compare `_prompt_history()` output with the current projection for the same recorded history.
- Recent-entry retention: verify order and projected values are unchanged.
- Key-event retention: verify positive damage and non-running status entries remain individually searchable after compression.
- Budget behavior: verify smaller budgets do not increase estimated output size, recent entries remain, and unavoidable overflow is reported.
- Determinism and immutability: repeated calls return equal results and leave source histories unchanged.
- Boundary cases: empty history, a single entry, `keep_recent=0`, and history at the configured window boundary.
- Verify approximation metadata and ensure no output claims real tokenizer counts.
- Run the focused tests and the full GamePilot pytest suite.

## Limitations

This is a deterministic prompt-context management mechanism, not semantic memory, a learned summarizer, a real tokenizer, or evidence of improved game performance. Token estimates are approximate. The feature must remain opt-in until separate evaluation supports any claim about model behavior or task outcomes.

## Out of Scope

- Changing the system prompt, task grader, policy, provider retry logic, or model.
- Removing or rewriting locally retained interaction history.
- Adding third-party dependencies, external storage, persistent memory, or network services.
- Updating README, resume material, live evaluation conclusions, or existing benchmark claims as part of this change.
