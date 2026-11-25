# Agent Context Compression Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Add an opt-in deterministic compressor for GamePilot's recent action history with an auditable approximate token budget, while preserving disabled-path behavior.

**Architecture:** A pure helper module projects older history into chronological summaries, preserves recent entries and individually searchable key events, and reports deterministic size estimates. `TaskAgent` invokes it only when a positive history budget is configured; per-decision metrics are returned through existing usage dictionaries and aggregate into episode rows through the evaluator's existing passthrough.

**Tech Stack:** Python 3.12, standard library, existing NumPy and pytest.

**Spec:** `docs/superpowers/specs/2026-11-25-agent-context-compression-design.md`

## Global Constraints

- Compression is disabled when `history_token_budget is None`; disabled prompt history remains identical.
- The compressor never mutates or deletes the Agent's local full history.
- Token estimates use deterministic serialized character count divided by four and are approximate only.
- Never remove the newest `keep_recent` records to satisfy budget; report unavoidable overflow.
- Keep positive-damage and non-running task-status events individually retrievable.
- Add no third-party dependencies and make tests fully offline.
- Do not update README, resume materials, benchmark conclusions, or live evaluation claims.
- Preserve the existing dirty worktree; only stage files created or intentionally edited for this task.

---

### Task 1: Implement and test deterministic history compression

**Files:**
- Create: `gamepilot/llm_agent/context_compression.py`
- Test: `tests/test_context_compression.py`

**Interfaces:**
- `approx_token_count(value: object) -> int` serializes JSON with `ensure_ascii=False` and `sort_keys=True`, then returns `ceil(character_count / 4)`.
- `compress_history(history: list[dict], *, token_budget: int, keep_recent: int = 2, counter=None) -> dict` returns `kept_recent`, `summaries`, `key_events`, `dropped_items`, `estimated_tokens_before`, `estimated_tokens_after`, `compression_ratio`, `token_estimation`, and `over_budget`.

- [x] **Step 1: Add tests for exact recent projection and empty/boundary inputs**

Assert that the final `keep_recent` entries retain their field values and order, absent optional keys remain absent, empty input produces stable empty collections, and `keep_recent=0` is supported.

- [x] **Step 2: Run focused tests and verify missing implementation failure**

Run: `..\.venv\Scripts\python.exe -m pytest tests\test_context_compression.py -q`

Expected: collection fails because `gamepilot.llm_agent.context_compression` does not exist yet.

- [x] **Step 3: Add tests for summaries, key events, budget pruning, determinism, and immutability**

Use synthetic history containing action ties, positive damage, a terminal task status, missing delta keys, and a nonnumeric delta. Assert sums ignore nonnumeric values; dominant-action ties choose the earliest action; key events remain individually retrievable; older summary windows are pruned first; recent entries are never pruned; overflow is flagged when recent entries alone exceed budget; repeated calls are equal; and input history is unchanged.

- [x] **Step 4: Implement the pure compression helper**

Validate `token_budget` as a positive integer and `keep_recent` as an integer from 0 through 16. Project the last `keep_recent` entries separately. Group earlier records into deterministic chronological summary chunks; each summary contains a `window` with 0-based positions in the supplied history (the runtime history has no stored decision IDs), episode count, numeric delta sums, dominant action, status changes, and a `dropped_items` count for records represented only by aggregate summary. Keep qualifying source records in `key_events`. If the complete representation exceeds budget, remove oldest non-key summary chunks until it fits or none remain. Keep key events and recent entries; report the count of non-key records omitted due to summary pruning as top-level `dropped_items` and set `over_budget` if the mandatory representation still exceeds budget. Do not mutate input records.

- [x] **Step 5: Run focused helper tests**

Run: `..\.venv\Scripts\python.exe -m pytest tests\test_context_compression.py -q`

Expected: all compressor behavior tests pass.

### Task 2: Add opt-in compression to TaskAgent

**Files:**
- Modify: `gamepilot/llm_agent/controller.py` (append-only change in this already modified file)
- Test: `tests/test_llm_agent.py`
- Test: `tests/test_context_compression.py`

**Interfaces:**
- `TaskAgent.__init__(..., history_token_budget: int | None = None, keep_recent: int = 2)` validates configuration.
- `_prompt_history()` returns the existing list projection when disabled and the structured compression payload when enabled.
- On enabled decisions, per-call usage includes `history_tokens_before`, `history_tokens_after`, and `history_tokens_saved`; cumulative `agent.usage` includes the same keys.

- [x] **Step 1: Add a regression test for disabled compatibility**

Record synthetic transitions into two equivalent agents, one using default settings. Assert the default `_prompt_history()` equals the literal current five-field projection and that default usage contains no history-compression keys.

- [x] **Step 2: Add failing tests for settings validation and enabled request payload**

Assert zero, negative, boolean, and noninteger budgets are rejected; invalid keep-recent values are rejected. With a positive budget, capture the provider's message payload and verify `recent_history` has the structured compression keys and the returned call usage contains the three estimates.

- [x] **Step 3: Run focused Agent tests and verify new keyword arguments fail**

Run: `..\.venv\Scripts\python.exe -m pytest tests\test_llm_agent.py -k 'history_compression or history_budget' -q`

Expected: newly added opt-in constructor cases fail before implementation.

- [x] **Step 4: Integrate the helper without altering record/reset semantics**

Append constructor keyword parameters and validation. Preserve the existing projection code for the disabled branch. For the enabled branch, pass only projected history to `compress_history`. Add compressed-size metrics to the returned usage and cumulative `self.usage` only when enabled. Leave `record_transition()`, `reset_episode()` history contents, task grading, and action execution unchanged.

- [x] **Step 5: Run focused Agent tests**

Run: `..\.venv\Scripts\python.exe -m pytest tests\test_llm_agent.py -k 'history_compression or history_budget' -q`

Expected: compatibility, validation, and opt-in payload tests pass.

### Task 3: Verify evaluator trace and episode metadata passthrough

**Files:**
- Test: `tests/test_llm_agent.py`
- Inspect only: `gamepilot/llm_agent/evaluator.py`

**Interfaces:**
- Existing evaluator behavior spreads per-call usage into decision records and cumulative `agent.usage` into the episode row and trace. No evaluator code change is expected unless tests identify a missing passthrough.

- [x] **Step 1: Add evaluator tests for enabled and disabled metadata**

Use the existing stub environment/provider fixtures. For enabled compression, assert each decision record contains before/after/saved estimates and the episode row/trace contain cumulative estimates. For disabled compression, assert these keys are absent.

- [x] **Step 2: Run evaluator-focused tests**

Run: `..\.venv\Scripts\python.exe -m pytest tests\test_llm_agent.py -k 'history_compression_trace or history_compression_disabled' -q`

Expected: tests pass using the current evaluator passthrough; if not, make the smallest append-only correction to evaluator metadata assembly and rerun.

### Task 4: Full verification and scoped review

**Files:**
- Verify: all changes from Tasks 1-3.

- [x] **Step 1: Run the focused context and Agent suites**

Run: `..\.venv\Scripts\python.exe -m pytest tests\test_context_compression.py tests\test_llm_agent.py -q`

- [x] **Step 2: Run the full GamePilot suite**

Run: `..\.venv\Scripts\python.exe -m pytest -q`

- [x] **Step 3: Review only task changes and check whitespace**

Run `git diff --check`, inspect diffs for `controller.py` and confirm its pre-existing edits remain present, and inspect status to ensure unrelated dirty files were not staged or changed by this task.

- [x] **Step 4: Commit only task files**

Stage `gamepilot/llm_agent/context_compression.py`, `tests/test_context_compression.py`, and the intentional controller/test additions; commit with `feat: add opt-in agent history compression`.
