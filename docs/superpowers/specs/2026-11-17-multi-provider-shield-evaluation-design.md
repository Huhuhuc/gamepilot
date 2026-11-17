# Multi-Provider Safety Shield Evaluation

Date: 2026-11-17
Status: Approved in conversation; written-spec review pending.

## Goal

Extend GamePilot's LLM evaluation from local Ollama-only runs to a reproducible provider matrix using local Ollama/Qwen and the DeepSeek API. For each configured provider/model, compare raw LLM control with the existing optional `llm_safety_shield` hybrid on identical frozen game seeds. Keep model identity and shield policy as separate experimental factors.

## Provider Configuration

- Support named `ollama`, `deepseek`, and `openai` presets plus `openai_compatible` custom endpoints.
- Ollama keeps its `/api/chat` JSON Schema request and local endpoint default.
- DeepSeek and OpenAI use the existing Chat Completions function-calling protocol and `step_game` schema, with their documented endpoints as defaults. A shared `GAMEPILOT_LLM_BASE_URL` explicitly overrides the selected provider endpoint.
- Keep `GAMEPILOT_LLM_MODEL` explicit; never silently substitute a model. Cloud presets require `GAMEPILOT_LLM_API_KEY`, and settings validation occurs before an output directory or Godot process is created.
- Never read Codex desktop/CLI subscription credentials, write secrets to files, include them in result metadata, or include them in errors. Continue sanitizing endpoint metadata.
- Do not add provider fallback, dotenv/key storage, Responses API, or provider-specific prompt/model behavior.

## Evaluation Matrix

Use the local Qwen model `qwen3:4b` and the model explicitly configured for the DeepSeek API. Run four independent experiments: Qwen raw, Qwen shielded, DeepSeek raw, and DeepSeek shielded. Each experiment uses `kill_target` v1 and seeds 2000-2004, `max_repeat=30`, a 30-request per-episode limit, a 30,000 provider-reported token budget per episode, and history window 4. Keep timeout and completion limit identical where the providers support the same settings. Use distinct output directories and preserve traces.

Only compare raw and shielded runs within the same provider/model pair. The existing comparator must continue requiring identical provider/model, code fingerprint, task hash, seeds, and request/token/context budgets. Cross-provider results are a side-by-side descriptive matrix; never pool their episodes or attribute model differences to the shield.

Cloud execution is conditional on a valid key already being available through the process environment. Do not request, print, or persist a key. If credentials are absent or the endpoint is unavailable, retain provider unit tests and the local Qwen result, and mark DeepSeek live evaluation as not run or invalid with its actual failure category.

## Metrics and Interpretation

For each provider and policy, report eligible game outcomes, successes and failures, invalid reasons, valid paired seeds, intervention count/rate, kills, damage, requests, provider-reported prompt/completion tokens, and model latency. Budget exhaustion remains invalid, never a game loss. Include exact provider/model identifiers, sanitized base URL, task/code hashes, run date, and experimental limits.

The previous 8-request diagnostic exhausted the request budget in every episode and yielded no valid pairs. The updated diagnostic raises the request cap to 30 while retaining the 30,000-token cap; it may still yield zero valid outcomes. Five seeds are diagnostic only, and an intervention count alone is not evidence of task improvement or base-model improvement.

## Validation

- Settings tests verify each named preset's endpoint, override handling, required cloud key, and secret-safe metadata.
- Fake HTTP tests verify exact request path, strict `step_game` tool schema, authorization header, response parsing, and usage accounting for DeepSeek/OpenAI presets, while retaining the Ollama suite.
- CLI tests verify missing cloud configuration fails before creating the output directory or launching Godot.
- Comparator tests verify same-provider raw/shield pairing, reject mismatched provider/model/configuration, and keep invalid outcomes outside success denominators.
- Run the full test suite. Then run the four five-seed experiments where credentials are available and preserve a provider matrix report; otherwise document the blocked provider without fabricating results.

## Out of Scope

No new model, vision agent, provider auto-detection, API key UI/storage, Codex login integration, cross-provider significance test, policy blending, or general game-capability claim.
