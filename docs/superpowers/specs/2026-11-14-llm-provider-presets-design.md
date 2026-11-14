# LLM Provider Presets Design

Date: 2026-11-14
Status: Proposed

## Goal

Make GamePilot's task Agent usable with local Ollama, DeepSeek API, OpenAI API, or a custom OpenAI-compatible endpoint without editing source code. Preserve the current bounded `step_game` contract and make provider setup errors visible before an evaluation launches Godot.

## Provider Choices

- `ollama`: local `/api/chat` with JSON Schema constrained action output. No API key is required.
- `deepseek`: default endpoint `https://api.deepseek.com/chat/completions`, using native function calling and a required `GAMEPILOT_LLM_API_KEY`.
- `openai`: default endpoint `https://api.openai.com/v1/chat/completions`, using native function calling and a required `GAMEPILOT_LLM_API_KEY`. The selected model must be available to that API account and support Chat Completions tool calling.
- `openai_compatible`: custom OpenAI-compatible Chat Completions endpoint. Base URL is required; API key remains optional for local/self-hosted services.

Provider-specific default endpoints are used when no override is set. `GAMEPILOT_LLM_BASE_URL` remains an explicit override. For OpenAI-compatible endpoints, a base URL ending in `/chat/completions` is used as-is, a base ending in `/v1` gets `/chat/completions` appended, and other roots get `/v1/chat/completions` appended. Named provider defaults use their documented full endpoint paths. Model names are supplied by the user and are never silently substituted. The OpenAI API path is separate from Codex desktop/CLI subscription authentication; GamePilot will not read or reuse Codex login tokens.

## Request and Response Flow

1. Parse `GAMEPILOT_LLM_PROVIDER`, model, provider-specific base URL, key, timeout, and completion limit before creating the output directory or game process.
2. Build the provider endpoint using explicit per-provider path rules; avoid guessing whether a base URL already contains `/v1` or `/chat/completions`.
3. Keep the existing transport and strict `step_game` function schema for DeepSeek, OpenAI, and custom compatible endpoints. Keep Ollama's existing JSON Schema path.
4. Parse each protocol into the existing `ChatResult`; pass all arguments through `TaskAgent` validation before the runner can execute them.
5. Record provider name, model, sanitized endpoint, token usage, latency, and failure category. Never include API keys or response bodies in result files or error messages.

## Configuration Experience

README will provide copyable PowerShell examples for Ollama, DeepSeek, OpenAI API, and a custom endpoint. Examples use placeholders and environment variables; no secret is committed. Provider switching is explicit, and there is no automatic fallback to local or remote models after a request fails.

## Error Handling and Compatibility

- Reject unknown provider names, missing model IDs, missing base URLs for custom endpoints, and missing API keys for named cloud providers before the game starts.
- Preserve custom endpoint override behavior for gateways and compatible services.
- Keep HTTP, transport, malformed response, missing tool call, and invalid action errors distinct.
- Do not add a Codex CLI/subscription adapter or assume every OpenAI API model supports Chat Completions function calling. A future Responses API adapter would be a separate provider protocol after verifying the selected model requirements.

## Testing

- Fake HTTP tests assert each provider's exact endpoint, authorization header, function schema, request limits, response parsing, and token usage.
- Settings tests cover provider defaults, explicit URL overrides, required cloud keys, custom endpoint behavior, and secret-free sanitized metadata.
- Existing Ollama JSON Schema, timeout, malformed response, action validation, and runner budget tests remain passing.
- Run a real network smoke only when the user configures a valid key in the process environment. Do not store the key in repository files or claim model performance from a transport smoke.

## Out of Scope

No API key UI, dotenv dependency, provider auto-detection, key storage, Codex subscription-token reuse, OpenAI Responses protocol, streaming, retries, or model fallback. No changes to task grading, game environment, LLM prompt, or PPO evaluation.
