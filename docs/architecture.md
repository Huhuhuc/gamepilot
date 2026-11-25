# GamePilot Architecture

## Runtime Boundary

Godot owns the authoritative world state. Python owns policy selection, provider requests, task grading, experiment records, and process lifecycle. The LLM receives a summarized form of the same 76-value structured observation used by the baseline policies; it does not read rendered pixels.

```mermaid
flowchart LR
    T[Versioned task JSON] --> G[Task grader]
    G --> R[LLM episode runner]
    O[Godot observation] --> S[State summary]
    S --> P[Ollama / DeepSeek / OpenAI / compatible provider]
    P --> V[Strict step_game validation]
    V --> E[Godot PilotEnv]
    E --> O
    E --> G
    G --> R
    R --> D[JSON / CSV / HTML / traces]
```

## Module Responsibilities

| Module | Responsibility | Does not own |
|---|---|---|
| `gamepilot/tasks.py` | Task schema, canonical hash, deterministic success/failure grading | Model judgment or game simulation |
| `gamepilot/llm_agent/provider.py` | Ollama, DeepSeek, OpenAI, and custom-compatible HTTP transport, response parsing, timeout, token usage | Game actions or task outcome |
| `gamepilot/llm_agent/controller.py` | Task prompt, 76-value state summary, tool schema validation, repair and per-episode budgets | Reset, arbitrary code execution, credentials storage |
| `gamepilot/llm_agent/evaluator.py` | Seeded real-game episode, per-step stop checks, trace and metrics | Model self-reported success |
| `gamepilot/comparison.py` | Validate task hash and seed alignment across saved runs; report paired outcomes and Wilson intervals | Re-running policies or claiming statistical significance |
| `gamepilot/env.py` | Godot process, TCP protocol, Gymnasium `reset/step/close` | Provider/API concerns |

## Decision Cycle

1. A task file is loaded and hashed before the game starts.
2. The runner resets the real game with the requested seed and summarizes player state, nearby enemies/pickups, and wall distances. It includes discrete aim/move direction indices derived from relative coordinates to align entities with the 9-way action space.
3. The provider returns exactly one `step_game` call. Movement/shoot indices must be integers in 0–8, and `repeat` must be in the configured range.
4. The runner executes the bounded action batch one environment step at a time. After each step it runs the deterministic grader and stops immediately on task success/failure, natural termination, truncation, or execution error.
5. The next request receives fresh state and a configurable bounded window of recent action/outcome summaries, including measured health, damage, kills, pickups, and task status deltas. Memory resets for each episode; hidden reasoning is not retained or sent back.
6. Each episode writes an auditable trace and metrics. Provider, malformed-tool, budget and game failures remain distinct categories.

## Reliability and Cost Controls

- Provider timeout: `GAMEPILOT_LLM_TIMEOUT_SECONDS`, between 1 and 600 seconds.
- Completion length: 768 tokens per provider call by default; `GAMEPILOT_LLM_MAX_COMPLETION_TOKENS` can set 64–8192. Ollama uses `/api/chat` with a JSON Schema action format and `options.num_predict`; the runner parses and validates the action before execution. DeepSeek, OpenAI, and custom OpenAI-compatible providers use Chat Completions function calling and force the `step_game` tool choice. Named cloud presets use their official endpoint by default and require `GAMEPILOT_LLM_API_KEY`.
- Model calls: 60 per episode by default; configurable through `--max-requests-per-episode`.
- Token budget: optional `--max-tokens-per-episode`, based on provider-reported usage. If a provider omits usage, request limits still apply.
- Tool repair: one additional model request for malformed arguments, included in request/token accounting.
- Short-term memory: four action/outcome summaries per episode by default, configurable from 0 to 16; includes only measured state and task progress.
- API keys are read from `GAMEPILOT_LLM_API_KEY`; result files record a sanitized base URL without user info or query values.
- Failed requests remain counted and their raw response bodies are not written to traces.
- Aggregate reports separate game failure reasons from invalid-episode reasons (provider, budget, validation, or execution errors).

The first implementation is single process/single game. It uses structured state, not image input, does not train foundation models, and does not execute code proposed by the model.
