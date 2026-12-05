import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
import time

import numpy as np
import pytest

from gamepilot.llm_agent.controller import AgentDecisionError, GameAction, TaskAgent, observation_summary
from gamepilot.llm_agent.evaluator import evaluate_episode, evaluate_task_agent
from gamepilot.llm_agent.provider import ChatProvider, ChatResult, ProviderError, ProviderSettings
from gamepilot.tasks import TASK_DIR, load_task


class ResponseHandler(BaseHTTPRequestHandler):
    envelope = {}
    seen = None
    status = 200
    delay_seconds = 0.0

    def do_POST(self):
        time.sleep(type(self).delay_seconds)
        type(self).seen = {"path": self.path,
            "headers": dict(self.headers),
            "body": json.loads(self.rfile.read(int(self.headers["Content-Length"])))}
        encoded = json.dumps(type(self).envelope).encode()
        self.send_response(type(self).status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        try:
            self.wfile.write(encoded)
        except BrokenPipeError:
            pass

    def log_message(self, *_args):
        pass


@pytest.fixture
def fake_http():
    server = ThreadingHTTPServer(("127.0.0.1", 0), ResponseHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    thread.join()
    server.server_close()


def test_ollama_provider_uses_json_schema_and_parses_action_and_usage(fake_http):
    ResponseHandler.envelope = {"message": {"role": "assistant",
        "content": '{"move":1,"shoot":8,"repeat":5}'}, "prompt_eval_count": 12,
        "eval_count": 4}
    provider = ChatProvider(ProviderSettings("ollama", "test-model", fake_http))
    result = provider.call_tool([{"role": "user", "content": "test"}], max_repeat=20)
    assert result.tool_name == "step_game"
    assert result.arguments == {"move": 1, "shoot": 8, "repeat": 5}
    assert result.usage == {"prompt_tokens": 12, "completion_tokens": 4}
    assert ResponseHandler.seen["path"] == "/api/chat"
    assert ResponseHandler.seen["body"]["options"]["num_predict"] == 768
    assert ResponseHandler.seen["body"]["think"] is False
    assert ResponseHandler.seen["body"]["stream"] is False
    assert ResponseHandler.seen["body"]["format"]["additionalProperties"] is False
    assert ResponseHandler.seen["body"]["format"]["properties"]["repeat"]["maximum"] == 20


def test_ollama_provider_supports_api_base_url(fake_http):
    ResponseHandler.envelope = {"message": {"role": "assistant", "content":
        '{"move":0,"shoot":0,"repeat":1}'}}
    provider = ChatProvider(ProviderSettings("ollama", "model", fake_http + "/api"))
    provider.call_tool([], max_repeat=5)
    assert ResponseHandler.seen["path"] == "/api/chat"


def test_ollama_provider_returns_invalid_json_for_bounded_repair():
    provider = ChatProvider(ProviderSettings("ollama", "model", "http://127.0.0.1"))
    result = provider._parse({"message": {"role": "assistant", "content": "not json"},
                              "prompt_eval_count": 4, "eval_count": 2})
    assert result.tool_name == "step_game"
    assert result.arguments == "not json"
    assert result.assistant_message == {"role": "assistant", "content": "not json"}
    assert result.usage == {"prompt_tokens": 4, "completion_tokens": 2}


def test_openai_compatible_provider_sends_auth_and_parses_response(fake_http):
    ResponseHandler.envelope = {"choices": [{"message": {"role": "assistant", "tool_calls": [{
        "id": "call_1", "type": "function", "function": {"name": "step_game",
        "arguments": '{"move":0,"shoot":2,"repeat":3}'}}]}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 2}}
    provider = ChatProvider(ProviderSettings("openai_compatible", "model", fake_http,
                                              "secret-value"))
    result = provider.call_tool([], max_repeat=5)
    assert result.arguments == {"move": 0, "shoot": 2, "repeat": 3}
    assert result.usage["prompt_tokens"] == 10
    assert ResponseHandler.seen["path"] == "/v1/chat/completions"
    assert ResponseHandler.seen["headers"]["Authorization"] == "Bearer secret-value"


def test_openai_compatible_base_url_with_v1_is_not_duplicated(fake_http):
    ResponseHandler.envelope = {"choices": [{"message": {"role": "assistant", "tool_calls": [{
        "id": "call_1", "type": "function", "function": {"name": "step_game",
        "arguments": '{"move":0,"shoot":2,"repeat":3}'}}]}}]}
    settings = ProviderSettings("openai_compatible", "model", fake_http + "/v1")
    ChatProvider(settings).call_tool([], max_repeat=5)
    assert ResponseHandler.seen["path"] == "/v1/chat/completions"


def test_provider_http_failure_does_not_leak_response_body(fake_http):
    ResponseHandler.status = 429
    ResponseHandler.envelope = {"error": "secret response body"}
    provider = ChatProvider(ProviderSettings("ollama", "model", fake_http))
    try:
        with pytest.raises(ProviderError) as raised:
            provider.call_tool([], max_repeat=4)
        assert raised.value.category == "http_error"
        assert "secret" not in str(raised.value)
    finally:
        ResponseHandler.status = 200


def test_provider_timeout_is_classified(fake_http):
    ResponseHandler.delay_seconds = 0.2
    provider = ChatProvider(ProviderSettings("ollama", "model", fake_http,
                                              timeout_seconds=0.05))
    try:
        with pytest.raises(ProviderError) as raised:
            provider.call_tool([], max_repeat=4)
        assert raised.value.category == "transport_error"
    finally:
        ResponseHandler.delay_seconds = 0.0


def test_ollama_provider_rejects_non_string_action_content():
    provider = ChatProvider(ProviderSettings("ollama", "model", "http://127.0.0.1"))
    with pytest.raises(ProviderError, match="invalid_message_content"):
        provider._parse({"message": {"content": {"move": 0}}})


def test_task_agent_repairs_invalid_arguments_once():
    class SequenceProvider:
        def __init__(self):
            self.responses = [
                ChatResult("step_game", {"move": 9, "shoot": 0, "repeat": 2},
                           {"role": "assistant", "content": ""}, {"prompt_tokens": 2, "completion_tokens": 1}),
                ChatResult("step_game", {"move": 2, "shoot": 5, "repeat": 1},
                           {"role": "assistant", "content": ""}, {"prompt_tokens": 3, "completion_tokens": 1}),
            ]
            self.messages = []

        def call_tool(self, messages, *, max_repeat):
            self.messages.append(messages)
            return self.responses.pop(0)

    provider = SequenceProvider()
    task = load_task(TASK_DIR / "kill_target.json")
    action, usage = TaskAgent(provider, max_repeat=10).decide(
        task, np.zeros(76, dtype=np.float32), {"seconds": 0}, decision_index=0)
    assert action == GameAction(2, 5, 1)
    assert usage["repair_attempts"] == 1
    assert usage["prompt_tokens"] == 5 and usage["completion_tokens"] == 2
    assert "rejected" in provider.messages[1][-1]["content"]


@pytest.mark.parametrize("arguments, category", [
    ({"move": True, "shoot": 0, "repeat": 1}, "tool_arguments_must_be_integers"),
    ({"move": 0, "shoot": 0, "repeat": 11}, "tool_argument_out_of_range"),
    ({"move": 0, "shoot": 0}, "invalid_tool_arguments"),
])
def test_task_agent_rejects_invalid_arguments(arguments, category):
    class InvalidProvider:
        def call_tool(self, *_args, **_kwargs):
            return ChatResult("step_game", arguments, {"role": "assistant", "content": ""},
                              {"prompt_tokens": 0, "completion_tokens": 0})

    task = load_task(TASK_DIR / "kill_target.json")
    with pytest.raises(AgentDecisionError) as raised:
        TaskAgent(InvalidProvider(), max_repeat=10, repair_attempts=0).decide(
            task, np.zeros(76, dtype=np.float32), {}, decision_index=0)
    assert raised.value.category == category


def test_provider_settings_require_model_and_never_default_api_key(monkeypatch):
    monkeypatch.setenv("GAMEPILOT_LLM_PROVIDER", "ollama")
    monkeypatch.delenv("GAMEPILOT_LLM_MODEL", raising=False)
    monkeypatch.delenv("GAMEPILOT_LLM_API_KEY", raising=False)
    with pytest.raises(ValueError, match="MODEL"):
        ProviderSettings.from_env()
    monkeypatch.setenv("GAMEPILOT_LLM_MODEL", "qwen3:4b")
    settings = ProviderSettings.from_env()
    assert settings.base_url == "http://127.0.0.1:11434"
    assert settings.api_key is None
    monkeypatch.setenv("GAMEPILOT_LLM_TIMEOUT_SECONDS", "not-a-number")
    with pytest.raises(ValueError, match="must be a number"):
        ProviderSettings.from_env()
    monkeypatch.setenv("GAMEPILOT_LLM_TIMEOUT_SECONDS", "5")
    assert ProviderSettings.from_env().timeout_seconds == 5
    monkeypatch.setenv("GAMEPILOT_LLM_MAX_COMPLETION_TOKENS", "1024")
    assert ProviderSettings.from_env().max_completion_tokens == 1024
    monkeypatch.setenv("GAMEPILOT_LLM_MAX_COMPLETION_TOKENS", "12")
    with pytest.raises(ValueError, match="between 64 and 8192"):
        ProviderSettings.from_env()


@pytest.mark.parametrize("provider,default_url", [
    ("ollama", "http://127.0.0.1:11434"),
    ("deepseek", "https://api.deepseek.com/chat/completions"),
    ("openai", "https://api.openai.com/v1/chat/completions"),
])
def test_named_provider_settings_defaults_and_override(monkeypatch, provider, default_url):
    monkeypatch.setenv("GAMEPILOT_LLM_PROVIDER", provider)
    monkeypatch.setenv("GAMEPILOT_LLM_MODEL", "explicit-model")
    monkeypatch.delenv("GAMEPILOT_LLM_BASE_URL", raising=False)
    monkeypatch.setenv("GAMEPILOT_LLM_API_KEY", "test-secret")
    settings = ProviderSettings.from_env()
    assert settings.provider == provider
    assert settings.model == "explicit-model"
    assert settings.base_url == default_url

    monkeypatch.setenv("GAMEPILOT_LLM_BASE_URL", "https://gateway.example/v1/")
    assert ProviderSettings.from_env().base_url == "https://gateway.example/v1"


def test_openai_compatible_requires_explicit_base_url(monkeypatch):
    monkeypatch.setenv("GAMEPILOT_LLM_PROVIDER", "openai_compatible")
    monkeypatch.setenv("GAMEPILOT_LLM_MODEL", "explicit-model")
    monkeypatch.delenv("GAMEPILOT_LLM_BASE_URL", raising=False)
    with pytest.raises(ValueError, match="BASE_URL"):
        ProviderSettings.from_env()


@pytest.mark.parametrize("provider", ["deepseek", "openai"])
def test_named_cloud_providers_require_nonempty_key(monkeypatch, provider):
    monkeypatch.setenv("GAMEPILOT_LLM_PROVIDER", provider)
    monkeypatch.setenv("GAMEPILOT_LLM_MODEL", "explicit-model")
    monkeypatch.delenv("GAMEPILOT_LLM_API_KEY", raising=False)
    with pytest.raises(ValueError, match="API_KEY") as raised:
        ProviderSettings.from_env()
    assert "test-secret" not in str(raised.value)
    monkeypatch.setenv("GAMEPILOT_LLM_API_KEY", "   ")
    with pytest.raises(ValueError, match="API_KEY"):
        ProviderSettings.from_env()


def test_unknown_provider_error_does_not_echo_value(monkeypatch):
    monkeypatch.setenv("GAMEPILOT_LLM_PROVIDER", "private-provider-value")
    with pytest.raises(ValueError) as raised:
        ProviderSettings.from_env()
    assert "private-provider-value" not in str(raised.value)


@pytest.mark.parametrize("provider,endpoint", [
    ("deepseek", "https://api.deepseek.com/chat/completions"),
    ("openai", "https://api.openai.com/v1/chat/completions"),
])
def test_named_cloud_provider_uses_function_calling_and_usage(monkeypatch, provider, endpoint):
    from io import BytesIO

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return BytesIO(json.dumps({"choices": [{"message": {"role": "assistant",
                "tool_calls": [{"id": "call_1", "type": "function", "function": {
                    "name": "step_game", "arguments": '{"move":2,"shoot":8,"repeat":3}'}}]}}],
                "usage": {"prompt_tokens": 17, "completion_tokens": 5}}).encode()).getvalue()

    seen = {}

    def fake_urlopen(request, timeout):
        seen["url"] = request.full_url
        seen["headers"] = dict(request.header_items())
        seen["body"] = json.loads(request.data)
        seen["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setenv("GAMEPILOT_LLM_PROVIDER", provider)
    monkeypatch.setenv("GAMEPILOT_LLM_MODEL", "cloud-model")
    monkeypatch.setenv("GAMEPILOT_LLM_API_KEY", "unit-test-secret")
    monkeypatch.delenv("GAMEPILOT_LLM_BASE_URL", raising=False)
    monkeypatch.setattr("gamepilot.llm_agent.provider.urllib.request.urlopen", fake_urlopen)

    settings = ProviderSettings.from_env()
    result = ChatProvider(settings).call_tool([{"role": "user", "content": "test"}], max_repeat=7)

    assert seen["url"] == endpoint
    assert seen["headers"]["Authorization"] == "Bearer unit-test-secret"
    assert seen["body"]["model"] == "cloud-model"
    assert seen["body"]["tool_choice"] == {"type": "function", "function": {"name": "step_game"}}
    schema = seen["body"]["tools"][0]["function"]["parameters"]
    assert schema["additionalProperties"] is False
    assert schema["properties"]["move"] == {"type": "integer", "minimum": 0, "maximum": 8}
    assert schema["properties"]["shoot"] == {"type": "integer", "minimum": 0, "maximum": 8}
    assert schema["properties"]["repeat"]["maximum"] == 7
    assert seen["body"]["max_tokens"] == 768
    assert seen["body"]["stream"] is False
    assert result.arguments == {"move": 2, "shoot": 8, "repeat": 3}
    assert result.usage == {"prompt_tokens": 17, "completion_tokens": 5}


def test_named_cloud_preset_override_path_rules(fake_http, monkeypatch):
    ResponseHandler.envelope = {"choices": [{"message": {"role": "assistant", "tool_calls": [{
        "id": "call_1", "type": "function", "function": {"name": "step_game",
        "arguments": '{"move":0,"shoot":0,"repeat":1}'}}]}}]}
    monkeypatch.setenv("GAMEPILOT_LLM_PROVIDER", "deepseek")
    monkeypatch.setenv("GAMEPILOT_LLM_MODEL", "model")
    monkeypatch.setenv("GAMEPILOT_LLM_API_KEY", "test-key")
    monkeypatch.setenv("GAMEPILOT_LLM_BASE_URL", fake_http + "/v1")
    ChatProvider(ProviderSettings.from_env()).call_tool([], max_repeat=5)
    assert ResponseHandler.seen["path"] == "/v1/chat/completions"


@pytest.mark.parametrize("provider,expected_path", [
    ("deepseek", "/chat/completions"),
    ("openai", "/v1/chat/completions"),
])
def test_named_cloud_root_override_uses_provider_path(fake_http, monkeypatch, provider, expected_path):
    ResponseHandler.envelope = {"choices": [{"message": {"role": "assistant", "tool_calls": [{
        "id": "call_1", "type": "function", "function": {"name": "step_game",
        "arguments": '{"move":0,"shoot":0,"repeat":1}'}}]}}]}
    monkeypatch.setenv("GAMEPILOT_LLM_PROVIDER", provider)
    monkeypatch.setenv("GAMEPILOT_LLM_MODEL", "model")
    monkeypatch.setenv("GAMEPILOT_LLM_API_KEY", "test-key")
    monkeypatch.setenv("GAMEPILOT_LLM_BASE_URL", fake_http)
    ChatProvider(ProviderSettings.from_env()).call_tool([], max_repeat=5)
    assert ResponseHandler.seen["path"] == expected_path


def test_provider_safe_url_drops_userinfo_and_query_secrets():
    settings = ProviderSettings("openai_compatible", "model",
        "https://user:password@example.test:9443/v1?token=private#fragment")
    assert settings.safe_base_url == "https://example.test:9443/v1"
    assert "password" not in settings.safe_base_url
    assert "private" not in settings.safe_base_url


def test_provider_usage_keeps_unreported_token_counts_unknown():
    assert ChatProvider._usage(None, None) == {
        "prompt_tokens": None, "completion_tokens": None}
    assert ChatProvider._usage(12, None) == {
        "prompt_tokens": 12, "completion_tokens": None}


def test_token_budget_fails_closed_when_provider_does_not_report_usage():
    class MissingUsageProvider:
        calls = 0

        def call_tool(self, *_args, **_kwargs):
            self.calls += 1
            return ChatResult("step_game", {"move": 1, "shoot": 2, "repeat": 1},
                {"role": "assistant", "content": ""},
                {"prompt_tokens": 4, "completion_tokens": None})

    task = load_task(TASK_DIR / "kill_target.json")
    provider = MissingUsageProvider()
    agent = TaskAgent(provider, max_tokens_per_episode=100)
    with pytest.raises(AgentDecisionError, match="token_usage_unavailable"):
        agent.decide(task, np.zeros(76, dtype=np.float32), {}, decision_index=0)
    assert provider.calls == 1
    assert agent.usage["prompt_tokens"] == 4
    assert agent.usage["completion_tokens"] is None


def test_agent_without_token_budget_preserves_unknown_usage():
    class MissingUsageProvider:
        def call_tool(self, *_args, **_kwargs):
            return ChatResult("step_game", {"move": 1, "shoot": 2, "repeat": 1},
                {"role": "assistant", "content": ""},
                {"prompt_tokens": None, "completion_tokens": None})

    task = load_task(TASK_DIR / "kill_target.json")
    agent = TaskAgent(MissingUsageProvider())
    action, usage = agent.decide(task, np.zeros(76, dtype=np.float32), {}, decision_index=0)
    assert action.move == 1
    assert usage["prompt_tokens"] is None
    assert usage["completion_tokens"] is None
    assert agent.usage["prompt_tokens"] is None


def test_observation_summary_decodes_game_enemy_and_pickup_types():
    obs = np.zeros(76, dtype=np.float32)
    obs[12], obs[13] = 0.5, -0.5
    obs[12 + 5] = 1 / 3
    obs[12 + 6] = 1
    obs[60], obs[61] = -0.5, 0.5
    obs[60 + 2] = 0.5
    obs[60 + 3] = 1
    summary = observation_summary(obs, {})
    assert summary["nearest_enemies"][0]["type"] == "shelled"
    assert summary["nearest_enemies"][0]["aim_direction"] == 8
    assert summary["nearest_enemies"][0]["escape_direction"] == 4
    assert summary["nearest_pickups"][0]["type"] == "rapid_fire"
    assert summary["nearest_pickups"][0]["move_direction"] == 4


def test_environment_start_failure_is_recorded_as_invalid_episode(tmp_path, monkeypatch):
    class BrokenEnv:
        def __init__(self, **_kwargs):
            raise ConnectionError("Godot is unavailable")

    class UnusedProvider:
        def call_tool(self, *_args, **_kwargs):
            raise AssertionError("provider must not be called")

    monkeypatch.setattr("gamepilot.llm_agent.evaluator.PilotEnv", BrokenEnv)
    task = load_task(TASK_DIR / "kill_target.json")
    row = evaluate_episode(TaskAgent(UnusedProvider()), task, seed=2000,
                           trace_path=tmp_path / "startup-error.json")
    assert row["task_status"] == "invalid"
    assert row["task_reason"] == "execution_ConnectionError"
    trace = json.loads((tmp_path / "startup-error.json").read_text(encoding="utf-8"))
    assert trace["execution_error"] == "execution_ConnectionError"
    summary = evaluate_task_agent(TaskAgent(UnusedProvider()), task, seeds=[2000])
    assert summary["invalid_reasons"] == {"execution_ConnectionError": 1}


def test_agent_enforces_per_episode_request_and_token_budgets():
    class CountingProvider:
        def __init__(self):
            self.calls = 0

        def call_tool(self, *_args, **_kwargs):
            self.calls += 1
            return ChatResult("step_game", {"move": 0, "shoot": 0, "repeat": 1},
                {"role": "assistant", "content": ""},
                {"prompt_tokens": 3, "completion_tokens": 2})

    task = load_task(TASK_DIR / "kill_target.json")
    provider = CountingProvider()
    agent = TaskAgent(provider, max_requests_per_episode=2, max_tokens_per_episode=10)
    for index in range(2):
        agent.decide(task, np.zeros(76), {}, decision_index=index)
    with pytest.raises(AgentDecisionError, match="request_budget_exhausted"):
        agent.decide(task, np.zeros(76), {}, decision_index=2)
    assert provider.calls == 2
    assert agent.usage["model_requests"] == 2
    assert agent.usage["prompt_tokens"] == 6

    agent.reset_episode()
    agent = TaskAgent(provider, max_requests_per_episode=5, max_tokens_per_episode=4)
    with pytest.raises(AgentDecisionError, match="token_budget_exhausted"):
        agent.decide(task, np.zeros(76), {}, decision_index=0)
    assert provider.calls == 3
    assert agent.usage["model_requests"] == 1


def test_recent_action_memory_is_bounded_structured_and_cleared_between_episodes():
    class MemoryProvider:
        def __init__(self):
            self.payloads = []

        def call_tool(self, messages, *, max_repeat):
            self.payloads.append(json.loads(messages[-1]["content"]))
            return ChatResult("step_game", {"move": 1, "shoot": 3, "repeat": 1},
                {"role": "assistant", "content": ""},
                {"prompt_tokens": 2, "completion_tokens": 1})

    provider = MemoryProvider()
    task = load_task(TASK_DIR / "kill_target.json")
    agent = TaskAgent(provider, history_window=2)
    obs_before = np.zeros(76, dtype=np.float32)
    action = None
    before_info = {"seconds": 0.0, "health": 5, "damage": 0, "kills": 0,
                   "pickups_collected": 0}
    for index in range(3):
        action, _ = agent.decide(task, obs_before, before_info, decision_index=index)
        after_info = {"seconds": index + 1.0, "health": 5, "damage": 0,
                      "kills": index + 1, "pickups_collected": 0}
        agent.record_transition(before_obs=obs_before, before_info=before_info,
            action=action, after_obs=obs_before, after_info=after_info,
            grade={"status": "running", "reason": None}, executed_repeat=1)
        before_info = after_info

    history = provider.payloads[-1]["recent_history"]
    assert len(history) == 2
    assert history[-1]["delta"]["kills"] == 1
    assert history[-1]["action"] == {"move": 1, "shoot": 3,
                                      "requested_repeat": 1, "executed_repeat": 1}
    assert "before" not in history[-1] and "after" not in history[-1]
    assert "before" in agent.history[-1] and "after" in agent.history[-1]
    assert len(json.dumps(history)) < len(json.dumps(agent.history))
    assert "reasoning" not in json.dumps(history).lower()
    agent.reset_episode()
    assert agent.history == []
    agent.history_window = 0
    agent.record_transition(before_obs=obs_before, before_info=before_info,
        action=action, after_obs=obs_before, after_info=before_info,
        grade={"status": "running", "reason": None}, executed_repeat=1)
    assert agent.history == []


def test_agent_prompt_explains_action_batch_and_firing_semantics():
    class PromptProvider:
        messages = None

        def call_tool(self, messages, *, max_repeat):
            self.messages = messages
            return ChatResult("step_game", {"move": 0, "shoot": 2, "repeat": 3},
                {"role": "assistant", "content": ""},
                {"prompt_tokens": 1, "completion_tokens": 1})

    provider = PromptProvider()
    task = load_task(TASK_DIR / "kill_target.json")
    TaskAgent(provider, max_repeat=30).decide(
        task, np.zeros(76), {}, decision_index=0)
    prompt = provider.messages[0]["content"]
    assert "largest safe repeat" in prompt
    assert "checks the task and terminal state after every individual game action" in prompt
    assert "shoot using its aim_direction" in prompt
    assert "new damage event or confirmed pickup also ends the current batch" in prompt
    assert "tactical opportunities on every task" in prompt
    assert "spiral_shot to form_buff_fraction" in prompt
    assert "pursue enough pickups to satisfy it" in prompt
    assert "inactive or nearly expired buff" in prompt
    assert "confirmed pickup also ends the current batch" in prompt


def test_pickup_ends_batch_records_buff_and_replans_from_fresh_state(tmp_path, monkeypatch):
    executed_actions = []

    class PickupEnv:
        def __init__(self, **_kwargs):
            self.steps = 0

        def reset(self, *, seed):
            obs = np.zeros(76, dtype=np.float32)
            obs[60] = 0.25  # pickup is 64 px to the right
            obs[62] = 0.0    # speed buff
            obs[63] = 1.0
            return obs, {"seed": seed, "seconds": 0.0, "health": 5,
                         "damage": 0, "kills": 0, "pickups_collected": 0,
                         "outcome": "running"}

        def step(self, action):
            self.steps += 1
            executed_actions.append(list(action))
            obs = np.zeros(76, dtype=np.float32)
            if self.steps == 1:
                obs[8] = 0.9  # normalized remaining speed-buff time
                info = {"seconds": 0.1, "health": 5, "damage": 0, "kills": 0,
                        "pickups_collected": 1, "outcome": "running"}
                return obs, 0.0, False, False, info
            info = {"seconds": 0.2, "health": 5, "damage": 0, "kills": 20,
                    "pickups_collected": 1, "outcome": "success", "is_success": True}
            return obs, 0.0, True, False, info

        def close(self):
            pass

    class PickupProvider:
        def __init__(self):
            self.payloads = []

        def call_tool(self, messages, *, max_repeat):
            payload = json.loads(messages[-1]["content"])
            self.payloads.append(payload)
            if len(self.payloads) == 1:
                assert payload["state"]["nearest_pickups"][0]["move_direction"] == 1
                action = {"move": 1, "shoot": 0, "repeat": 5}
            else:
                action = {"move": 0, "shoot": 2, "repeat": 1}
            return ChatResult("step_game", action, {"role": "assistant", "content": ""},
                              {"prompt_tokens": 1, "completion_tokens": 1})

    monkeypatch.setattr("gamepilot.llm_agent.evaluator.PilotEnv", PickupEnv)
    provider = PickupProvider()
    trace_path = tmp_path / "pickup-replan.json"
    row = evaluate_episode(TaskAgent(provider, max_repeat=5),
        load_task(TASK_DIR / "kill_target.json"), seed=2000, trace_path=trace_path)

    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    first = trace["decisions"][0]
    assert row["task_status"] == "success"
    assert executed_actions == [[1, 0], [0, 2]]
    assert first["raw_action"] == {"move": 1, "shoot": 0, "repeat": 5}
    assert first["executed_action"] == first["raw_action"]
    assert first["executed_repeat"] == 1
    assert first["batch_stop_reason"] == "pickup_collected"
    assert first["pickups_collected_before"] == 0
    assert first["pickups_collected_after"] == 1
    assert first["pickup_count_delta"] == 1
    assert first["buff_timers_before"]["speed"] == 0.0
    assert first["buff_timers_after"]["speed"] == pytest.approx(0.9)
    assert provider.payloads[1]["state"]["player"]["speed_buff_fraction"] == pytest.approx(0.9)
    history = provider.payloads[1]["recent_history"][-1]
    assert history["delta"]["pickups_collected"] == 1
    assert history["delta"]["buff_timer_changes"]["speed"] == pytest.approx(0.9)


@pytest.mark.parametrize("include_counter, counter_value", [(True, 0), (False, None)])
def test_no_pickup_evidence_does_not_interrupt_action_batch(tmp_path, monkeypatch,
                                                            include_counter, counter_value):
    class NoPickupEnv:
        def __init__(self, **_kwargs):
            self.steps = 0

        def reset(self, *, seed):
            return np.zeros(76, dtype=np.float32), {
                "seed": seed, "seconds": 0.0, "health": 5, "damage": 0,
                "kills": 0, "pickups_collected": 0, "outcome": "running"}

        def step(self, _action):
            self.steps += 1
            info = {"seconds": self.steps * 0.1, "health": 5, "damage": 0,
                    "kills": 20 if self.steps == 3 else 0, "outcome": "running"}
            if include_counter:
                info["pickups_collected"] = counter_value
            if self.steps == 3:
                info.update(outcome="success", is_success=True)
            return np.zeros(76, dtype=np.float32), 0.0, self.steps == 3, False, info

        def close(self):
            pass

    class RepeatingProvider:
        def call_tool(self, *_args, **_kwargs):
            return ChatResult("step_game", {"move": 0, "shoot": 2, "repeat": 3}, {}, {})

    monkeypatch.setattr("gamepilot.llm_agent.evaluator.PilotEnv", NoPickupEnv)
    trace_path = tmp_path / "no-pickup.json"
    row = evaluate_episode(TaskAgent(RepeatingProvider(), max_repeat=3),
        load_task(TASK_DIR / "kill_target.json"), seed=2000, trace_path=trace_path)

    decision = json.loads(trace_path.read_text(encoding="utf-8"))["decisions"][0]
    assert row["task_status"] == ("success" if include_counter else "invalid")
    assert decision["executed_repeat"] == (3 if include_counter else 1)
    assert decision["batch_stop_reason"] == ("objectives_met" if include_counter
                                               else "missing_episode_evidence")
    assert decision["pickup_count_delta"] == (0 if include_counter else None)


def test_damage_interrupts_batch_and_agent_replans_from_updated_state(tmp_path, monkeypatch):
    class FakeEnv:
        def __init__(self, **_kwargs):
            self.steps = 0

        def reset(self, *, seed):
            obs = np.zeros(76, dtype=np.float32)
            obs[12] = 0.5
            obs[12 + 6] = 1
            return obs, {"seed": seed, "seconds": 0.0, "health": 5,
                         "damage": 0, "kills": 0, "pickups_collected": 0,
                         "outcome": "running"}

        def step(self, _action):
            self.steps += 1
            obs = np.zeros(76, dtype=np.float32)
            obs[12] = 0.5
            obs[12 + 6] = 1
            if self.steps == 1:
                info = {"seconds": 1.0, "health": 5, "damage": 0,
                        "kills": 0, "pickups_collected": 0, "outcome": "running"}
                return obs, 0.0, False, False, info
            if self.steps == 2:
                info = {"seconds": 2.0, "health": 4, "damage": 1,
                        "kills": 0, "pickups_collected": 0, "outcome": "running"}
                return obs, 0.0, False, False, info
            info = {"seconds": 3.0, "health": 4, "damage": 1,
                    "kills": 20, "pickups_collected": 0, "outcome": "success",
                    "is_success": True}
            return obs, 0.0, True, False, info

        def close(self):
            pass

    class ReplanningProvider:
        def __init__(self):
            self.payloads = []

        def call_tool(self, messages, *, max_repeat):
            self.payloads.append(json.loads(messages[-1]["content"]))
            action = {"move": 0, "shoot": 2, "repeat": max_repeat} if len(self.payloads) == 1 else {
                "move": 5, "shoot": 2, "repeat": max_repeat}
            return ChatResult("step_game", action, {"role": "assistant", "content": ""},
                              {"prompt_tokens": 1, "completion_tokens": 1})

    monkeypatch.setattr("gamepilot.llm_agent.evaluator.PilotEnv", FakeEnv)
    provider = ReplanningProvider()
    task = load_task(TASK_DIR / "kill_target.json")
    trace_path = tmp_path / "damage-interrupt.json"
    row = evaluate_episode(TaskAgent(provider, max_repeat=60), task, seed=2000,
                           trace_path=trace_path)

    assert row["task_status"] == "success"
    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    assert trace["decisions"][0]["executed_repeat"] == 2
    assert trace["decisions"][0]["batch_stop_reason"] == "damage_taken"
    assert trace["decisions"][1]["batch_stop_reason"] == "objectives_met"
    assert trace["decisions"][0]["observed_objectives"] == {"kills": 0}
    assert trace["decisions"][0]["result_objectives"] == {"kills": 0}
    assert trace["decisions"][0]["damage_delta"] == 1
    assert trace["decisions"][1]["damage_since_previous_decision"] is True
    assert provider.payloads[1]["recent_history"][-1]["delta"]["damage"] == 1
    assert provider.payloads[1]["state"]["nearest_enemies"][0]["escape_direction"] == 5


def _install_shield_test_env(monkeypatch):
    executed_actions = []

    class FakeEnv:
        def __init__(self, **_kwargs):
            pass

        def reset(self, *, seed):
            obs = np.zeros(76, dtype=np.float32)
            obs[12] = 78.0 / 256.0
            obs[18] = 1.0
            obs[19] = 8.0 / 64.0
            obs[68:76] = 1.0
            return obs, {"seed": seed, "seconds": 0.0, "health": 5,
                         "damage": 0, "kills": 0, "pickups_collected": 0,
                         "outcome": "running"}

        def step(self, action):
            executed_actions.append(list(action))
            info = {"seconds": 1.0, "health": 5, "damage": 0,
                    "kills": 20, "pickups_collected": 0, "outcome": "success",
                    "is_success": True}
            return np.zeros(76, dtype=np.float32), 0.0, True, False, info

        def close(self):
            pass

    monkeypatch.setattr("gamepilot.llm_agent.evaluator.PilotEnv", FakeEnv)
    return executed_actions


def test_evaluate_episode_records_raw_and_shielded_actions(tmp_path, monkeypatch):
    class TowardThreatProvider:
        def call_tool(self, *_args, **_kwargs):
            return ChatResult("step_game", {"move": 1, "shoot": 8, "repeat": 3},
                {"role": "assistant", "content": ""},
                {"prompt_tokens": 2, "completion_tokens": 1})

    executed_actions = _install_shield_test_env(monkeypatch)
    task = load_task(TASK_DIR / "kill_target.json")
    trace_path = tmp_path / "shielded.json"

    row = evaluate_episode(TaskAgent(TowardThreatProvider(), max_repeat=3), task,
        seed=2000, trace_path=trace_path, safety_shield=True)

    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    decision = trace["decisions"][0]
    assert row["task_status"] == "success"
    assert row["policy"] == "llm_safety_shield"
    assert executed_actions == [[5, 8]]
    assert decision["raw_action"] == {"move": 1, "shoot": 8, "repeat": 3}
    assert decision["executed_action"] == {"move": 5, "shoot": 8, "repeat": 3}
    assert decision["shield_intervened"] is True
    assert decision["shield_reason"] == "near_threat_moving_toward_enemy"
    assert trace["recent_action_outcomes"][-1]["action"]["move"] == 5
    assert trace["recent_action_outcomes"][-1]["raw_action"]["move"] == 1


def test_evaluate_episode_records_survival_guard_override(tmp_path, monkeypatch):
    class StationaryProvider:
        def call_tool(self, *_args, **_kwargs):
            return ChatResult("step_game", {"move": 0, "shoot": 8, "repeat": 3}, {}, {})

    executed_actions = _install_shield_test_env(monkeypatch)
    monkeypatch.setattr("gamepilot.llm_agent.safety.rule_action", lambda _obs: np.array([5, 8]))
    trace_path = tmp_path / "survival-guard.json"
    row = evaluate_episode(TaskAgent(StationaryProvider()),
        load_task(TASK_DIR / "kill_target.json"), seed=2000,
        trace_path=trace_path, survival_guard=True)

    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    decision = trace["decisions"][0]
    assert row["policy"] == "llm_survival_guard"
    assert executed_actions == [[5, 8]]
    assert decision["raw_action"] == {"move": 0, "shoot": 8, "repeat": 3}
    assert decision["executed_action"] == {"move": 5, "shoot": 8, "repeat": 3}
    assert decision["survival_guard_intervened"] is True
    assert decision["survival_guard_reason"] == "near_threat_stationary_request"
    assert row["survival_guard_interventions"] == 1
    assert row["movement_interventions"] == 1


def test_survival_guard_uses_only_immediately_previous_damage_event(tmp_path, monkeypatch):
    class DamageEnv:
        def __init__(self, **_kwargs):
            self.steps = 0

        def reset(self, *, seed):
            obs = np.zeros(76, dtype=np.float32)
            obs[12] = 78.0 / 256.0
            obs[18] = 1.0
            obs[19] = 8.0 / 64.0
            obs[68:76] = 1.0
            return obs, {"seed": seed, "seconds": 0.0, "health": 5,
                "damage": 0, "kills": 0, "pickups_collected": 0, "outcome": "running"}

        def step(self, _action):
            self.steps += 1
            obs = np.zeros(76, dtype=np.float32)
            obs[12] = 78.0 / 256.0
            obs[18] = 1.0
            obs[19] = 8.0 / 64.0
            if self.steps == 1:
                info = {"seconds": 1.0, "health": 4, "damage": 1, "kills": 0,
                    "pickups_collected": 0, "outcome": "running"}
                return obs, 0.0, False, False, info
            info = {"seconds": 2.0, "health": 4, "damage": 1, "kills": 20,
                "pickups_collected": 0, "outcome": "success", "is_success": True}
            return obs, 0.0, True, False, info

        def close(self):
            pass

    class SequenceProvider:
        actions = [GameAction(5, 8, 1), GameAction(1, 8, 1)]
        def __init__(self):
            self.calls = 0
        def call_tool(self, *_args, **_kwargs):
            action = self.actions[self.calls]
            self.calls += 1
            return ChatResult("step_game", action.__dict__, {}, {})

    monkeypatch.setattr("gamepilot.llm_agent.evaluator.PilotEnv", DamageEnv)
    monkeypatch.setattr("gamepilot.llm_agent.safety.rule_action", lambda _obs: np.array([5, 2]))
    path = tmp_path / "damage-guard.json"
    row = evaluate_episode(TaskAgent(SequenceProvider()), load_task(TASK_DIR / "kill_target.json"),
        seed=2000, trace_path=path, survival_guard=True)
    trace = json.loads(path.read_text(encoding="utf-8"))

    assert row["task_status"] == "success"
    assert row["survival_guard_interventions"] == 1
    assert trace["decisions"][0]["survival_guard_intervened"] is False
    assert trace["decisions"][1]["survival_guard_intervened"] is True
    assert trace["decisions"][1]["survival_guard_reason"] == "recent_damage_moving_toward_threat"
    assert trace["decisions"][1]["executed_action"] == {"move": 5, "shoot": 8, "repeat": 1}


def test_evaluate_episode_rejects_multiple_movement_overrides():
    task = load_task(TASK_DIR / "kill_target.json")
    with pytest.raises(ValueError, match="only one movement override"):
        evaluate_episode(TaskAgent(object()), task, seed=2000,
                         safety_shield=True, survival_guard=True)


def test_evaluate_task_agent_aggregates_shield_interventions(tmp_path, monkeypatch):
    class TowardThreatProvider:
        def call_tool(self, *_args, **_kwargs):
            return ChatResult("step_game", {"move": 1, "shoot": 8, "repeat": 3},
                {"role": "assistant", "content": ""},
                {"prompt_tokens": 2, "completion_tokens": 1})

    _install_shield_test_env(monkeypatch)
    task = load_task(TASK_DIR / "kill_target.json")

    summary = evaluate_task_agent(TaskAgent(TowardThreatProvider(), max_repeat=3), task,
        seeds=[2000, 2001], trace_directory=tmp_path, safety_shield=True)

    assert summary["policy"] == "llm_safety_shield"
    assert summary["total_shield_interventions"] == 2
    assert summary["total_llm_decisions"] == 2
    assert summary["shield_intervention_rate"] == 1.0
    assert summary["budget_qualified_success_rate"] == 1.0
    assert summary["mean_reported_tokens_per_success"] == 3.0
    assert summary["mean_raw_stationary_ratio_per_episode"] is not None
    assert all(row["policy"] == "llm_safety_shield" for row in summary["rows"])


def test_evaluate_task_agent_zero_decisions_has_zero_intervention_rate(monkeypatch):
    class UnavailableProvider:
        def call_tool(self, *_args, **_kwargs):
            raise ProviderError("transport_error")

    _install_shield_test_env(monkeypatch)
    task = load_task(TASK_DIR / "kill_target.json")

    summary = evaluate_task_agent(TaskAgent(UnavailableProvider()), task,
        seeds=[2000], safety_shield=True)

    assert summary["policy"] == "llm_safety_shield"
    assert summary["invalid_episodes"] == 1
    assert summary["total_llm_decisions"] == 0
    assert summary["total_shield_interventions"] == 0
    assert summary["shield_intervention_rate"] == 0.0


def test_provider_failure_counts_the_attempt_in_agent_usage():
    class FailedProvider:
        def call_tool(self, *_args, **_kwargs):
            raise ProviderError("transport_error")

    task = load_task(TASK_DIR / "kill_target.json")
    agent = TaskAgent(FailedProvider())
    with pytest.raises(ProviderError):
        agent.decide(task, np.zeros(76), {}, decision_index=0)
    assert agent.usage["model_requests"] == 1
    assert agent.usage["model_latency_seconds"] >= 0


def test_disabled_shield_preserves_history_contract(tmp_path, monkeypatch):
    class Provider:
        def call_tool(self, *_args, **_kwargs):
            return ChatResult("step_game", {"move": 1, "shoot": 8, "repeat": 3}, {}, {})
    actions = _install_shield_test_env(monkeypatch)
    agent = TaskAgent(Provider())
    row = evaluate_episode(agent, load_task(TASK_DIR / "kill_target.json"), seed=2000)
    assert row["policy"] == "llm"
    assert actions == [[1, 8]]
    assert row["shield_interventions"] == 0
    assert "raw_action" not in agent.history[-1]


def test_step_failure_preserves_partial_shield_decision(tmp_path, monkeypatch):
    class Provider:
        def call_tool(self, *_args, **_kwargs):
            return ChatResult("step_game", {"move": 1, "shoot": 8, "repeat": 3}, {}, {})
    class BrokenStepEnv:
        def __init__(self, **kwargs):
            self.steps = 0
        def reset(self, *, seed):
            obs = np.zeros(76)
            obs[12], obs[18], obs[19] = 78 / 256, 1, 8 / 64
            obs[68:] = 1
            return obs, dict(seconds=0, health=5, damage=0, kills=0,
                             pickups_collected=0, outcome="running")
        def step(self, action):
            self.steps += 1
            if self.steps == 2:
                raise ConnectionError("engine disconnected")
            obs, info = self.reset(seed=0)
            info["seconds"] = 0.1
            return obs, 0.0, False, False, info
        def close(self):
            pass
    monkeypatch.setattr("gamepilot.llm_agent.evaluator.PilotEnv", BrokenStepEnv)
    path = tmp_path / "partial.json"
    row = evaluate_episode(TaskAgent(Provider()), load_task(TASK_DIR / "kill_target.json"),
        seed=2000, safety_shield=True, trace_path=path)
    trace = json.loads(path.read_text())
    assert row["task_status"] == "invalid"
    assert row["llm_decisions"] == 1
    assert row["shield_interventions"] == 1
    assert row["shield_intervention_rate"] == 1.0
    assert trace["decisions"][0]["executed_repeat"] == 1
    assert trace["decisions"][0]["batch_stop_reason"] == "execution_ConnectionError"
    assert trace["actions"] == [[5, 8]]
    assert row["prompt_tokens"] is None
    assert row["completion_tokens"] is None


def test_enabled_without_interventions_keeps_identical_model_inputs(monkeypatch):
    class RecordingProvider:
        def __init__(self):
            self.inputs = []
        def call_tool(self, messages, **kwargs):
            self.inputs.append(messages)
            return ChatResult("step_game", dict(move=0, shoot=8, repeat=1), {}, {})
    class TwoStepEnv:
        def __init__(self, **kwargs):
            self.steps = 0
        def reset(self, *, seed):
            return np.zeros(76), dict(seconds=0, health=5, damage=0, kills=0,
                                     pickups_collected=0, outcome="running")
        def step(self, action):
            self.steps += 1
            obs, info = self.reset(seed=0)
            info.update(seconds=self.steps, kills=20 if self.steps == 2 else 0)
            return obs, 0, False, False, info
        def close(self):
            pass
    monkeypatch.setattr("gamepilot.llm_agent.evaluator.PilotEnv", TwoStepEnv)
    task = load_task(TASK_DIR / "kill_target.json")
    raw, shielded = RecordingProvider(), RecordingProvider()
    evaluate_episode(TaskAgent(raw), task, seed=2000)
    result = evaluate_episode(TaskAgent(shielded), task, seed=2000, safety_shield=True)
    assert result["shield_interventions"] == 0
    assert len(raw.inputs) == 2
    assert shielded.inputs == raw.inputs


def test_task_agent_history_compression_defaults_preserve_projection_and_usage():
    agent = TaskAgent(object())
    agent.history = [{"action": {"move": 1}, "before": {"private": True},
                      "delta": {"damage": 1}, "task_status": "running",
                      "task_reason": "continue"}]

    assert agent._prompt_history() == [{"action": {"move": 1},
        "delta": {"damage": 1}, "task_status": "running", "task_reason": "continue"}]
    assert not any(key.startswith("history_tokens_") for key in agent.usage)


@pytest.mark.parametrize("kwargs", [
    {"history_token_budget": 0}, {"history_token_budget": -1},
    {"history_token_budget": True}, {"history_token_budget": 1.5},
    {"keep_recent": -1}, {"keep_recent": 17}, {"keep_recent": True},
])
def test_task_agent_rejects_invalid_history_compression_settings(kwargs):
    with pytest.raises(ValueError):
        TaskAgent(object(), **kwargs)


def test_task_agent_opt_in_history_compression_reports_call_and_cumulative_usage():
    class RecordingProvider:
        def __init__(self):
            self.payload = None

        def call_tool(self, messages, *, max_repeat):
            self.payload = json.loads(messages[-1]["content"])
            return ChatResult("step_game", {"move": 0, "shoot": 8, "repeat": 1}, {},
                              {"prompt_tokens": 2, "completion_tokens": 1})

    provider = RecordingProvider()
    agent = TaskAgent(provider, history_token_budget=10_000, keep_recent=1)
    agent.history = [
        {"action": {"move": index, "shoot": 8}, "delta": {"damage": 1 if index == 0 else 0,
            "kills": index, "pickups_collected": 0}, "task_status": "running",
         "task_reason": "continue"}
        for index in range(4)]

    _action, call_usage = agent.decide(load_task(TASK_DIR / "kill_target.json"),
        np.zeros(76, dtype=np.float32), {"seconds": 0}, decision_index=4)

    compressed = provider.payload["recent_history"]
    assert len(compressed["kept_recent"]) == 1
    assert compressed["summaries"][0]["episodes"] == 3
    assert compressed["key_events"][0]["history_index"] == 0
    assert call_usage["history_tokens_before"] > 0
    assert call_usage["history_tokens_after"] >= 0
    assert call_usage["history_tokens_saved"] == max(
        0, call_usage["history_tokens_before"] - call_usage["history_tokens_after"])
    assert agent.usage["history_tokens_before"] == call_usage["history_tokens_before"]
    assert call_usage["history_over_budget"] is False
    assert call_usage["history_items_dropped"] == 0


def test_evaluate_episode_compression_metrics_reach_trace_and_are_absent_when_disabled(tmp_path, monkeypatch):
    class Provider:
        def call_tool(self, *_args, **_kwargs):
            return ChatResult("step_game", {"move": 0, "shoot": 8, "repeat": 1}, {},
                              {"prompt_tokens": 2, "completion_tokens": 1})

    _install_shield_test_env(monkeypatch)
    task = load_task(TASK_DIR / "kill_target.json")
    compressed_path = tmp_path / "compressed.json"
    compressed = evaluate_episode(TaskAgent(Provider(), history_token_budget=128), task,
        seed=2000, trace_path=compressed_path)
    compressed_trace = json.loads(compressed_path.read_text(encoding="utf-8"))
    assert "history_tokens_before" in compressed
    assert "history_tokens_after" in compressed
    assert "history_tokens_saved" in compressed_trace["decisions"][0]
    assert "history_over_budget" in compressed_trace["decisions"][0]
    assert "history_items_dropped" in compressed
    assert compressed_trace["decisions"][0]["history_tokens_before"] == compressed["history_tokens_before"]

    disabled_path = tmp_path / "disabled.json"
    disabled = evaluate_episode(TaskAgent(Provider()), task, seed=2000,
                                trace_path=disabled_path)
    disabled_trace = json.loads(disabled_path.read_text(encoding="utf-8"))
    assert "history_tokens_before" not in disabled
    assert "history_tokens_before" not in disabled_trace["decisions"][0]
