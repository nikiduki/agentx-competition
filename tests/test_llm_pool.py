import pathlib
import sys

import httpx

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_pool import LLMRouter, infer_provider_from_key  # noqa: E402


def test_infer_provider_from_key_prefixes():
    assert infer_provider_from_key("csk-abcdef") == "cerebras"
    assert infer_provider_from_key("sk-or-v1-abcdef") == "openrouter"
    assert infer_provider_from_key("or-abcdef") == "openrouter"
    assert infer_provider_from_key("random") is None


def test_router_rotates_keys_on_network_error(monkeypatch):
    monkeypatch.setenv("AGENT_MODEL_CANDIDATES", "cerebras:llama3.1-8b")
    monkeypatch.setenv("AGENT_KEYS_INLINE", "cerebras:csk-key-111111\ncerebras:csk-key-222222")
    monkeypatch.delenv("AGENT_KEYS_FILE", raising=False)

    router = LLMRouter()

    calls = []

    def fake_post_chat_completion(*, base_url, key, model, messages, response_format, temperature, max_tokens):
        calls.append((key, model))
        if len(calls) == 1:
            raise httpx.ConnectTimeout("temporary timeout")
        return {
            "choices": [
                {
                    "message": {
                        "content": '{"name":"respond","arguments":{"content":"ok"}}'
                    }
                }
            ]
        }

    monkeypatch.setattr(router, "_post_chat_completion", fake_post_chat_completion)

    response = router.complete_chat(
        messages=[{"role": "user", "content": "hi"}],
        response_format={"type": "json_object"},
        temperature=0.0,
        max_tokens=32,
    )

    assert len(calls) >= 2
    assert response["choices"][0]["message"]["content"]


def test_router_raises_after_all_failures(monkeypatch):
    monkeypatch.setenv("AGENT_MODEL_CANDIDATES", "cerebras:llama3.1-8b")
    monkeypatch.setenv("AGENT_KEYS_INLINE", "cerebras:csk-key-111111")
    monkeypatch.delenv("AGENT_KEYS_FILE", raising=False)

    router = LLMRouter()

    def always_fail(**kwargs):
        raise httpx.ConnectError("down")

    monkeypatch.setattr(router, "_post_chat_completion", always_fail)

    try:
        router.complete_chat(
            messages=[{"role": "user", "content": "hi"}],
            response_format={"type": "json_object"},
        )
        raise AssertionError("Expected exception")
    except Exception as exc:  # noqa: BLE001
        assert "All providers/models/keys failed" in str(exc)


def test_default_model_candidates_match_policy(monkeypatch):
    monkeypatch.delenv("AGENT_MODEL_CANDIDATES", raising=False)
    monkeypatch.setenv("AGENT_KEYS_INLINE", "cerebras:csk-key-111111")
    monkeypatch.delenv("AGENT_KEYS_FILE", raising=False)

    router = LLMRouter()
    models = [(c.provider, c.model) for c in router.model_candidates]
    assert models == [
        ("cerebras", "qwen-3-235b-a22b-instruct-2507"),
        ("openrouter", "minimax/minimax-m2.5:free"),
    ]


def test_cerebras_uses_only_first_loaded_key(monkeypatch):
    monkeypatch.setenv(
        "AGENT_KEYS_INLINE",
        "cerebras:csk-key-111111\ncerebras:csk-key-222222\nopenrouter:sk-or-v1-test",
    )
    monkeypatch.setenv("AGENT_MODEL_CANDIDATES", "cerebras:qwen-3-235b-a22b-instruct-2507")
    monkeypatch.delenv("AGENT_KEYS_FILE", raising=False)

    router = LLMRouter()
    cerebras_slots = router.keys_by_provider.get("cerebras", [])
    assert len(cerebras_slots) == 1
    assert cerebras_slots[0].key == "csk-key-111111"
