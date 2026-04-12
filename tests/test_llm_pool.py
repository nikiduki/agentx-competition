import pathlib
import sys

import httpx

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_pool import LLMRouter, _expand_key_entries, infer_provider_from_key  # noqa: E402


def test_infer_provider_from_key_prefixes():
    assert infer_provider_from_key("csk-abcdef") == "cerebras"
    assert infer_provider_from_key("sk-or-v1-abcdef") == "fallback"
    assert infer_provider_from_key("or-abcdef") == "fallback"
    assert infer_provider_from_key("sk-proj-abcdef") == "fallback"
    assert infer_provider_from_key("random") is None


def test_expand_key_entries_supports_escaped_newlines_and_commas():
    raw = (
        "cerebras:csk-key-111111\\n"
        "cerebras:csk-key-222222,unknown:abc123;"
        "cerebras:csk-key-333333"
    )
    assert _expand_key_entries(raw) == [
        "cerebras:csk-key-111111",
        "cerebras:csk-key-222222",
        "unknown:abc123",
        "cerebras:csk-key-333333",
    ]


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


def test_router_parses_inline_escaped_newline_pool(monkeypatch):
    monkeypatch.setenv(
        "AGENT_KEYS_INLINE",
        "cerebras:csk-key-111111\\ncerebras:csk-key-222222\\nunknown:abc123",
    )
    monkeypatch.setenv("AGENT_MODEL_CANDIDATES", "cerebras:qwen-3-235b-a22b-instruct-2507")
    monkeypatch.setenv("AGENT_KEYS_FILE", "/tmp/does-not-exist-keys.txt")

    router = LLMRouter()
    cerebras_slots = router.keys_by_provider.get("cerebras", [])
    assert len(cerebras_slots) == 2
    assert [slot.key for slot in cerebras_slots] == ["csk-key-111111", "csk-key-222222"]


def test_router_rotates_cerebras_keys_on_http_429(monkeypatch, tmp_path):
    keys_file = tmp_path / "keys.txt"
    keys_file.write_text(
        "\n".join(
            [
                "csk-key-111111",
                "csk-key-222222",
                "csk-key-333333",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("AGENT_MODEL_CANDIDATES", "cerebras:qwen-3-235b-a22b-instruct-2507")
    monkeypatch.setenv("AGENT_KEYS_FILE", str(keys_file))
    monkeypatch.setenv("AGENT_CEREBRAS_POOL_SIZE", "10")
    monkeypatch.delenv("AGENT_KEYS_INLINE", raising=False)

    router = LLMRouter()
    calls: list[str] = []

    def fake_post_chat_completion(*, base_url, key, model, messages, response_format, temperature, max_tokens):
        calls.append(key)
        if len(calls) == 1:
            request = httpx.Request("POST", f"{base_url}/chat/completions")
            response = httpx.Response(
                429,
                request=request,
                text='{"error":{"code":"rate_limit","message":"too many requests"}}',
            )
            raise httpx.HTTPStatusError("rate limited", request=request, response=response)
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
    assert calls[0] != calls[1]
    assert response["choices"][0]["message"]["content"]


def test_router_sticks_to_last_successful_key(monkeypatch):
    monkeypatch.setenv("AGENT_MODEL_CANDIDATES", "cerebras:qwen-3-235b-a22b-instruct-2507")
    monkeypatch.setenv("AGENT_KEYS_INLINE", "cerebras:csk-key-111111\ncerebras:csk-key-222222")
    monkeypatch.setenv("AGENT_KEYS_FILE", "/tmp/does-not-exist-keys.txt")

    router = LLMRouter()
    calls: list[str] = []

    def fake_post_chat_completion(*, base_url, key, model, messages, response_format, temperature, max_tokens):
        calls.append(key)
        return {"choices": [{"message": {"content": '{"name":"respond","arguments":{"content":"ok"}}'}}]}

    monkeypatch.setattr(router, "_post_chat_completion", fake_post_chat_completion)

    router.complete_chat(messages=[{"role": "user", "content": "hi"}], response_format={"type": "json_object"})
    router.complete_chat(messages=[{"role": "user", "content": "hi again"}], response_format={"type": "json_object"})

    assert calls == ["csk-key-111111", "csk-key-111111"]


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
    ]


def test_cerebras_pool_uses_all_keys_from_file_by_default(monkeypatch, tmp_path):
    key_lines = [f"csk-key-{i:02d}" for i in range(1, 13)]
    keys_file = tmp_path / "keys.txt"
    keys_file.write_text("\n".join(key_lines) + "\n", encoding="utf-8")

    monkeypatch.setenv("AGENT_KEYS_FILE", str(keys_file))
    monkeypatch.setenv("AGENT_MODEL_CANDIDATES", "cerebras:qwen-3-235b-a22b-instruct-2507")
    monkeypatch.delenv("AGENT_CEREBRAS_POOL_SIZE", raising=False)
    monkeypatch.delenv("AGENT_KEYS_INLINE", raising=False)

    router = LLMRouter()
    cerebras_slots = router.keys_by_provider.get("cerebras", [])
    assert len(cerebras_slots) == 12
    assert [slot.key for slot in cerebras_slots] == key_lines


def test_cerebras_pool_size_can_limit_keys(monkeypatch, tmp_path):
    key_lines = [f"csk-key-{i:02d}" for i in range(1, 13)]
    keys_file = tmp_path / "keys.txt"
    keys_file.write_text("\n".join(key_lines) + "\n", encoding="utf-8")

    monkeypatch.setenv("AGENT_KEYS_FILE", str(keys_file))
    monkeypatch.setenv("AGENT_MODEL_CANDIDATES", "cerebras:qwen-3-235b-a22b-instruct-2507")
    monkeypatch.setenv("AGENT_CEREBRAS_POOL_SIZE", "5")
    monkeypatch.delenv("AGENT_KEYS_INLINE", raising=False)

    router = LLMRouter()
    cerebras_slots = router.keys_by_provider.get("cerebras", [])
    assert len(cerebras_slots) == 5
    assert [slot.key for slot in cerebras_slots] == key_lines[:5]


def test_optional_fallback_provider_is_added_only_when_configured(monkeypatch):
    monkeypatch.setenv("AGENT_KEYS_INLINE", "cerebras:csk-key-111111")
    monkeypatch.setenv("FALLBACK_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("FALLBACK_API_KEY", "sk-fallback-123456")
    monkeypatch.setenv("AGENT_FALLBACK_MODEL", "gemini-2.5-flash")
    monkeypatch.delenv("AGENT_KEYS_FILE", raising=False)

    router = LLMRouter()
    models = [(c.provider, c.model) for c in router.model_candidates]
    assert models == [
        ("cerebras", "qwen-3-235b-a22b-instruct-2507"),
        ("fallback", "gemini-2.5-flash"),
    ]
    fallback_slots = router.keys_by_provider.get("fallback", [])
    assert len(fallback_slots) == 1
    assert fallback_slots[0].key == "sk-fallback-123456"


def test_router_retries_without_response_format_when_provider_rejects_it(monkeypatch):
    monkeypatch.setenv("AGENT_KEYS_INLINE", "fallback:sk-fallback-123456")
    monkeypatch.setenv("AGENT_PROVIDER_PRIORITY", "fallback")
    monkeypatch.setenv("AGENT_MODEL_CANDIDATES", "")
    monkeypatch.setenv("FALLBACK_BASE_URL", "https://openrouter.example/v1")
    monkeypatch.setenv("AGENT_FALLBACK_MODEL", "openai/gpt-4o-mini")
    monkeypatch.delenv("AGENT_KEYS_FILE", raising=False)

    router = LLMRouter()
    calls: list[dict[str, object]] = []

    def fake_post_chat_completion(*, base_url, key, model, messages, response_format, temperature, max_tokens):
        calls.append({"key": key, "model": model, "response_format": response_format})
        if len(calls) == 1:
            request = httpx.Request("POST", f"{base_url}/chat/completions")
            response = httpx.Response(
                400,
                request=request,
                text='{"error":{"code":"unsupported_parameter","message":"response_format is not supported"}}',
            )
            raise httpx.HTTPStatusError("unsupported response_format", request=request, response=response)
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
    out = router.complete_chat(
        messages=[{"role": "user", "content": "hi"}],
        response_format={"type": "json_object"},
    )

    assert out["choices"][0]["message"]["content"]
    assert len(calls) == 2
    assert calls[0]["response_format"] == {"type": "json_object"}
    assert calls[1]["response_format"] is None
