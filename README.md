# TA2 Purple Agent (AgentBeats)

Policy-aware purple agent for **tau2-agentbeats** with:

- structured decision controller (one action per turn)
- strict JSON normalization / safe fallback behavior
- domain playbooks (airline / retail / telecom)
- provider/key failover routing for Cerebras (+ optional OpenAI-compatible fallback)

This project is based on the official purple baseline template, but the controller/prompting architecture is rewritten.

---

## Repository layout

```text
src/
  agent.py        # policy-aware controller + contract parsing + normalization
  llm_pool.py     # provider/model/key routing + retry/failover
  executor.py
  messenger.py
  server.py
tests/
  test_agent.py               # A2A conformance (requires running server)
  test_controller_utils.py    # unit tests for parser/normalizer
  test_llm_pool.py            # unit tests for key-pool failover
```

---

## Environment setup

```bash
cp sample.env .env
uv sync --extra test
```

### Key pool options

The agent loads keys in this order:

1. `AGENT_KEYS_INLINE` (multi-line `provider:key`)
2. `AGENT_KEYS_CSV` (comma-separated)
3. `AGENT_KEYS_FILE` (default `keys.txt`, one key per line)
4. single-key env fallback (`CEREBRAS_API_KEY`)
5. optional generic fallback env (`FALLBACK_API_KEY`) with `FALLBACK_BASE_URL` + `AGENT_FALLBACK_MODEL`

Key policy:
- for **Cerebras**, a **key pool** is used (`AGENT_CEREBRAS_POOL_SIZE`, default 0 = all keys)
- on key/provider errors (401/429/timeout), the router switches to the next key
- optional provider `fallback` is used only if all three are set:
  - `FALLBACK_BASE_URL`
  - `FALLBACK_API_KEY`
  - `AGENT_FALLBACK_MODEL`

Supported key inference by prefix:

- `csk-...` -> `cerebras`

Example `keys.txt`:

```text
cerebras:csk-...
cerebras:csk-...
fallback:sk-...
```

---

## Run locally

```bash
uv run src/server.py --host 0.0.0.0 --port 9009
```

---

## Tests

### Unit tests

```bash
uv run pytest -v tests/test_controller_utils.py tests/test_llm_pool.py
```

### A2A conformance (agent must be running)

```bash
uv run pytest -v tests/test_agent.py --agent-url http://localhost:9009
```

---

## Local tau2 evaluation (smoke)

Use official evaluator from `RDI-Foundation/tau2-agentbeats` (or tutorial scenario) and run a small airline slice first (`num_tasks=1..5`).

Recommended sequence:

1. Start this purple agent on `:9009`
2. Start tau2 green evaluator
3. Send assessment request with participants=`{"agent": "http://localhost:9009"}` and config including `domain`, `num_tasks`

Then scale to `num_tasks=50` for final airline candidate runs.

---

## AgentBeats submit

### Quick Submit (recommended)

On tau2 benchmark page:

- set manifest URL to this repo's `amber-manifest.json5` raw URL
- pass config values:
  - `agent_model_candidates`
  - `agent_provider_priority`
  - `agent_keys_inline` (or `cerebras_api_key`)

### Manual submit

Follow `RDI-Foundation/tau2-agentbeats-leaderboard` instructions:

1. Fork leaderboard repo
2. Edit `scenario.toml`/submission manifest to reference this agent manifest
3. Add secrets
4. Run workflow and open PR with results

---

## Notes

- The controller is intentionally conservative: if output is malformed or policy is unclear, it falls back to a safe `respond` action.
- No task-specific hardcoded answer tables are used.
