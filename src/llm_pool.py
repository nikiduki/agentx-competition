import json
import os
import time
from dataclasses import dataclass
from typing import Any

import httpx


DEFAULT_MODEL_CANDIDATES = (
    "cerebras:qwen-3-235b-a22b-instruct-2507"
)
SUPPORTED_PROVIDERS = {"cerebras", "fallback"}


def _parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def _expand_key_entries(raw: str) -> list[str]:
    value = raw.strip()
    if not value:
        return []

    normalized = (
        value.replace("\\r\\n", "\n")
        .replace("\\n", "\n")
        .replace("\\r", "\n")
    )

    entries: list[str] = []
    for line in normalized.splitlines():
        chunk = line.strip()
        if not chunk or chunk.startswith("#"):
            continue
        for part in chunk.replace(";", ",").split(","):
            token = part.strip()
            if token and not token.startswith("#"):
                entries.append(token)
    return entries


def infer_provider_from_key(key: str) -> str | None:
    lower = key.strip().lower()
    if not lower:
        return None
    if lower.startswith("csk-"):
        return "cerebras"
    if lower.startswith(("sk-", "or-", "gsk_", "xai-")):
        return "fallback"
    return None


def mask_key(key: str) -> str:
    cleaned = key.strip()
    if len(cleaned) < 10:
        return "***"
    return f"{cleaned[:4]}...{cleaned[-4:]}"


@dataclass(frozen=True)
class KeySlot:
    provider: str
    key: str
    label: str


@dataclass(frozen=True)
class ModelCandidate:
    provider: str
    model: str
    base_url: str


class LLMRouterError(RuntimeError):
    pass


class LLMRouter:
    def __init__(self):
        self.max_retries = int(os.getenv("AGENT_LLM_MAX_RETRIES", "2"))
        self.timeout_s = int(os.getenv("AGENT_LLM_TIMEOUT_SECONDS", "90"))
        self.provider_priority = _parse_csv(
            os.getenv("AGENT_PROVIDER_PRIORITY", "cerebras,fallback")
        )
        fallback_base = os.getenv("FALLBACK_BASE_URL", "").strip().rstrip("/")
        self.provider_to_base_url = {
            "cerebras": os.getenv("CEREBRAS_BASE_URL", "https://api.cerebras.ai/v1").rstrip("/"),
        }
        if fallback_base:
            self.provider_to_base_url["fallback"] = fallback_base

        self.keys_by_provider = self._load_keys()
        self.model_candidates = self._load_model_candidates()
        self.provider_offsets: dict[str, int] = {
            provider: 0 for provider in self.keys_by_provider.keys()
        }
        self.cooldown_until: dict[tuple[str, int], float] = {}
        self.model_disabled_until: dict[tuple[str, str], float] = {}

    def _load_model_candidates(self) -> list[ModelCandidate]:
        raw = os.getenv("AGENT_MODEL_CANDIDATES", DEFAULT_MODEL_CANDIDATES)
        items = _parse_csv(raw)
        fallback_model = os.getenv("AGENT_FALLBACK_MODEL", "").strip()
        if fallback_model and "fallback" in self.provider_to_base_url:
            items.append(f"fallback:{fallback_model}")
        parsed: list[ModelCandidate] = []
        for item in items:
            if ":" not in item:
                continue
            provider, model = item.split(":", 1)
            provider = provider.strip().lower()
            model = model.strip()
            if not provider or not model:
                continue
            base_url = self.provider_to_base_url.get(provider)
            if not base_url:
                continue
            parsed.append(ModelCandidate(provider=provider, model=model, base_url=base_url))

        if not parsed:
            raise LLMRouterError(
                "No AGENT_MODEL_CANDIDATES configured. Example: cerebras:qwen-3-235b-a22b-instruct-2507"
            )

        # Respect provider priority while preserving candidate order within provider.
        priority_map = {provider: i for i, provider in enumerate(self.provider_priority)}
        parsed.sort(key=lambda c: priority_map.get(c.provider, 999))
        return parsed

    def _load_keys(self) -> dict[str, list[KeySlot]]:
        slots: list[KeySlot] = []
        file_slots: list[KeySlot] = []

        inline_keys = os.getenv("AGENT_KEYS_INLINE", "").strip()
        if inline_keys:
            for line_no, line in enumerate(_expand_key_entries(inline_keys), start=1):
                provider = None
                key = line
                if ":" in line:
                    maybe_provider, maybe_key = line.split(":", 1)
                    if maybe_provider.lower() in SUPPORTED_PROVIDERS:
                        provider = maybe_provider.lower()
                        key = maybe_key.strip()
                provider = provider or infer_provider_from_key(key)
                if not provider or not key:
                    continue
                slots.append(
                    KeySlot(
                        provider=provider,
                        key=key,
                        label=f"{provider}:inline:{line_no}:{mask_key(key)}",
                    )
                )

        csv_keys = os.getenv("AGENT_KEYS_CSV", "").strip()
        if csv_keys:
            for idx, raw in enumerate(_expand_key_entries(csv_keys), start=1):
                provider = None
                key = raw
                if ":" in raw:
                    maybe_provider, maybe_key = raw.split(":", 1)
                    if maybe_provider.lower() in SUPPORTED_PROVIDERS:
                        provider = maybe_provider.lower()
                        key = maybe_key.strip()
                provider = provider or infer_provider_from_key(key)
                if not provider or not key:
                    continue
                slots.append(
                    KeySlot(
                        provider=provider,
                        key=key,
                        label=f"{provider}:csv:{idx}:{mask_key(key)}",
                    )
                )

        keys_file = os.getenv("AGENT_KEYS_FILE", "keys.txt")
        if os.path.exists(keys_file):
            with open(keys_file, "r", encoding="utf-8") as handle:
                for line_no, raw_line in enumerate(handle, start=1):
                    line = raw_line.strip()
                    if not line or line.startswith("#"):
                        continue
                    provider: str | None = None
                    key = line

                    if ":" in line:
                        maybe_provider, maybe_key = line.split(":", 1)
                        if maybe_provider.lower() in SUPPORTED_PROVIDERS:
                            provider = maybe_provider.lower()
                            key = maybe_key.strip()
                    elif "=" in line:
                        maybe_name, maybe_value = line.split("=", 1)
                        maybe_name = maybe_name.strip().lower()
                        maybe_value = maybe_value.strip().strip('"').strip("'")
                        if maybe_name in {
                            "cerebras",
                            "cerebras_api_key",
                            "fallback",
                            "fallback_api_key",
                        }:
                            provider = "cerebras" if "cerebras" in maybe_name else "fallback"
                            key = maybe_value
                        else:
                            key = maybe_value

                    provider = provider or infer_provider_from_key(key)
                    if not provider or not key:
                        continue

                    slot = KeySlot(
                        provider=provider,
                        key=key,
                        label=f"{provider}:{line_no}:{mask_key(key)}",
                    )
                    slots.append(slot)
                    file_slots.append(slot)

        # Optional direct env keys
        for provider, env_name in [
            ("cerebras", "CEREBRAS_API_KEY"),
            ("fallback", "FALLBACK_API_KEY"),
        ]:
            env_value = os.getenv(env_name, "").strip()
            if env_value:
                slots.append(
                    KeySlot(
                        provider=provider,
                        key=env_value,
                        label=f"{provider}:env:{mask_key(env_value)}",
                    )
                )

        deduped_slots: list[KeySlot] = []
        seen: set[tuple[str, str]] = set()
        for slot in slots:
            key = (slot.provider, slot.key)
            if key in seen:
                continue
            seen.add(key)
            deduped_slots.append(slot)

        deduped_file_slots: list[KeySlot] = []
        seen_file: set[tuple[str, str]] = set()
        for slot in file_slots:
            key = (slot.provider, slot.key)
            if key in seen_file:
                continue
            seen_file.add(key)
            deduped_file_slots.append(slot)

        by_provider: dict[str, list[KeySlot]] = {}
        for slot in deduped_slots:
            by_provider.setdefault(slot.provider, []).append(slot)

        cerebras_pool_size_raw = os.getenv("AGENT_CEREBRAS_POOL_SIZE", "0").strip()
        try:
            cerebras_pool_size = int(cerebras_pool_size_raw)
        except ValueError:
            cerebras_pool_size = 0

        # Prefer keys from keys.txt, falling back to loaded order.
        # AGENT_CEREBRAS_POOL_SIZE <= 0 means "use all discovered Cerebras keys".
        if by_provider.get("cerebras"):
            file_cerebras = [slot for slot in deduped_file_slots if slot.provider == "cerebras"]
            limit = None if cerebras_pool_size <= 0 else cerebras_pool_size
            if file_cerebras:
                by_provider["cerebras"] = file_cerebras if limit is None else file_cerebras[:limit]
            else:
                current = by_provider["cerebras"]
                by_provider["cerebras"] = current if limit is None else current[:limit]

        if not by_provider:
            raise LLMRouterError(
                "No API keys loaded. Provide AGENT_KEYS_FILE (keys.txt) or CEREBRAS_API_KEY/FALLBACK_API_KEY."
            )

        return by_provider

    def _iter_slots(self, provider: str):
        slots = self.keys_by_provider.get(provider, [])
        if not slots:
            return

        start = self.provider_offsets.get(provider, 0) % len(slots)
        now = time.time()
        yielded = False
        for offset in range(len(slots)):
            idx = (start + offset) % len(slots)
            cooldown_key = (provider, idx)
            if self.cooldown_until.get(cooldown_key, 0.0) > now:
                continue
            yielded = True
            yield idx, slots[idx]

        if not yielded:
            for offset in range(len(slots)):
                idx = (start + offset) % len(slots)
                yield idx, slots[idx]

    @staticmethod
    def _is_terminal_key_error(status: int, code: str, message: str) -> bool:
        lowered = f"{code} {message}".lower()
        if status == 401:
            return True
        if "invalid api key" in lowered or "incorrect api key" in lowered:
            return True
        if "insufficient" in lowered and "credit" in lowered:
            return True
        if "quota" in lowered and "exceeded" in lowered:
            return True
        return False

    @staticmethod
    def _is_retryable_error(status: int, code: str, message: str) -> bool:
        lowered = f"{code} {message}".lower()
        if status in {408, 409, 425, 429}:
            return True
        if status >= 500:
            return True
        if "timeout" in lowered or "temporarily" in lowered:
            return True
        if "queue_exceeded" in lowered:
            return True
        return False

    @staticmethod
    def _is_response_format_unsupported(status: int, code: str, message: str) -> bool:
        lowered = f"{code} {message}".lower()
        if status not in {400, 404, 415, 422}:
            return False
        return any(
            token in lowered
            for token in [
                "response_format",
                "json_schema",
                "json_object",
                "unsupported parameter",
                "unsupported field",
            ]
        )

    @staticmethod
    def _extract_error_fields(body: str) -> tuple[str, str]:
        try:
            parsed = json.loads(body)
            if isinstance(parsed, dict):
                if isinstance(parsed.get("error"), dict):
                    err = parsed["error"]
                    return str(err.get("code", "")), str(err.get("message", ""))
                return str(parsed.get("code", "")), str(parsed.get("message", ""))
        except json.JSONDecodeError:
            pass
        return "", body[:400]

    def _post_chat_completion(
        self,
        *,
        base_url: str,
        key: str,
        model: str,
        messages: list[dict[str, Any]],
        response_format: dict[str, Any] | None,
        temperature: float,
        max_tokens: int,
    ) -> dict[str, Any]:
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format is not None:
            payload["response_format"] = response_format
        with httpx.Client(timeout=self.timeout_s) as client:
            response = client.post(
                f"{base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {key}",
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                    "User-Agent": "agentx-purple/1.0",
                },
                json=payload,
            )
            response.raise_for_status()
            return response.json()

    def complete_chat(
        self,
        *,
        messages: list[dict[str, Any]],
        response_format: dict[str, Any],
        temperature: float = 0.0,
        max_tokens: int = 900,
    ) -> dict[str, Any]:
        errors: list[str] = []

        for _ in range(self.max_retries + 1):
            for candidate in self.model_candidates:
                model_cooldown_key = (candidate.provider, candidate.model)
                if self.model_disabled_until.get(model_cooldown_key, 0.0) > time.time():
                    continue

                slots = list(self._iter_slots(candidate.provider) or [])
                if not slots:
                    continue

                for idx, slot in slots:
                    try:
                        response = self._post_chat_completion(
                            base_url=candidate.base_url,
                            key=slot.key,
                            model=candidate.model,
                            messages=messages,
                            response_format=response_format,
                            temperature=temperature,
                            max_tokens=max_tokens,
                        )
                        # Keep using the last successful key; rotate only on failures.
                        self.provider_offsets[candidate.provider] = idx
                        return response
                    except httpx.HTTPStatusError as http_error:
                        status_code = http_error.response.status_code
                        body = http_error.response.text
                        code, message = self._extract_error_fields(body)
                        if self._is_response_format_unsupported(status_code, code, message):
                            try:
                                response = self._post_chat_completion(
                                    base_url=candidate.base_url,
                                    key=slot.key,
                                    model=candidate.model,
                                    messages=messages,
                                    response_format=None,
                                    temperature=temperature,
                                    max_tokens=max_tokens,
                                )
                                self.provider_offsets[candidate.provider] = idx
                                return response
                            except (httpx.RequestError, httpx.HTTPStatusError, TimeoutError, json.JSONDecodeError):
                                # continue with regular failure handling below
                                pass
                        terminal = self._is_terminal_key_error(status_code, code, message)
                        retryable = self._is_retryable_error(status_code, code, message)

                        lowered = f"{code} {message}".lower()
                        if (
                            status_code == 404
                            or "does not exist" in lowered
                            or "not_found_error" in lowered
                            or "model not found" in lowered
                        ):
                            self.model_disabled_until[model_cooldown_key] = time.time() + 60 * 60

                        if terminal:
                            self.cooldown_until[(candidate.provider, idx)] = time.time() + 60 * 30
                        elif retryable:
                            self.cooldown_until[(candidate.provider, idx)] = time.time() + 10
                        self.provider_offsets[candidate.provider] = idx + 1

                        errors.append(
                            f"{slot.label} {candidate.model} -> HTTP {status_code}"
                        )
                    except (httpx.RequestError, TimeoutError) as net_error:
                        self.cooldown_until[(candidate.provider, idx)] = time.time() + 5
                        self.provider_offsets[candidate.provider] = idx + 1
                        errors.append(
                            f"{slot.label} {candidate.model} -> network {type(net_error).__name__}"
                        )
                    except json.JSONDecodeError:
                        self.cooldown_until[(candidate.provider, idx)] = time.time() + 3
                        self.provider_offsets[candidate.provider] = idx + 1
                        errors.append(
                            f"{slot.label} {candidate.model} -> invalid JSON response"
                        )

            # brief pause between full sweeps
            time.sleep(1.0)

        raise LLMRouterError(
            "All providers/models/keys failed. Recent errors: " + " | ".join(errors[-8:])
        )
