#!/usr/bin/env python3
"""Generate Quick Submit form values from local keys without storing secrets in git."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

MANIFEST_URL = "https://raw.githubusercontent.com/nikiduki/agentx-competition/main/amber-manifest.json5"
MODEL_CANDIDATES = "cerebras:qwen-3-235b-a22b-instruct-2507"
PROVIDER_PRIORITY = "cerebras,fallback"


def mask(secret: str) -> str:
    if len(secret) < 12:
        return "***"
    return f"{secret[:6]}...{secret[-4:]}"


def cerebras_keys_pool(keys_file: Path, limit: int = 0) -> list[str]:
    if not keys_file.exists():
        return []
    keys: list[str] = []
    max_keys = None if limit <= 0 else limit
    for raw in keys_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if ":" in line:
            pfx, rest = line.split(":", 1)
            if pfx.lower() == "cerebras":
                keys.append(rest.strip())
                if max_keys is not None and len(keys) >= max_keys:
                    break
                continue
        if line.lower().startswith("csk-"):
            keys.append(line)
            if max_keys is not None and len(keys) >= max_keys:
                break
    return keys


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keys-file", default="keys.txt")
    parser.add_argument("--limit", type=int, default=0, help="0 = all keys from keys.txt")
    parser.add_argument("--fallback-base-url", default=os.getenv("FALLBACK_BASE_URL", ""))
    parser.add_argument("--fallback-api-key", default=os.getenv("FALLBACK_API_KEY", ""))
    parser.add_argument("--fallback-model", default=os.getenv("AGENT_FALLBACK_MODEL", ""))
    parser.add_argument("--show-secrets", action="store_true", help="Print full keys (careful).")
    parser.add_argument(
        "--output",
        default="",
        help="Optional output file path (stores exactly what is printed).",
    )
    args = parser.parse_args()

    keys_file = Path(args.keys_file)
    cerebras_pool = cerebras_keys_pool(keys_file, args.limit)
    cerebras_primary = cerebras_pool[0] if cerebras_pool else ""
    fallback_base_url = args.fallback_base_url.strip()
    fallback_api_key = args.fallback_api_key.strip()
    fallback_model = args.fallback_model.strip()
    model_candidates = MODEL_CANDIDATES
    if fallback_base_url and fallback_api_key and fallback_model:
        model_candidates = f"{MODEL_CANDIDATES},fallback:{fallback_model}"

    def out(secret: str) -> str:
        return secret if args.show_secrets else mask(secret) if secret else "<MISSING>"

    lines = [
        "Agent Manifest URL:",
        MANIFEST_URL,
        "",
        "agent_model_candidates:",
        model_candidates,
        "",
        "agent_provider_priority:",
        PROVIDER_PRIORITY,
        "",
        "agent_keys_inline:",
        *[f"cerebras:{out(key)}" for key in cerebras_pool],
        *(["fallback:" + out(fallback_api_key)] if fallback_api_key else []),
        "",
        "cerebras_api_key:",
        out(cerebras_primary),
        "",
        "fallback_base_url:",
        fallback_base_url or "<EMPTY = disabled>",
        "",
        "agent_fallback_model:",
        fallback_model or "<EMPTY = disabled>",
        "",
        "fallback_api_key:",
        out(fallback_api_key) if fallback_api_key else "<EMPTY = disabled>",
        "",
        "Fallback examples (any OpenAI-compatible endpoint):",
        "OpenRouter GPT-4o mini:",
        "  fallback_base_url=https://openrouter.ai/api/v1",
        "  agent_fallback_model=openai/gpt-4o-mini",
        "OpenAI GPT-4o mini:",
        "  fallback_base_url=https://api.openai.com/v1",
        "  agent_fallback_model=gpt-4o-mini",
        "",
        "green key (choose one by user_llm):",
        "green_openai_api_key OR green_gemini_api_key OR green_deepseek_api_key",
    ]
    text = "\n".join(lines)
    print(text)
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
