"""Check that the configured LLM (Mistral) is reachable before running the app.

Usage:  .\\.venv\\Scripts\\python scripts\\check_llm.py
Exit code 0 = ready; 1 = problem (the message says what to fix). Never prints the API key.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx  # noqa: E402

from app import config  # noqa: E402  (also loads .env)


def fail(msg: str) -> None:
    print(f"[FAIL] {msg}")
    sys.exit(1)


def main() -> None:
    provider = config.llm_provider()
    print(f"Provider: {provider}   Model: {config.llm_model_name()}")
    if provider == "offline":
        fail("No LLM configured. Set LLM_PROVIDER=mistral and MISTRAL_API_KEY=... in .env")
    if provider != "mistral":
        print("[INFO] Provider is not Mistral; this script only checks Mistral.")
        return

    key, model = os.environ["MISTRAL_API_KEY"], config.MISTRAL_MODEL
    headers = {"Authorization": f"Bearer {key}"}
    base = "https://api.mistral.ai/v1"

    r = httpx.get(f"{base}/models", headers=headers, timeout=30)
    if r.status_code == 401:
        fail("API key rejected (401). Copy a fresh key from https://console.mistral.ai/api-keys into .env")
    r.raise_for_status()
    available = {m["id"] for m in r.json()["data"]}
    print(f"[ OK ] API key accepted ({len(available)} models visible)")
    if model not in available:
        chat = sorted(m for m in available if m.startswith(("mistral-", "ministral-", "magistral-"))
                      and not any(x in m for x in ("embed", "ocr", "moderation")))
        fail(f"Model '{model}' is not available to this key. Set MISTRAL_MODEL in .env to one of: "
             f"{', '.join(chat)}  (recommended: ministral-14b-latest)")
    print(f"[ OK ] Model '{model}' is available")

    r = httpx.post(f"{base}/chat/completions", headers=headers, timeout=60, json={
        "model": model, "max_tokens": 5, "messages": [{"role": "user", "content": "Reply with: ok"}]})
    if r.status_code == 402:
        fail("Mistral returned 402 (no API plan / budget on this account). Open https://console.mistral.ai, "
             "go to Billing / Subscription, activate a plan (the free 'Experiment' plan is enough), then retry.")
    if r.status_code == 429:
        fail("Rate limited (429): your plan allows very few requests per minute. Wait a minute and retry.")
    if r.status_code != 200:
        fail(f"Chat call failed: {r.status_code} {r.text[:300]}")
    print("[ OK ] Chat completion works")

    from langchain_core.messages import HumanMessage

    from app.agent import llm_brain

    out = llm_brain.plan_calls([HumanMessage(
        "Register Jane Doe, email [EMAIL_1], age 19, category Youth, stage Prototype")], "participant")
    print(f"[ OK ] Agent planner works -> intent={out['intent']}, tools: "
          f"{' -> '.join(c['tool'] for c in out['calls']) or '(none)'}")
    if config.LLM_REQUESTS_PER_MINUTE:
        print(f"[INFO] Client-side limit: {config.LLM_REQUESTS_PER_MINUTE} requests/minute per model "
              f"(fallback model: {config.MISTRAL_FALLBACK_MODEL or 'none'})")
    print("\nReady: start the app with .\\run.ps1 — the header badge should read 'LLM: mistral · "
          f"{model}'.")


if __name__ == "__main__":
    main()
