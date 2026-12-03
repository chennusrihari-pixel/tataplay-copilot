"""Reliable client for a chat-completion API.

Default: offline mock_llm. Set LLM_MODE=live to use a real endpoint instead
(key is read from the LLM_API_KEY environment variable, never stored in code).
"""
import os
import time

import mock_llm

BASE_DELAY = 0.05
MAX_RETRIES = 3
MODEL = "openai/gpt-4o-mini"
LIVE_URL = "https://openrouter.ai/api/v1/chat/completions"

# counters other scripts can read (e.g. rate limits recovered in one run)
STATS = {"rate_limited": 0, "length_notes": 0}


class LLMError(RuntimeError):
    """Raised for non-retryable API errors (400, 401, 404) or exhausted retries."""


def _post(headers, payload):
    """Send one request to the mock (default) or to the real endpoint (LLM_MODE=live)."""
    if os.getenv("LLM_MODE", "").lower() == "live":
        import requests
        return requests.post(LIVE_URL, headers=headers, json=payload, timeout=60)
    return mock_llm.post(mock_llm.URL, headers=headers, json=payload)


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Return the reply text for `messages`.

    Retries only on 429 (at most 3 retries, waiting BASE_DELAY * 2**n before
    retry n). Raises LLMError at once for 400/401/404. Notes when the reply
    was cut off (finish_reason == "length").
    """
    key = os.getenv("LLM_API_KEY", "mock-key")
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    payload = {"model": MODEL, "messages": messages,
               "temperature": temperature, "max_tokens": max_tokens}
    for n in range(MAX_RETRIES + 1):
        resp = _post(headers, payload)
        code = resp.status_code
        if code == 200:
            choice = resp.json()["choices"][0]
            if choice.get("finish_reason") == "length":
                STATS["length_notes"] += 1
                print("[llm_client] note: finish_reason='length' - reply was truncated")
            return choice["message"]["content"]
        if code == 429:
            STATS["rate_limited"] += 1
            if n < MAX_RETRIES:
                time.sleep(BASE_DELAY * 2 ** n)
                continue
            raise LLMError("Rate limit (429) persisted after 3 retries")
        if code in (400, 401, 404):
            raise LLMError(f"HTTP {code}: {resp.text}")
        raise LLMError(f"Unexpected HTTP {code}: {resp.text}")


def reset_stats():
    """Zero the counters (call together with mock_llm.reset())."""
    STATS["rate_limited"] = 0
    STATS["length_notes"] = 0