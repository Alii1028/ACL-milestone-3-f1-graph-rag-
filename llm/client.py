"""
Groq chat client.

One API key (GROQ_API_KEY in the environment or in a git-ignored .env file)
is used for every model. A failed call raises LLMCallError. The answer layer
turns that into the words "API connection error" and does not show the
exception text, so the key and the provider message stay out of the reply.

Owner: Member 3 - LLM layer
"""

import os
import re
import time
from pathlib import Path

from groq import Groq

from .models import BY_ID

REPO_ROOT = Path(__file__).resolve().parent.parent
API_ERROR = "API connection error"

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_client = None


class MissingAPIKey(RuntimeError):
    """GROQ_API_KEY is not set. The message never includes a key value."""


class LLMCallError(RuntimeError):
    """The Groq call failed or returned no answer text."""


def _first_choice(response):
    choices = getattr(response, "choices", None)
    if not isinstance(choices, (list, tuple)) or not choices or getattr(choices[0], "message", None) is None:
        raise LLMCallError("malformed response")
    return choices[0]


def parse_env_text(text):
    """KEY=VALUE lines. Spaces around '=' are ignored. Values are not logged."""
    values = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def load_api_key():
    """Environment variable first, then <repo>/.env. The key is never printed."""
    from_env = os.environ.get("GROQ_API_KEY", "").strip().strip('"').strip("'")
    if from_env:
        return from_env
    path = REPO_ROOT / ".env"
    if path.exists():
        found = parse_env_text(path.read_text(encoding="utf-8-sig")).get("GROQ_API_KEY", "")
        if found:
            return found
    raise MissingAPIKey("GROQ_API_KEY was not found in the environment or in .env")


def get_client():
    """One Groq client per process."""
    global _client
    if _client is None:
        _client = Groq(api_key=load_api_key(), timeout=60.0)
    return _client


def list_model_ids():
    """Model IDs the account can call right now."""
    page = get_client().models.list()
    return sorted(model.id for model in page.data)


def _visible_answer(message):
    """The sentence the user should read. Hidden reasoning traces are dropped."""
    text = getattr(message, "content", None) or ""
    if not isinstance(text, str):
        text = str(text)
    return _THINK.sub("", text).strip()


def _create(client, kwargs):
    """Call the chat endpoint. Older SDKs take reasoning_effort in extra_body."""
    try:
        return client.chat.completions.create(**kwargs)
    except TypeError:
        effort = kwargs.pop("reasoning_effort", None)
        if effort:
            kwargs["extra_body"] = {"reasoning_effort": effort}
        return client.chat.completions.create(**kwargs)


def _is_rate_limit(exc):
    return getattr(exc, "status_code", None) == 429 or exc.__class__.__name__ == "RateLimitError"


def complete(messages, model_id):
    """Send one prompt. Returns the answer, model id, latency and token counts.

    Raises MissingAPIKey if no key is configured, and LLMCallError if the call
    fails or the model returns an empty answer. The exception text is not meant
    to be shown to the user."""
    spec = BY_ID.get(model_id, {})
    kwargs = {
        "model": model_id,
        "messages": messages,
        "temperature": 0,
        # gpt-oss counts its reasoning trace against this budget, so it needs more room.
        "max_completion_tokens": 800 if spec.get("reasoning_effort") == "low" else 500,
    }
    if spec.get("reasoning_effort"):
        kwargs["reasoning_effort"] = spec["reasoning_effort"]

    try:
        client = get_client()
    except MissingAPIKey:
        raise
    except Exception as exc:
        raise LLMCallError("client setup failed") from exc
    started = time.perf_counter()
    try:
        response = _create(client, kwargs)
    except Exception as exc:
        if _is_rate_limit(exc):
            time.sleep(2)
            try:
                response = _create(client, dict(kwargs))
            except Exception as again:
                raise LLMCallError("rate limit") from again
        else:
            raise LLMCallError("call failed") from exc
    latency_ms = round((time.perf_counter() - started) * 1000, 1)

    choice = _first_choice(response)
    answer = _visible_answer(choice.message)
    # A too-small budget can be spent entirely on the hidden trace. One retry.
    if not answer and getattr(choice, "finish_reason", None) == "length":
        kwargs["max_completion_tokens"] = kwargs["max_completion_tokens"] * 2
        try:
            response = _create(client, dict(kwargs))
        except Exception as exc:
            raise LLMCallError("call failed") from exc
        latency_ms = round((time.perf_counter() - started) * 1000, 1)
        answer = _visible_answer(_first_choice(response).message)
    if not answer:
        raise LLMCallError("empty answer")

    usage = getattr(response, "usage", None)
    return {
        "answer": answer,
        "model_id": getattr(response, "model", None) or model_id,
        "latency_ms": latency_ms,
        "input_tokens": getattr(usage, "prompt_tokens", None),
        "output_tokens": getattr(usage, "completion_tokens", None),
    }
