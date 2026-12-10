"""Append one JSON record per submitted chat turn or prediction."""
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

import numpy as np

from llm.client import MissingAPIKey, load_api_key
from retrieval.retriever import read_config, RetrievalError

DEFAULT_LOG = Path(__file__).resolve().parent / "turns.jsonl"
_LOCK = Lock()


def _safe(value, secrets):
    if isinstance(value, str):
        for secret in secrets:
            value = value.replace(secret, "[redacted]")
        return value
    if isinstance(value, dict):
        return {_safe(str(k), secrets): _safe(v, secrets) for k, v in value.items()
                if str(k).lower() not in {"authorization", "password", "api_key", "groq_api_key"}}
    if isinstance(value, (list, tuple, set)):
        return [_safe(v, secrets) for v in value]
    if isinstance(value, np.ndarray):
        return _safe(value.tolist(), secrets)
    if isinstance(value, np.generic):
        return _safe(value.item(), secrets)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if value is None or isinstance(value, (int, float, bool)):
        return value
    if hasattr(value, "iso_format"):
        return value.iso_format()
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return _safe(str(value), secrets)


def append_turn(turn, path=None):
    path = Path(path or os.environ.get("F1_TURN_LOG") or DEFAULT_LOG)
    secrets = set()
    try:
        secrets.add(load_api_key())
    except (MissingAPIKey, OSError, UnicodeError):
        pass
    try:
        secrets.add(read_config()["PASSWORD"])
    except (RetrievalError, OSError, UnicodeError):
        pass
    record = {"timestamp": datetime.now(timezone.utc).isoformat(), **turn}
    line = json.dumps(_safe(record, sorted(filter(None, secrets), key=len, reverse=True)),
                      ensure_ascii=False, allow_nan=False)
    with _LOCK, path.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")
