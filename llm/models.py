"""
The three Groq chat models used for the comparison.

They were chosen from the live list returned by
GET https://api.groq.com/openai/v1/models on 8 December 2026 for this API key.
Speech models (whisper, orpheus), prompt-guard classifiers, and the safety
filter openai/gpt-oss-safeguard-20b were left out. The three below are chat
models from different families and different sizes.

`ask.py` checks this list against the account again at start-up.

Owner: Member 3 - LLM layer
"""

MODELS = [
    {
        "id": "openai/gpt-oss-120b",
        "family": "OpenAI gpt-oss",
        "size": "120B",
        "context": 131072,
        # This model spends some tokens on a hidden reasoning trace.
        # reasoning_effort "low" keeps that trace short so the answer is returned.
        "reasoning_effort": "low",
    },
    {
        "id": "qwen/qwen3.8-27b",
        "family": "Qwen",
        "size": "27B",
        "context": 131072,
        # Default reasoning is "medium". "none" keeps the answer on the rows.
        "reasoning_effort": "none",
    },
    {
        "id": "allam-2-7b",
        "family": "ALLaM",
        "size": "7B",
        "context": 4096,
        "reasoning_effort": None,
    },
]

BY_ID = {model["id"]: model for model in MODELS}
MODEL_IDS = [model["id"] for model in MODELS]
