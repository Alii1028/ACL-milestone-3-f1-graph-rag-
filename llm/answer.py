"""
Turn a user question plus retrieved rows into an answer.

Special cases never call the model:
- a clarification from preprocessing is shown unchanged
- a low-confidence message asks the user to rephrase
- an out-of-scope question uses the retrieval refusal
- an empty result uses the retrieval no-data sentence
- a podium-prediction question is routed to the prediction view

If the Groq call fails, the reply is a direct reading of the rows
(retrieval.describe) and the only error text is "API connection error".

Owner: Member 3 - LLM layer
"""

from time import perf_counter

from retrieval.retriever import OUT_OF_SCOPE_MESSAGE, PREDICTION_MESSAGE, describe

from .client import API_ERROR, LLMCallError, MissingAPIKey, complete
from .models import MODEL_IDS
from .prompts import build_messages

REPHRASE = "Could you rephrase your question?"


def _blank(question, intent, metric, follow_up):
    return {
        "question": question,
        "intent": intent,
        "metric": metric,
        "follow_up": follow_up,
        "answer": None,
        "model_id": None,
        "prompt": None,
        "prompting": None,
        "latency_ms": None,
        "input_tokens": None,
        "output_tokens": None,
        "source": None,
        "error": None,
    }


def _direct(base, answer, source):
    base["answer"] = answer
    base["source"] = source
    return base


def answer_turn(question, analysis, check, retrieval=None, slots=None, model_id=None,
               few_shot=False, prompt_version="baseline"):
    """One model, or no model when the turn is a special case.

    analysis: the dict from preprocessing.pipeline.analyze
    check: the dict from preprocessing.pipeline.check_required
    retrieval: the dict from retrieval.Retriever.retrieve, or None
    slots: merged session slots (resolved names, including follow-ups)
    """
    analysis = analysis or {}
    check = check or {}
    intent = analysis.get("intent")
    metric = analysis.get("metric")
    follow_up = bool(analysis.get("follow_up"))
    base = _blank(question, intent, metric, follow_up)

    if analysis.get("low_confidence"):
        return _direct(base, REPHRASE, "clarification")
    if not check.get("ok"):
        return _direct(base, check.get("clarification") or REPHRASE, "clarification")
    if intent == "out_of_scope" or (retrieval or {}).get("refused"):
        message = (retrieval or {}).get("message") or OUT_OF_SCOPE_MESSAGE
        return _direct(base, message, "refusal")
    if intent == "podium_prediction":
        message = (retrieval or {}).get("message") or PREDICTION_MESSAGE
        return _direct(base, message, "prediction")
    if not retrieval or retrieval.get("empty") or not retrieval.get("blocks"):
        message = (retrieval or {}).get("message") or "The knowledge graph has no data for that question."
        return _direct(base, message, "empty")

    messages = build_messages(
        question, intent, metric, retrieval,
        slots=slots, entities=analysis.get("entities"),
        follow_up=follow_up, few_shot=few_shot, prompt_version=prompt_version,
    )
    model_id = model_id or MODEL_IDS[0]
    prompting = "few-shot" if few_shot else "zero-shot"
    base["model_id"] = model_id
    base["prompt"] = messages
    base["prompting"] = prompting
    started = perf_counter()
    try:
        done = complete(messages, model_id)
    except (LLMCallError, MissingAPIKey) as exc:
        if isinstance(exc, LLMCallError):
            base["latency_ms"] = round((perf_counter() - started) * 1000, 1)
        base["answer"] = describe(retrieval)
        base["source"] = "fallback"
        base["error"] = API_ERROR
        return base

    base["answer"] = done["answer"]
    base["model_id"] = done["model_id"]
    base["latency_ms"] = done["latency_ms"]
    base["input_tokens"] = done["input_tokens"]
    base["output_tokens"] = done["output_tokens"]
    base["source"] = "llm"
    return base


def answer_all(question, analysis, check, retrieval=None, slots=None, few_shot=False,
              model_ids=None, prompt_version="baseline"):
    """The same prompt and the same rows, once per model.

    Clarifications, refusals and empty results are not sent to any model,
    so this returns a single result for those turns."""
    model_ids = list(model_ids or MODEL_IDS)
    first = answer_turn(question, analysis, check, retrieval, slots, model_ids[0], few_shot, prompt_version)
    if first["source"] not in ("llm", "fallback"):
        return [first]
    results = [first]
    for model_id in model_ids[1:]:
        results.append(answer_turn(question, analysis, check, retrieval, slots, model_id, few_shot, prompt_version))
    return results
