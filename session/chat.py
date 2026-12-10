"""Session-local orchestration for one submitted chat message."""
from copy import deepcopy
from dataclasses import dataclass, field
import logging
import re
from uuid import uuid4

from llm.answer import answer_all, answer_turn
from preprocessing.entities import normalize
from preprocessing.intents import HEAD_TO_HEAD, INTENTS, OUT_OF_SCOPE, PODIUM_PREDICTION
from preprocessing.pipeline import _complete_race, analyze, check_required
from preprocessing.rule_classifier import FOLLOW_UP, _only_names
from retrieval.retriever import OUT_OF_SCOPE_MESSAGE

log = logging.getLogger(__name__)
UNSUPPORTED = re.compile(
    r"\b(?:sprint races?|sprint results?|weather|tyres?|tires?|practice sessions?|"
    r"championship standings table|car weight|lap times?|car specifications?)\b"
    r"|\b(?:won|win|winner|podium|results?)\b.{0,45}\b(?:the|a) sprint\b"
    r"|\b(?:car|cars)\b.{0,15}\bweigh\w*\b",
    re.I,
)


@dataclass
class Conversation:
    id: str = field(default_factory=lambda: uuid4().hex)
    history: list = field(default_factory=list)
    slots: dict = field(default_factory=dict)
    previous: dict | None = None
    pending: dict | None = None


def merge_slots(base, fresh):
    slots = {**base, **fresh}
    if "range" in fresh:
        for key in ("season", "race"):
            if key not in fresh:
                slots.pop(key, None)
    if "season" in fresh:
        slots.pop("range", None)
        if slots.get("race", {}).get("year") != fresh["season"]:
            if "race" not in fresh and "grand_prix" not in fresh and base.get("race"):
                slots["grand_prix"] = [base["race"]["name"]]
            slots.pop("race", None)
    if ("grand_prix" in fresh or "circuit" in fresh) and "race" not in fresh:
        slots.pop("race", None)
        if "grand_prix" not in fresh:
            slots.pop("grand_prix", None)
    if "race" in fresh:
        slots.pop("grand_prix", None)
        slots["season"] = fresh["race"]["year"]
        slots.pop("range", None)
        if "circuit" not in fresh:
            slots.pop("circuit", None)
    if {"race", "grand_prix", "season", "driver"} & fresh.keys():
        for key in ("grid", "qualifying"):
            if key not in fresh:
                slots.pop(key, None)
    return slots


def _candidate(entities, candidates, message, slot):
    ids = {v["id"] for v in entities["drivers"]} if slot.startswith("driver") else set()
    if entities.get(slot):
        ids.add(entities[slot]["id"])
    words = normalize(message).split()
    hits = [c for c in candidates if c["id"] in ids or (
        words and all(word in normalize(c["name"]).split() for word in words))]
    return hits[0] if len(hits) == 1 else None


def _resume(pending, analysis, message):
    """Apply a slot-only reply to the original question when it resolves a pending slot."""
    entities = analysis["entities"]
    slots = dict(pending["slots"])
    original_entities = deepcopy(pending["entities"])
    missing = pending["missing"]
    slot = missing[0]
    ambiguity = original_entities["ambiguous"].get("driver" if slot == "driver2" else slot, [])
    candidates = ambiguity[0]["candidates"] if ambiguity else []
    if not candidates and slot == "constructor":
        candidates = next((i["suggestions"] for i in original_entities["issues"]
                           if i["type"] == "lineage"), [])
    chosen = _candidate(entities, candidates, message, slot)
    fresh = dict(analysis["slots"])
    rule = analysis["classifier"].get("rules", analysis["classifier"])
    if rule.get("evidence") or not chosen and not _only_names(normalize(message), entities):
        return None
    if slot == "driver2" and "driver" in fresh and "driver2" not in fresh and "driver" in slots:
        fresh["driver2"] = fresh.pop("driver")
        if fresh["driver2"]["id"] == slots["driver"]["id"]:
            return None
    relevant = set(missing)
    if "race" in relevant:
        relevant.update(("grand_prix", "season", "circuit"))
    if "two_seasons" in relevant:
        relevant.update(("season", "range"))
        if "season" in fresh and "season" in slots and fresh["season"] != slots["season"]:
            a, b = sorted((slots["season"], fresh.pop("season")))
            fresh["range"] = {"start": a, "end": b}
    if "driver2" in relevant and "driver" not in slots:
        relevant.add("driver")
    if chosen:
        fresh[slot] = chosen
        if ambiguity:
            ambiguity.pop(0)
    elif candidates:
        return None
    fresh = {k: v for k, v in fresh.items() if k in relevant}
    if not fresh:
        return None
    original_entities["issues"] = [
        i for i in original_entities["issues"]
        if not (i["type"] == "no_race" and "race" in relevant
                or i["type"] == "lineage" and "constructor" in fresh)
    ] + entities["issues"]
    return merge_slots(slots, fresh), original_entities


def submit(state, message, model_ids, get_retriever, analyze_message=analyze, compare=answer_all):
    """Process one message. Rendering uses only the returned snapshot."""
    before = deepcopy(state.slots)
    turn = dict(turn_id=uuid4().hex, session_id=state.id, user_message=message,
                question=message, intent=None, metric=None, entities=None,
                effective_entities=None, cache_before=before, cache_after=None,
                pending_before=deepcopy(state.pending),
                template=None, cypher=None, parameters=None, retrieved_results=None,
                trace=None, responses=[], status="error", prediction=None)
    try:
        _route_turn(turn, state, message, model_ids, get_retriever, analyze_message, compare)
    except Exception as exc:
        log.warning("Chat turn failed (%s)", type(exc).__name__)
        turn["responses"] = [{"answer": "The question could not be processed. Please try again."}]
    turn["cache_after"] = deepcopy(state.slots)
    turn["pending_after"] = deepcopy(state.pending)
    for key in ("prompt", "answer", "model_id", "latency_ms", "input_tokens", "output_tokens"):
        values = [response.get(key) for response in turn["responses"]]
        turn[key] = values[0] if len(values) == 1 else values or None
    state.history.append(deepcopy(turn))
    return turn


def _route_turn(turn, state, message, model_ids, get_retriever, analyze_message, compare):
    cached = state.pending["slots"] if state.pending else state.slots
    window = cached.get("range")
    if window:
        years = (window["start"], window["end"])
    elif cached.get("season"):
        years = (cached["season"], cached["season"])
    else:
        years = None
    follow_up_cue = FOLLOW_UP.search(normalize(message))
    short_reply = len(message.split()) <= 2 and re.fullmatch(r"[\w .’'-]+[?.]?", message)
    concise = follow_up_cue or short_reply
    analysis = analyze_message(message, previous=state.previous, context_years=years if concise else None)
    entities = analysis["entities"]
    turn.update(detected_intent=analysis["intent"], detected_metric=analysis["metric"])
    rule = analysis["classifier"].get("rules", analysis["classifier"])
    explicit_refusal = UNSUPPORTED.search(message) or any(e[0] == OUT_OF_SCOPE for e in rule.get("evidence", []))
    if explicit_refusal:
        analysis.update(intent=OUT_OF_SCOPE, metric=None, low_confidence=False)
    elif analysis["intent"] == OUT_OF_SCOPE and rule["intent"] not in (None, OUT_OF_SCOPE):
        analysis.update(intent=rule["intent"], metric=rule["metric"], low_confidence=False,
                        follow_up=rule["follow_up"])
    turn.update(intent=analysis["intent"], metric=analysis["metric"], entities=entities)
    if explicit_refusal:
        turn.update(status="refusal", responses=[{"answer": OUT_OF_SCOPE_MESSAGE}])
        return
    if entities["out_of_range_years"]:
        check = check_required(analysis["intent"], analysis["metric"], {}, entities)
        turn.update(status="refusal", responses=[{"answer": check["clarification"]}])
        return

    pending = state.pending
    resumed = _resume(pending, analysis, message) if pending else None
    if resumed:
        slots, requirements_entities = resumed
        analysis.update(pending["route"], follow_up=True, low_confidence=False)
        turn["question"] = pending["question"]
    else:
        if analysis["intent"] == OUT_OF_SCOPE and not analysis["low_confidence"]:
            turn.update(status="refusal", responses=[{"answer": OUT_OF_SCOPE_MESSAGE}])
            return
        if analysis["low_confidence"] or analysis["intent"] not in INTENTS:
            turn.update(status="uncertain", responses=[{"answer": "Could you rephrase your question?"}])
            return
        pronouns = entities["pronouns"]
        if (pronouns or follow_up_cue) and rule["intent"] not in (None, OUT_OF_SCOPE) and not rule["follow_up"]:
            analysis.update(intent=rule["intent"], metric=rule["metric"])
        carry = analysis["follow_up"] or bool(pronouns or follow_up_cue)
        if carry and state.previous:
            analysis["follow_up"] = True
        base = state.slots if carry else {}
        base = {k: v for k, v in base.items() if k not in entities["ambiguous"]}
        slots = merge_slots(base, analysis["slots"])
        requirements_entities = entities
        if pending and not rule.get("evidence") and _only_names(normalize(message), entities):
            turn.update(status="clarification", responses=[{"answer": pending["clarification"]}])
            return

    intent, metric = analysis["intent"], analysis["metric"]
    if intent == HEAD_TO_HEAD and slots.get("driver") and slots.get("driver2"):
        if slots["driver"]["id"] == slots["driver2"]["id"]:
            slots.pop("driver2")
    turn.update(intent=intent, metric=metric, effective_entities=deepcopy(slots))
    check = check_required(intent, metric, slots, requirements_entities)
    if not check["ok"]:
        missing = list(check["missing"])
        if intent == HEAD_TO_HEAD and missing == ["driver"] and requirements_entities["ambiguous"].get("driver"):
            if "driver" in slots:
                ambiguous_name = requirements_entities["ambiguous"]["driver"][0]["text"]
                known_name = slots["driver"].get("text", slots["driver"]["name"])
                question = normalize(turn["question"])
                if question.find(normalize(known_name)) < question.find(normalize(ambiguous_name)):
                    missing = ["driver2"]
                elif "driver2" not in slots:
                    slots["driver2"] = slots.pop("driver")
        state.pending = dict(question=turn["question"], route={"intent": intent, "metric": metric},
                             slots=slots, entities=requirements_entities, missing=missing,
                             clarification=check["clarification"])
        if not check["missing"]:
            state.pending = None
        turn.update(status="clarification", responses=[{"answer": check["clarification"]}])
        return

    if "raceId" in check["params"] and "race" not in slots:
        _complete_race(slots)
    state.pending = None
    state.slots = deepcopy(slots)
    state.previous = {"intent": intent, "metric": metric}
    turn["effective_entities"] = deepcopy(slots)
    if intent == PODIUM_PREDICTION:
        turn.update(status="prediction", prediction=deepcopy(slots),
                    responses=[{"answer": "Opened Podium Prediction with the matching pre-race inputs."}])
        return

    try:
        result = get_retriever().retrieve(intent, check["metrics"], check["params"])
    except Exception as exc:
        log.warning("Graph retrieval failed (%s)", type(exc).__name__)
        turn.update(status="database_error", responses=[{"answer": "The knowledge graph could not be queried."}])
        return
    blocks = result["blocks"]
    turn.update(trace=deepcopy(blocks), template=[b["template"] for b in blocks],
                cypher=[b["cypher"] for b in blocks], parameters=[b["params"] for b in blocks],
                retrieved_results=[b.get("raw_rows", b["rows"]) for b in blocks])
    if result["empty"] or not blocks:
        answer = answer_turn(turn["question"], analysis, check, result)["answer"]
        turn.update(status="empty", responses=[{"answer": f"The knowledge graph has no data for that question. {answer}"}])
        return
    responses = compare(turn["question"], analysis, check, result, slots,
                        model_ids=model_ids, few_shot=True, prompt_version="improved")
    turn.update(status="answered", responses=[
        {**response, "requested_model_id": model_id,
         "token_count_source": "provider" if any(response.get(k) is not None
                                                  for k in ("input_tokens", "output_tokens")) else None}
        for model_id, response in zip(model_ids, responses, strict=True)
    ])

