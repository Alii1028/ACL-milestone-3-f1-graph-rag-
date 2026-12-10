"""Validate and score a single editable Milestone 1 feature row."""
import logging
import math
from functools import lru_cache
from pathlib import Path

import pandas as pd

from llm.client import complete
from prediction.explain import build_context, explain
from prediction.features import FEATURES, FEATURE_SPECS, prefill, validate
from prediction.model import get_model
from preprocessing.gazetteer import load_gazetteer

log = logging.getLogger(__name__)


def validate_features(values):
    if set(values) != set(FEATURES):
        missing = sorted(set(FEATURES) - values.keys())
        extra = sorted(values.keys() - set(FEATURES))
        return [f"Feature names do not match Milestone 1. Missing {missing}. Extra {extra}."]
    errors = []
    for name in FEATURES:
        value = values[name]
        if value is None or value == "":
            continue
        try:
            if not math.isfinite(float(value)):
                errors.append(f"{FEATURE_SPECS[name].label} must be finite.")
        except (ValueError, TypeError, OverflowError):
            errors.append(f"{FEATURE_SPECS[name].label} must be a number.")
    if errors:
        return errors
    errors = validate(values)
    if not errors and float(values["has_q_time"]) == 0 and values["q_gap_pct"] not in (None, ""):
        errors.append("Leave qualifying gap blank when there is no qualifying lap time.")
    return errors


@lru_cache(maxsize=1)
def _race_finishes():
    data = Path(__file__).resolve().parents[1] / "data"
    finishes = pd.read_csv(data / "results.csv", usecols=["driverId", "raceId", "positionText", "statusId"],
                           dtype={"positionText": str})
    statuses = pd.read_csv(data / "status.csv", index_col="statusId")["status"]
    display = finishes["positionText"].map(
        lambda value: f"P{value}" if isinstance(value, str) and value.isdecimal() else None)
    return display.fillna(finishes["statusId"].map(statuses)).set_axis(
        pd.MultiIndex.from_frame(finishes[["driverId", "raceId"]]))


def prepare_prediction(slots):
    driver, race = slots["driver"], slots["race"]
    prepared = prefill(driver["id"], race["id"], slots)
    prepared["names"] = {"driver": driver["name"], "race": f"{race['year']} {race['name']}"}
    if not prepared["meta"]["date"]:
        race_data = load_gazetteer()["races"].get(race["id"])
        if race_data:
            prepared["meta"].update(date=race_data["date"], circuitId=race_data["circuitId"],
                                    year=race_data["year"])
    prepared["finish"] = None
    try:
        result = _race_finishes().get((driver["id"], race["id"]))
        if isinstance(result, str) and result:
            prepared["finish"] = result
    except (OSError, ValueError) as exc:
        log.warning("Could not load actual finishes (%s)", type(exc).__name__)
    return prepared


def score(values, prepared, model_id, get_retriever, load_model=get_model, generate=complete):
    errors = validate_features(values)
    if errors:
        return {"status": "invalid", "errors": errors}
    ordered = {name: values[name] for name in FEATURES}
    try:
        model = load_model()
        prediction = model.predict(ordered)
    except Exception as exc:
        log.warning("Prediction failed (%s)", type(exc).__name__)
        return {"status": "prediction_error", "errors": [
            "The saved podium model or its local explanation could not run. Check the model artifacts and dependencies."
        ]}
    if not prediction["ok"]:
        return {"status": "invalid", "errors": prediction["errors"]}

    meta = {k: v for k, v in prepared["meta"].items() if k != "actual_podium"}
    names = prepared["names"]
    context = build_context(prediction, meta, names=names)
    graph_available = None
    if meta.get("date") and meta.get("driverId") and meta.get("circuitId"):
        try:
            context = build_context(prediction, meta, get_retriever(), names=names)
            graph_available = True
        except Exception as exc:
            graph_available = False
            log.warning("Pre-race graph facts unavailable (%s)", type(exc).__name__)
    response = {}

    def call(messages):
        response.update(generate(messages, model_id))
        return response

    explanation = explain(prediction, context, generate=call, global_importance=model.global_importance,
                          few_shot=True)
    return {"status": "predicted", "prediction": prediction, "explanation": explanation,
            "facts": context["facts"], "graph_available": graph_available,
            "response": {**response, "model_id": response.get("model_id") or model_id,
                         "requested_model_id": model_id,
                         "latency_ms": response.get("latency_ms"),
                         "input_tokens": response.get("input_tokens"),
                         "output_tokens": response.get("output_tokens"),
                         "token_count_source": "provider" if any(response.get(k) is not None
                                                                  for k in ("input_tokens", "output_tokens"))
                         else None}}


def prediction_event(result, values):
    event = {"status": result["status"], "features": values,
             **{k: result[k] for k in ("errors", "facts", "graph_available") if k in result}}
    if result["status"] == "predicted":
        event["prediction"] = {k: v for k, v in result["prediction"].items() if k != "explanation"}
        event["explanation"] = {**result["response"], **result["explanation"]}
    return event
