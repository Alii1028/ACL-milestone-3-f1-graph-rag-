"""
Podium prediction (Milestone 3, section 4): the saved Milestone 1 model, its input form and its
explanation. Owner: Member 2.

App entry points:
    form = prefill(driver_id, race_id, slots)                       # chat -> pre-filled form
    out = predict_and_explain(form["values"], form["meta"], retriever, generate)
"""

from .explain import API_ERROR, build_context, causal_flags, explain, fidelity
from .features import FEATURE_SPECS, FEATURES, LABELS, defaults, prefill, validate
from .model import PodiumModel, get_model, top_contributions, waterfall_figure


def predict_and_explain(values, meta=None, retriever=None, generate=None, few_shot=False):
    """Validate, score, explain. Returns {"ok", "errors"} on invalid input (no probability), else
    {"ok", "prediction", "explanation", "context", "actual"}."""
    meta = meta or {}
    model = get_model()
    prediction = model.predict(values)
    if not prediction["ok"]:
        return prediction
    ctx = build_context(prediction, meta, retriever)
    expl = explain(prediction, ctx, generate=generate, global_importance=model.global_importance,
                   few_shot=few_shot)
    actual = None
    if retriever is not None and meta.get("driverId") and meta.get("raceId"):
        block = retriever.run_named("actual_result", {"driverId": meta["driverId"], "raceId": meta["raceId"]})
        actual = None if block["empty"] else block["rows"][0]
    return {"ok": True, "prediction": prediction, "explanation": expl, "context": ctx, "actual": actual}
