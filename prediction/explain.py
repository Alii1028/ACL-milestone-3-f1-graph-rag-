"""
Podium-prediction explainer (Milestone 3, section 4.c).

The explanation prompt receives:
  * the 19 feature values of the scored row,
  * the strongest positive and negative local SHAP contributions,
  * the global SHAP importance found in Milestone 1,
  * pre-race facts from the knowledge graph (driver at this circuit, team reliability, recent
    results, season so far), all restricted to races dated strictly before the scored race.
The actual result of the race is never put in the prompt.

    ctx = build_context(prediction, prefill_meta, retriever)    # facts + names
    out = explain(prediction, ctx, generate=llm_call)           # llm_call(messages) -> str
    out["text"], out["source"] ("llm" or "fallback"), out["error"], out["messages"]

`generate` is the LLM client of the llm/ package (Member 3). If it is missing or fails, the
explanation falls back to a fixed wording built from the same numbers, and a failed call is
reported only as "API connection error".

Owner: Member 2 - Graph retrieval / prediction
"""

import json

from .features import FEATURE_SPECS, LABELS
from .model import top_contributions

API_ERROR = "API connection error"

PERSONA = (
    "You are a Formula 1 data analyst who explains a statistical model's podium prediction to ordinary "
    "fans. You are careful and honest: you only use the numbers and facts you are given, and you never "
    "say that a feature causes a result."
)

TASK = """Write a short explanation (at most 150 words) of the prediction above for a non-technical Formula 1 fan.
Rules:
1. Start with the predicted podium probability and the predicted class, quoting the numbers exactly.
2. Name the inputs that pushed the probability UP and the ones that pushed it DOWN, and say roughly by how much,
   using the percentage-point values given. Use the plain-language input names, not the code names.
3. Describe contributions as what the model relies on ("the model leans on...", "this is associated with a
   higher estimate"). Never say an input causes, leads to, guarantees or makes a podium happen.
4. You may add at most two supporting facts from the knowledge-graph facts, and only if they are listed there.
   They describe races before this one; say so.
5. Do not invent any input, value, race, name or number that is not in the context. If a fact section says
   there is no data, do not mention it.
6. Do not mention the actual race result; it is not given to you."""

FEW_SHOT_EXAMPLE = """Example of the expected style (for a different driver and race; do not copy its numbers):
"The model gives this driver a 42.0% chance of a podium, above its 19% threshold, so it predicts a podium.
The biggest upward push comes from his starting grid position (P3, about +18 percentage points), followed by
his recent podium rate (+6 points). His team's recent average finish pulls the estimate down (about -4 points).
Before this race he had finished on the podium twice in five starts at this circuit. These are the signals
the model relies on; they do not decide the race.\""""


def _fmt_value(feature, value):
    spec = FEATURE_SPECS[feature]
    if value is None:
        return "not available"
    if spec.kind == "flag":
        return "yes" if value >= 0.5 else "no"
    if spec.kind == "int":
        return str(int(value))
    if spec.unit == "share":
        return f"{value:.2f}"
    if spec.unit == "%":
        return f"{value:.2f}%"
    return f"{value:g}"


def _pp(contribution):
    return f"{contribution * 100:+.1f} percentage points"


# --------------------------------------------------------------------------------------
# context
# --------------------------------------------------------------------------------------
def build_context(prediction, meta, retriever=None, names=None):
    """Collect everything the prompt may use. meta comes from features.prefill() (ids, date)."""
    names = dict(names or {})
    if not names:
        try:
            from preprocessing.gazetteer import load_gazetteer
            g = load_gazetteer()
            if meta.get("driverId") in g["drivers"]:
                names["driver"] = g["drivers"][meta["driverId"]]["name"]
            if meta.get("raceId") in g["races"]:
                race = g["races"][meta["raceId"]]
                names["race"] = f"{race['year']} {race['name']}"
            if meta.get("constructorId") in g["constructors"]:
                names["constructor"] = g["constructors"][meta["constructorId"]]["name"]
        except Exception:
            pass
    facts = []
    if retriever is not None and meta.get("date"):
        params = {"driverId": meta.get("driverId"), "constructorId": meta.get("constructorId"),
                  "circuitId": meta.get("circuitId"), "year": meta.get("year"), "before_date": meta["date"]}
        wanted = ["driver_at_circuit", "driver_recent_results", "driver_season_so_far"]
        if meta.get("constructorId"):
            wanted.insert(1, "constructor_reliability")
        if meta.get("driverId") and meta.get("circuitId"):
            facts = retriever.prerace_facts(params, wanted)
    pos, neg = top_contributions(prediction["contributions"])
    return {"names": names, "meta": meta, "facts": facts, "positive": pos, "negative": neg}


def _facts_text(facts):
    lines = []
    for block in facts:
        lines.append(f"- {block['description']}" + (f" (scope: {block['scope']})" if block.get("scope") else ""))
        if block["empty"]:
            lines.append(f"    no data: {block['message']}")
        else:
            for row in block["rows"]:
                lines.append("    " + json.dumps(row, ensure_ascii=False))
    return "\n".join(lines) if lines else "- none retrieved"


def build_messages(prediction, ctx, global_importance=None, few_shot=False):
    """Persona / Context / Task prompt as chat messages."""
    names, meta = ctx["names"], ctx["meta"]
    values = "\n".join(f"- {c['label']}: {_fmt_value(c['feature'], c['value'])}"
                       for c in sorted(prediction["contributions"], key=lambda c: list(LABELS).index(c["feature"])))
    up = "\n".join(f"- {c['label']} = {_fmt_value(c['feature'], c['value'])}: {_pp(c['contribution'])}"
                   for c in ctx["positive"]) or "- none"
    down = "\n".join(f"- {c['label']} = {_fmt_value(c['feature'], c['value'])}: {_pp(c['contribution'])}"
                     for c in ctx["negative"]) or "- none"
    glob = ""
    if global_importance is not None:
        top = global_importance.head(5)
        glob = "\n".join(f"- {LABELS.get(f, f)} (mean |SHAP| {v:.3f})"
                         for f, v in zip(top["Feature"], top["Mean absolute SHAP value"]))
    context = f"""CONTEXT
Driver: {names.get('driver', meta.get('driverId'))}
Race: {names.get('race', meta.get('raceId'))} (date {meta.get('date')})
Team: {names.get('constructor', 'unknown')}
Model: Milestone 1 {prediction['model']}, trained on 2003-2019 races.
Average model estimate over typical drivers (SHAP base value): {prediction['base_value'] * 100:.1f}%
Predicted podium probability: {prediction['probability'] * 100:.1f}%
Decision threshold: {prediction['threshold'] * 100:.0f}% -> predicted class: {prediction['predicted_class']}

Input values for this driver and race:
{values}

Inputs that pushed the probability UP the most (local SHAP contributions):
{up}

Inputs that pushed the probability DOWN the most:
{down}

What the model relies on most across many races (Milestone 1 global SHAP importance):
{glob or '- not available'}

Knowledge-graph facts from races BEFORE this one:
{_facts_text(ctx['facts'])}"""
    user = context + "\n\nTASK\n" + TASK
    if few_shot:
        user += "\n\n" + FEW_SHOT_EXAMPLE
    for w in prediction.get("warnings", []):
        user += f"\n\nWarning to mention briefly: {w}"
    return [{"role": "system", "content": PERSONA}, {"role": "user", "content": user}]


# --------------------------------------------------------------------------------------
# fixed wording (no LLM)
# --------------------------------------------------------------------------------------
def fallback_text(prediction, ctx):
    name = ctx["names"].get("driver", "This driver")
    race = ctx["names"].get("race", "this race")
    above = "above" if prediction["predicted_podium"] else "below"
    parts = [f"The model gives {name} a {prediction['probability'] * 100:.1f}% chance of a podium at the {race}, "
             f"{above} its {prediction['threshold'] * 100:.0f}% threshold, so it predicts "
             f"{'a podium' if prediction['predicted_podium'] else 'no podium'}."]
    if ctx["positive"]:
        parts.append("Pushing the estimate up: " + "; ".join(
            f"{c['label']} ({_fmt_value(c['feature'], c['value'])}, {_pp(c['contribution'])})" for c in ctx["positive"]) + ".")
    if ctx["negative"]:
        parts.append("Pulling it down: " + "; ".join(
            f"{c['label']} ({_fmt_value(c['feature'], c['value'])}, {_pp(c['contribution'])})" for c in ctx["negative"]) + ".")
    parts.append("These are the signals the model relies on; they do not decide the race.")
    return " ".join(parts)


def explain(prediction, ctx, generate=None, global_importance=None, few_shot=False):
    """Ask the LLM for the explanation; fall back to the fixed wording if there is no client or it fails."""
    messages = build_messages(prediction, ctx, global_importance, few_shot)
    result = {"messages": messages, "fallback": fallback_text(prediction, ctx), "error": None}
    if generate is None:
        return {**result, "text": result["fallback"], "source": "fallback"}
    try:
        text = generate(messages)
        if isinstance(text, dict):
            text = text.get("text") or text.get("answer")
        if not text or not str(text).strip():
            raise ValueError("empty response")
        return {**result, "text": str(text).strip(), "source": "llm"}
    except Exception:
        return {**result, "text": result["fallback"], "source": "fallback", "error": API_ERROR}


CAUSAL_WORDS = ("because", "caused", "causes", "cause ", "leads to", "led to", "results in", "resulted in",
                "guarantee", "makes him", "made him", "due to", "thanks to")


def causal_flags(text):
    """Causal phrases found in an explanation (for the evaluation sheet)."""
    low = text.lower()
    return [w.strip() for w in CAUSAL_WORDS if w in low]


# words that count as naming a feature (the LLM paraphrases the labels)
FEATURE_KEYWORDS = {
    "grid_model": ["grid", "starting position", "start from p", "starts from p", "pole"],
    "pit_lane_start": ["pit lane", "pit-lane"],
    "q_gap_pct": ["gap to pole", "qualifying gap", "qualifying pace", "off pole", "lap time"],
    "has_q_time": ["qualifying lap time", "lap time"],
    "has_quali": ["took part in qualifying", "qualifying result"],
    "grid_vs_quali_delta": ["penalty", "grid minus qualifying", "grid vs qualifying", "qualified"],
    "drv_pts_before": ["points before", "championship points", "points so far", "points tally"],
    "drv_wins_before": ["wins this season", "wins so far", "season wins", "driver's wins", "his wins"],
    "has_prev_driver_standing": ["standings", "first race of the season", "season opener"],
    "con_wins_before": ["team's wins", "team wins", "constructor wins", "team has won"],
    "has_prev_constructor_standing": ["team already in", "constructor standings", "team standings",
                                      "first race of the season", "season opener"],
    "drv_podium_rate_last5": ["podium rate", "recent podium", "podiums in his last", "last five starts",
                              "last 5 starts"],
    "drv_avg_finish_last5": ["average finish", "recent finishes", "average finishing"],
    "drv_no_history": ["first start", "debut"],
    "con_podium_rate_last5": ["team's podium rate", "team podium rate", "team's recent podium"],
    "con_avg_finish_last5": ["team's average finish", "team's recent average", "team average finish"],
    "con_no_history": ["team's first race", "new team"],
    "con_mech_dnf_rate_last10": ["mechanical", "reliability", "breakdown"],
    "drv_finish_rate_last10": ["finishing rate", "finished", "finish rate"],
}


def names_feature(text, feature):
    low = text.lower()
    return LABELS[feature].lower() in low or any(k in low for k in FEATURE_KEYWORDS.get(feature, []))


def fidelity(text, prediction, k=3):
    """Explanation fidelity: share of the top-k local contributions (by absolute size) that the
    explanation names."""
    ranked = sorted(prediction["contributions"], key=lambda c: abs(c["contribution"]), reverse=True)[:k]
    hits = [c for c in ranked if names_feature(text, c["feature"])]
    return len(hits) / max(1, len(ranked))
