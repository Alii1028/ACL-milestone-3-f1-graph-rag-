"""
Entry points used by the session layer.

    to_slots(entities)                        -> the slots one message names (for the cache)
    check_required(intent, metric, slots, entities)
                                              -> after the cache is merged: missing or ambiguous
                                                 slots, a clarification question, Cypher params,
                                                 and the metrics to run ("summary" -> every
                                                 metric whose slots are present)

    analyze(message, ...)                     -> intent + metric + entities + slots in one call

Owner: Member 1 - Intent classification and entity extraction
"""

from .entities import _gaz, _gp_races, extract_entities
from .intents import INTENTS


def analyze(message, context_years=None, context_ids=None, previous=None, method="embedding"):
    """One call for the session layer.

    context_years / context_ids: from the session cache (see extract_entities).
    previous: {"intent", "metric"} of the last answered turn, for follow-ups.
    method: "embedding" (deployed) or "rules" (baseline).
    The caller merges "slots" into the cache (replacing only "named_slots"),
    then calls check_required(intent, metric, merged_slots, entities)."""
    entities = extract_entities(message, context_years, context_ids)
    if method == "rules":
        from .rule_classifier import classify_rules
        result = classify_rules(message, entities, previous)
    else:
        from .embedding_classifier import classify_embedding
        result = classify_embedding(message, entities, previous)
    return {"intent": result["intent"], "metric": result["metric"],
            "follow_up": result["follow_up"], "low_confidence": result.get("low_confidence", False),
            "entities": entities, "slots": to_slots(entities),
            "named_slots": entities["named_slots"], "classifier": result}


def to_slots(entities):
    """Flatten extract_entities() output into cache slots. Only resolved values go in."""
    slots = {}
    drivers = entities["drivers"]
    if drivers:
        slots["driver"] = drivers[0]
    if len(drivers) > 1:
        slots["driver2"] = drivers[1]
    for key in ("constructor", "circuit", "race"):
        if entities[key]:
            slots[key] = entities[key]
    if entities["grand_prix"] and not entities["race"]:
        slots["grand_prix"] = entities["grand_prix"]
    if entities["season"] is not None:
        slots["season"] = entities["season"]
    if entities["range"]:
        slots["range"] = entities["range"]
    for key in ("grid", "qualifying"):
        if entities[key] is not None:
            slots[key] = entities[key]
    return slots


def _years_text(first, last):
    return f"{first}–{last}"


def _choices(candidates):
    names = [f"{c['name']} ({c['seasons']})" if "seasons" in c else c["name"] for c in candidates]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " or " + names[-1]


def _complete_race(slots):
    """A Grand Prix named without a year can be completed by a cached season,
    and a circuit + season can point to its race."""
    g = _gaz()
    R = g["races"]
    season = slots.get("season")
    if "race" in slots or not season:
        return None
    if slots.get("grand_prix"):
        hits = _gp_races(g, slots["grand_prix"], season)
        if len(hits) == 1:
            slots["race"] = {"id": hits[0], "name": R[hits[0]]["name"], "year": season}
            return None
        if not hits:
            return f"There was no {slots['grand_prix'][0]} in {season} in the data. Which race do you mean?"
    if slots.get("circuit"):
        rids = g["circuit_year"].get(f"{slots['circuit']['id']}|{season}", [])
        if len(rids) == 1:
            slots["race"] = {"id": rids[0], "name": R[rids[0]]["name"], "year": season}
        elif len(rids) > 1:
            return (f"{slots['circuit']['name']} hosted {len(rids)} races in {season}: "
                    f"{_choices([{'name': R[r]['name']} for r in rids])}. Which one do you mean?")
    return None


def _has(slot, slots):
    if slot == "season":
        return "season" in slots
    if slot == "season_or_range":
        return "season" in slots or "range" in slots
    if slot == "two_seasons":
        rng = slots.get("range")
        return bool(rng) and rng["start"] != rng["end"]
    return slot in slots


MISSING_QUESTIONS = {
    "driver": "Which driver do you mean?",
    "driver2": "Which two drivers should I compare?",
    "constructor": "Which team do you mean?",
    "circuit": "Which circuit do you mean?",
    "race": "Which race do you mean (Grand Prix name and year)?",
    "season": "Which season do you mean?",
    "two_seasons": "Which two seasons should I compare (for example 2020 and 2021)?",
}


def check_required(intent, metric, slots, entities=None):
    """Return {"ok", "missing", "clarification", "params", "metrics"}.

    slots: the merged slots (cache + this message). entities: this message's
    extract_entities() output, for ambiguity and issues found in this message."""
    g = _gaz()
    first, last = g["seasons"]["first"], g["seasons"]["last"]
    slots = dict(slots)
    result = {"ok": False, "missing": [], "clarification": None, "params": {}, "metrics": []}

    if entities:
        if entities["out_of_range_years"]:
            years = ", ".join(map(str, entities["out_of_range_years"]))
            result["clarification"] = f"The data covers {_years_text(first, last)}, so I have no data for {years}."
            return result
        for slot in ("driver", "constructor", "circuit"):
            for amb in entities["ambiguous"].get(slot, []):
                result["missing"].append(slot)
                result["clarification"] = f"Which {amb['text']} do you mean: {_choices(amb['candidates'])}?"
                return result
        for issue in entities["issues"]:
            if issue["type"] == "lineage":
                years = issue["years"]
                when = str(years[0]) if years[0] == years[1] else _years_text(*years)
                result["missing"].append("constructor")
                result["clarification"] = (f"{issue['team']} did not race in {when}. Did you mean "
                                           f"{_choices(issue['suggestions'])}, the same team under its name then?")
                return result
            if issue["type"] == "no_race":
                result["missing"].append("race")
                result["clarification"] = f"There was no {issue['grand_prix']} in {issue['year']} in the data. Which race do you mean?"
                return result
        if entities["relative_time"] and "season" not in slots and "range" not in slots:
            result["missing"].append("season")
            result["clarification"] = f"Which season do you mean? The data covers {_years_text(first, last)}."
            return result

    spec = INTENTS.get(intent)
    if spec is None:
        result["clarification"] = "Could you rephrase your question?"
        return result
    alternatives = spec.get("metric_requires", {}).get(metric, spec["requires"])

    needs_race = any("race" in alt for alt in alternatives)
    if needs_race:
        question = _complete_race(slots)
        if question and not any(all(_has(s, slots) for s in alt) for alt in alternatives):
            result["missing"].append("race")
            result["clarification"] = question
            return result

    if alternatives and not any(all(_has(s, slots) for s in alt) for alt in alternatives):
        best = min(alternatives, key=lambda alt: sum(not _has(s, slots) for s in alt))
        missing = [s for s in best if not _has(s, slots)]
        if "race" in missing and slots.get("grand_prix") and "season" not in slots:
            result["clarification"] = f"Which year's {slots['grand_prix'][0]} do you mean?"
        else:
            result["clarification"] = MISSING_QUESTIONS.get(missing[0], "Could you give more details?")
        result["missing"] = missing
        return result

    result["ok"] = True
    result["params"] = to_params(slots, metric)
    result["metrics"] = answerable_metrics(intent, metric, slots)
    return result


def answerable_metrics(intent, metric, slots):
    """The metric itself, or for "summary" every metric of the intent whose slots are present."""
    spec = INTENTS[intent]
    if metric and metric != "summary":
        return [metric]
    return [m for m in spec["metrics"]
            if any(all(_has(s, slots) for s in alt)
                   for alt in spec.get("metric_requires", {}).get(m, spec["requires"]))]


def to_params(slots, metric=None):
    """Cypher parameter names agreed with Member 2."""
    p = {}
    if "driver" in slots:
        p["driverId"] = slots["driver"]["id"]
    if "driver2" in slots:
        p["driverId2"] = slots["driver2"]["id"]
    if "constructor" in slots:
        p["constructorId"] = slots["constructor"]["id"]
    if "circuit" in slots:
        p["circuitId"] = slots["circuit"]["id"]
    if "race" in slots:
        p["raceId"] = slots["race"]["id"]
    if "season" in slots:
        p["year"] = slots["season"]
        p["start_year"] = p["end_year"] = slots["season"]
    if "range" in slots:
        p["start_year"], p["end_year"] = slots["range"]["start"], slots["range"]["end"]
        p["year1"], p["year2"] = slots["range"]["start"], slots["range"]["end"]
    if "grid" in slots:
        p["grid"] = slots["grid"]
    if "qualifying" in slots:
        p["qualifying"] = slots["qualifying"]
    return p
