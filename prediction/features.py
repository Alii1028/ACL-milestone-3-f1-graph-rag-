"""
Pre-race features of the Milestone 1 podium model: specification, lookup and validation.

The 19 features are the Milestone 1 final set (task4_manifest.json). Their values for every
driver-race of 2003-2024 are in artifacts/prerace_features.csv, written by the Milestone 1
notebook itself (same cleaning, same leakage rules: standings shifted to "before this race",
form and reliability from strictly earlier races). Nothing here extends the knowledge graph.

    spec = FEATURE_SPECS["grid_model"]            # label, help, unit, kind, min, max, default
    pre = prefill(driver_id, race_id, slots)      # values + where each value came from
    errors = validate(values)                     # [] when the row may be scored

Owner: Member 2 - Graph retrieval / prediction
"""

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import pandas as pd

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    label: str           # shown in the form and in explanations (plain language)
    group: str
    kind: str            # "int", "float" or "flag"
    unit: str
    help: str
    min: float
    max: float
    step: float
    optional_when: str = None   # this value may be blank only when that flag condition holds

    def describe_range(self):
        if self.kind == "flag":
            return "0 = no, 1 = yes"
        return f"{self.min:g} to {self.max:g}{(' ' + self.unit) if self.unit else ''}"


# Ranges: the observed range of the feature over all 2003-2024 driver-races (the whole modelling
# table: training, validation and test), widened to the natural bound where one exists
# (rates 0-1, positions from 1). Values outside them were never seen by the model.
_SPECS = [
    # name, label, group, kind, unit, help, min, max, step, optional_when
    ("grid_model", "Starting grid position", "Grid & qualifying", "int", "",
     "Grid slot after penalties (1 = pole). A pit-lane start is entered as the slot behind the last car, "
     "with 'Pit-lane start' = 1.", 1, 24, 1, None),
    ("pit_lane_start", "Pit-lane start", "Grid & qualifying", "flag", "",
     "1 if the driver starts from the pit lane.", 0, 1, 1, None),
    ("q_gap_pct", "Qualifying gap to pole", "Grid & qualifying", "float", "%",
     "Best qualifying lap relative to the fastest lap of the session, in percent (0 = pole lap). "
     "Leave blank only when 'Has a qualifying lap time' = 0.", 0, 46, 0.01, "has_q_time == 0"),
    ("has_q_time", "Has a qualifying lap time", "Grid & qualifying", "flag", "",
     "1 if the driver set a valid qualifying lap time.", 0, 1, 1, None),
    ("has_quali", "Took part in qualifying", "Grid & qualifying", "flag", "",
     "1 if a qualifying result exists for the driver.", 0, 1, 1, None),
    ("grid_vs_quali_delta", "Grid minus qualifying position", "Grid & qualifying", "int", "places",
     "Grid slot minus qualifying position: positive = starts further back than he qualified (penalty).",
     -8, 23, 1, None),
    ("drv_pts_before", "Driver's championship points before the race (official standings, sprints included)", "Standings before the race", "float",
     "points", "Official driver standings points after the previous round of the season, sprint points included "
     "(0 at round 1).", 0, 549, 0.5, None),
    ("drv_wins_before", "Driver's wins this season before the race", "Standings before the race", "int", "wins",
     "Wins so far this season, before this race.", 0, 18, 1, None),
    ("has_prev_driver_standing", "Driver already in this season's standings", "Standings before the race", "flag",
     "", "0 at the first race of the season or for a driver's first race of the year.", 0, 1, 1, None),
    ("con_wins_before", "Team's wins this season before the race", "Standings before the race", "int", "wins",
     "Constructor wins so far this season, before this race.", 0, 20, 1, None),
    ("has_prev_constructor_standing", "Team already in this season's standings", "Standings before the race",
     "flag", "", "0 at the first race of the season.", 0, 1, 1, None),
    ("drv_podium_rate_last5", "Driver's podium rate, last 5 starts", "Recent form", "float", "share",
     "Share of the driver's last 5 starts that ended on the podium (0 to 1). Blank only for a debut.",
     0, 1, 0.2, "drv_no_history == 1"),
    ("drv_avg_finish_last5", "Driver's average finish, last 5 starts", "Recent form", "float", "position",
     "Average finishing position over the last 5 starts (retirements ranked behind finishers). "
     "Blank only for a debut.", 1, 24, 0.1, "drv_no_history == 1"),
    ("drv_no_history", "Driver's first start", "Recent form", "flag", "",
     "1 if the driver has no earlier start (debut).", 0, 1, 1, None),
    ("con_podium_rate_last5", "Team's podium rate, last 5 races", "Recent form", "float", "share",
     "Podium finishes per car-start over the team's last 5 races (0 to 1). Blank only for a new team.",
     0, 1, 0.05, "con_no_history == 1"),
    ("con_avg_finish_last5", "Team's average finish, last 5 races", "Recent form", "float", "position",
     "Average finishing position of the team's cars over its last 5 races. Blank only for a new team.",
     1, 22, 0.1, "con_no_history == 1"),
    ("con_no_history", "Team's first race", "Recent form", "flag", "",
     "1 if the team has no earlier race.", 0, 1, 1, None),
    ("con_mech_dnf_rate_last10", "Team's mechanical retirement rate, last 10 races", "Reliability", "float",
     "share", "Share of the team's starts in its last 10 races that ended with a mechanical failure. "
     "Blank only for a new team.", 0, 1, 0.05, "con_no_history == 1"),
    ("drv_finish_rate_last10", "Driver's finishing rate, last 10 starts", "Reliability", "float", "share",
     "Share of the driver's last 10 starts that he finished. Blank only for a debut.",
     0, 1, 0.1, "drv_no_history == 1"),
]
FEATURE_SPECS = {s[0]: FeatureSpec(*s) for s in _SPECS}
FEATURES = list(FEATURE_SPECS)
LABELS = {n: s.label for n, s in FEATURE_SPECS.items()}


# --------------------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------------------
@lru_cache(maxsize=1)
def feature_table():
    df = pd.read_csv(ARTIFACTS / "prerace_features.csv")
    manifest = json.loads((ARTIFACTS / "m3_manifest.json").read_text())
    assert manifest["features"] == FEATURES, "feature order differs from the saved model"
    return df


@lru_cache(maxsize=1)
def defaults():
    """Training medians (the model's own imputation values) used for fields nobody supplied."""
    ranges = pd.read_csv(ARTIFACTS / "train_feature_ranges.csv", index_col=0)
    out = {}
    for name, spec in FEATURE_SPECS.items():
        v = float(ranges.loc[name, "50%"])
        out[name] = int(round(v)) if spec.kind in ("int", "flag") else round(v, 3)
    return out


def _clean(value):
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


# --------------------------------------------------------------------------------------
# chat prefill
# --------------------------------------------------------------------------------------
def prefill(driver_id, race_id, slots=None):
    """Values for the prediction form when the chat names a driver and a race.

    Returns {"values", "source", "meta", "notes"}: source[name] is "data" (pre-race value of that
    driver at that race, from the Milestone 1 table), "user" (given in the message, e.g. grid) or
    "default" (training median, shown in gray). meta holds ids, date and the actual outcome."""
    df = feature_table()
    slots = slots or {}
    row = df[(df["raceId"] == race_id) & (df["driverId"] == driver_id)]
    values, source, notes = {}, {}, []
    meta = {"driverId": driver_id, "raceId": race_id, "constructorId": None, "circuitId": None,
            "date": None, "year": None, "actual_podium": None, "in_table": not row.empty}
    if row.empty:
        notes.append("No pre-race record for this driver at this race in the 2003-2024 data, "
                     "so every field starts from a default value.")
        for name in FEATURES:
            values[name], source[name] = defaults()[name], "default"
        race_rows = df[df["raceId"] == race_id]
        if not race_rows.empty:
            first = race_rows.iloc[0]
            meta.update(circuitId=int(first["circuitId"]), date=str(first["date"]), year=int(first["year"]))
    else:
        r = row.iloc[0]
        meta.update(constructorId=int(r["constructorId"]), circuitId=int(r["circuitId"]),
                    date=str(r["date"]), year=int(r["year"]), actual_podium=int(r["podium"]))
        for name in FEATURES:
            values[name], source[name] = _clean(r[name]), "data"
            if FEATURE_SPECS[name].kind in ("int", "flag") and values[name] is not None:
                values[name] = int(values[name])
    # values named in the chat message override the table
    if slots.get("grid") is not None:
        values["grid_model"], source["grid_model"] = int(slots["grid"]), "user"
        values["pit_lane_start"], source["pit_lane_start"] = 0, "user"
    if slots.get("qualifying") is not None:
        grid = values["grid_model"]
        values["grid_vs_quali_delta"] = int(grid - int(slots["qualifying"]))
        source["grid_vs_quali_delta"] = "user"
        if slots.get("grid") is None and source["grid_model"] != "data":
            values["grid_model"], source["grid_model"] = int(slots["qualifying"]), "user"
            values["grid_vs_quali_delta"] = 0
    return {"values": values, "source": source, "meta": meta, "notes": notes}


# --------------------------------------------------------------------------------------
# validation (manual input and edited prefills)
# --------------------------------------------------------------------------------------
def _flag_holds(condition, values):
    name, expected = [x.strip() for x in condition.split("==")]
    return values.get(name) == int(expected)


def validate(values):
    """Return a list of clear error messages; an empty list means the row can be scored.

    A missing value is accepted only where Milestone 1 itself has one (the qualifying gap without a
    lap time, form rates for a debut driver or new team). Everything else must be present and
    inside its range."""
    errors = []
    clean = {}
    for name, spec in FEATURE_SPECS.items():
        raw = _clean(values.get(name))
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            clean[name] = None
            continue
        try:
            clean[name] = float(raw)
        except (TypeError, ValueError):
            errors.append(f"{spec.label}: '{raw}' is not a number.")
            clean[name] = "invalid"
    for name, spec in FEATURE_SPECS.items():
        v = clean[name]
        if v == "invalid":
            continue
        if v is None:
            if spec.optional_when and _flag_holds(spec.optional_when, clean):
                continue
            errors.append(f"{spec.label} is missing. Expected {spec.describe_range()}.")
            continue
        if spec.kind == "flag" and v not in (0.0, 1.0):
            errors.append(f"{spec.label} must be 0 (no) or 1 (yes), got {v:g}.")
        elif not spec.min <= v <= spec.max:
            errors.append(f"{spec.label} = {v:g} is outside the valid range {spec.describe_range()}.")
        elif spec.kind == "int" and v != int(v):
            errors.append(f"{spec.label} must be a whole number, got {v:g}.")
    if errors:
        return errors
    # consistency between companion fields (as in the Milestone 1 data)
    if clean["has_q_time"] == 1 and clean["q_gap_pct"] is None:
        errors.append("Qualifying gap to pole is missing although 'Has a qualifying lap time' = 1.")
    if clean["has_q_time"] == 1 and clean["has_quali"] == 0:
        errors.append("A qualifying lap time requires 'Took part in qualifying' = 1.")
    if clean["drv_no_history"] == 0 and clean["drv_podium_rate_last5"] is None:
        errors.append("Driver recent-form values are missing although this is not his first start.")
    if clean["con_no_history"] == 0 and clean["con_podium_rate_last5"] is None:
        errors.append("Team recent-form values are missing although this is not its first race.")
    if clean["has_prev_driver_standing"] == 0 and (clean["drv_pts_before"] or clean["drv_wins_before"]):
        errors.append("Driver points and wins before the race must be 0 when he is not yet in the standings.")
    if clean["has_prev_constructor_standing"] == 0 and clean["con_wins_before"]:
        errors.append("Team wins before the race must be 0 when the team is not yet in the standings.")
    return errors


def to_row(values):
    """Validated values -> one-row DataFrame in the model's feature order (blank -> NaN)."""
    return pd.DataFrame([[_to_float(values.get(n)) for n in FEATURES]], columns=FEATURES)


def _to_float(v):
    v = _clean(v)
    if v is None or (isinstance(v, str) and not v.strip()):
        return float("nan")
    return float(v)
