"""
Tests for the podium-prediction path (saved Milestone 1 model, input validation, SHAP, explanation).

    python -m pytest tests/test_prediction.py -v        (run from the repo root)

Needs TensorFlow + shap (requirements.txt). Graph-fact tests are skipped without Neo4j.

Owner: Member 2 - Graph retrieval / prediction
"""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import pytest

pytest.importorskip("tensorflow")
pytest.importorskip("shap")

from prediction import (API_ERROR, FEATURE_SPECS, FEATURES, causal_flags, fidelity, get_model,
                        predict_and_explain, prefill, validate)
from prediction.explain import build_context, build_messages, explain, fallback_text
from retrieval.retriever import RetrievalError, Retriever

VER, PER, HAM, NOR, STR = 830, 815, 1, 846, 840
BAHRAIN_2024, BAHRAIN_2020, MIAMI_2024 = 1121, 1045, 1126


@pytest.fixture(scope="module")
def model():
    return get_model()


@pytest.fixture(scope="module")
def r():
    try:
        retriever = Retriever.from_config()
    except RetrievalError as exc:
        pytest.skip(str(exc))
    if not retriever.ping():
        pytest.skip("Neo4j is not reachable")
    yield retriever
    retriever.close()


# --------------------------------------------------------------------------- #
# Saved model: same numbers as the Milestone 1 notebook (Task 6 and Task 7 outputs)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("driver,race,expected", [
    (VER, BAHRAIN_2024, 0.7566),   # Task 7 complete record
    (PER, BAHRAIN_2024, 0.2464),   # Task 7 reference record
    (HAM, BAHRAIN_2020, 0.8855),   # Task 6 local SHAP row
])
def test_saved_model_reproduces_milestone1(model, driver, race, expected):
    out = model.predict(prefill(driver, race)["values"], explain=False)
    assert out["ok"] and out["probability"] == pytest.approx(expected, abs=1e-4)


def test_threshold_and_class(model):
    assert model.threshold == 0.19 and model.name == "Shallow Neural Network"
    out = model.predict(prefill(PER, BAHRAIN_2024)["values"], explain=False)
    assert out["predicted_podium"] == 1 and out["predicted_class"] == "podium"


def test_shap_is_additive_and_reproducible(model):
    values = prefill(HAM, BAHRAIN_2020)["values"]
    a, b = model.predict(values), model.predict(values)
    total = a["base_value"] + sum(c["contribution"] for c in a["contributions"])
    assert total == pytest.approx(a["probability"], abs=2e-3)
    assert [c["contribution"] for c in a["contributions"]] == [c["contribution"] for c in b["contributions"]]
    assert len(a["contributions"]) == 19


def test_post_race_field_is_rejected(model):
    values = dict(prefill(VER, BAHRAIN_2024)["values"], positionOrder=1)
    out = model.predict(values)
    assert not out["ok"] and "probability" not in out


# --------------------------------------------------------------------------- #
# Input validation (manual form)
# --------------------------------------------------------------------------- #
def complete_values():
    return dict(prefill(VER, BAHRAIN_2024)["values"])


def test_complete_row_is_valid():
    assert validate(complete_values()) == []


@pytest.mark.parametrize("feature,value,fragment", [
    ("grid_model", 0, "outside the valid range"),
    ("grid_model", 30, "outside the valid range"),
    ("grid_model", 3.5, "whole number"),
    ("pit_lane_start", 2, "must be 0 (no) or 1 (yes)"),
    ("drv_podium_rate_last5", 1.7, "outside the valid range"),
    ("drv_pts_before", -1, "outside the valid range"),
    ("q_gap_pct", "fast", "is not a number"),
    ("grid_model", None, "is missing"),
    ("drv_avg_finish_last5", None, "is missing"),
])
def test_invalid_values_are_refused_without_probability(model, feature, value, fragment):
    values = dict(complete_values(), **{feature: value})
    errors = validate(values)
    assert any(fragment in e for e in errors), errors
    out = model.predict(values)
    assert not out["ok"] and "probability" not in out


def test_blank_allowed_only_where_milestone1_has_blanks():
    no_time = dict(complete_values(), has_q_time=0, q_gap_pct=None)
    assert validate(no_time) == []
    debut = dict(complete_values(), drv_no_history=1, drv_podium_rate_last5=None, drv_avg_finish_last5=None,
                 drv_finish_rate_last10=None)
    assert validate(debut) == []
    assert validate(dict(complete_values(), q_gap_pct=None))          # has_q_time = 1


def test_consistency_rules():
    assert validate(dict(complete_values(), has_prev_driver_standing=0, drv_pts_before=10))
    assert validate(dict(complete_values(), has_q_time=1, has_quali=0))


def test_every_feature_has_a_documented_range():
    assert list(FEATURE_SPECS) == FEATURES
    for spec in FEATURE_SPECS.values():
        assert spec.label and spec.help and spec.min < spec.max


# --------------------------------------------------------------------------- #
# Chat prefill
# --------------------------------------------------------------------------- #
def test_prefill_from_data_and_user_grid():
    form = prefill(NOR, MIAMI_2024, {"grid": 2})
    assert form["meta"]["in_table"] and form["meta"]["date"] == "2024-05-05"
    assert form["values"]["grid_model"] == 2 and form["source"]["grid_model"] == "user"
    assert form["source"]["drv_podium_rate_last5"] == "data"


def test_prefill_unknown_driver_race_uses_gray_defaults():
    unknown = prefill(HAM, 10**6, {})                # no such race in the 2003-2024 table
    assert not unknown["meta"]["in_table"] and set(unknown["source"].values()) == {"default"}
    assert unknown["notes"] and validate(unknown["values"]) == []


# --------------------------------------------------------------------------- #
# Explanation
# --------------------------------------------------------------------------- #
def test_fallback_explanation_is_faithful_and_not_causal(model):
    pred = model.predict(prefill(HAM, BAHRAIN_2020)["values"])
    ctx = build_context(pred, prefill(HAM, BAHRAIN_2020)["meta"], retriever=None,
                        names={"driver": "Lewis Hamilton", "race": "2020 Bahrain Grand Prix"})
    text = fallback_text(pred, ctx)
    assert "88.5%" in text and causal_flags(text) == [] and fidelity(text, pred) == 1.0


def test_failed_llm_call_reports_only_api_connection_error(model):
    pred = model.predict(prefill(HAM, BAHRAIN_2020)["values"])
    ctx = build_context(pred, {}, None, names={"driver": "Lewis Hamilton"})

    def broken(messages):
        raise ConnectionError("timeout talking to provider")

    out = explain(pred, ctx, generate=broken)
    assert out["error"] == API_ERROR and out["source"] == "fallback" and out["text"] == out["fallback"]


def test_prompt_has_persona_context_task_and_no_actual_result(model, r):
    form = prefill(NOR, MIAMI_2024)
    out = predict_and_explain(form["values"], form["meta"], r)
    system, user = out["explanation"]["messages"]
    assert system["role"] == "system" and "CONTEXT" in user["content"] and "TASK" in user["content"]
    assert out["actual"]["Finish"] == "1"                  # shown in the view ...
    assert "Position_Order" not in user["content"]          # ... but never in the prompt
    for block in out["context"]["facts"]:                   # facts only from earlier races
        for row in block["rows"]:
            for key in ("Date", "To_Date", "Last_Race_Here"):
                if row.get(key):
                    assert row[key] < "2024-05-05"


def test_few_shot_adds_an_example(model):
    pred = model.predict(prefill(HAM, BAHRAIN_2020)["values"])
    ctx = build_context(pred, {}, None, names={"driver": "Lewis Hamilton"})
    zero, few = build_messages(pred, ctx), build_messages(pred, ctx, few_shot=True)
    assert "Example of the expected style" in few[1]["content"]
    assert "Example of the expected style" not in zero[1]["content"]
