"""
Unit tests for preprocessing (intent classification + entity extraction).

    pip install pytest
    python -m pytest tests/test_preprocessing.py -v      (run from the repo root)

The embedding tests are skipped automatically if sentence-transformers is not installed.

Owner: Member 1 - Intent classification and entity extraction
"""

import pytest

from preprocessing.entities import _gaz, extract_entities, extract_years
from preprocessing.pipeline import analyze, check_required, to_params, to_slots
from preprocessing.rule_classifier import classify_rules


def driver_refs(message, **kwargs):
    g = _gaz()
    return sorted(g["drivers"][d["id"]]["ref"] for d in extract_entities(message, **kwargs)["drivers"])


def ref(table, item):
    return _gaz()[table][item["id"]]["ref"]


def required(message, intent=None, metric=None, **kwargs):
    e = extract_entities(message, **kwargs)
    r = classify_rules(message, e)
    return check_required(intent or r["intent"], metric if intent else r["metric"], to_slots(e), e)


# --------------------------------------------------------------------------- #
# Gazetteer
# --------------------------------------------------------------------------- #
def test_gazetteer_matches_knowledge_graph_data():
    g = _gaz()
    assert (len(g["drivers"]), len(g["constructors"]), len(g["circuits"]), len(g["races"])) == (861, 212, 77, 1125)
    assert g["seasons"] == {"first": 1950, "last": 2024}


def test_common_words_are_not_names():
    g = _gaz()
    assert "water" in g["common_words"]
    assert "hamilton" not in g["common_words"]


# --------------------------------------------------------------------------- #
# Entity extraction: names
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("message, expected", [
    ("How many podiums did Leclerc get in 2022?", ["leclerc"]),
    ("checo points in 2023", ["perez"]),                         # hand alias
    ("How many wins did Verstapen get in 2023?", ["max_verstappen"]),  # typo
    ("NOR or PIA, who qualified higher in 2024?", ["norris", "piastri"]),  # driver codes
    ("Schumacher in 2021", ["mick_schumacher"]),                 # narrowed by season
    ("Did Hill win more than Hunt in 1976?", ["hunt"]),          # 1976: only James Hunt; Hill is ambiguous
])
def test_driver_names(message, expected):
    assert driver_refs(message) == expected


@pytest.mark.parametrize("message", [
    "The water was cold", "He was forced to retire", "Is he older than his teammate?",
    "Did he win the hill climb?", "the driver was fast",
])
def test_ordinary_words_are_not_names(message):
    assert extract_entities(message)["matches"] == []


def test_lowercase_code_is_not_a_driver():
    assert driver_refs("neither ham nor eggs") == []


def test_ambiguous_surname_asks():
    e = extract_entities("How many wins did Schumacher have?")
    names = {c["name"] for c in e["ambiguous"]["driver"][0]["candidates"]}
    assert {"Michael Schumacher", "Ralf Schumacher", "Mick Schumacher"} <= names


def test_hamilton_before_2020_asks_lewis_or_duncan():
    r = required("How many wins did Hamilton have at Silverstone before 2020?")
    assert not r["ok"]
    assert "Lewis Hamilton" in r["clarification"] and "Duncan Hamilton" in r["clarification"]


def test_cached_driver_settles_ambiguity():
    g = _gaz()
    lewis = next(i for i, d in g["drivers"].items() if d["ref"] == "hamilton")
    message = "How many wins did Hamilton have at Silverstone before 2020?"
    assert driver_refs(message, context_ids={"driver": [lewis]}) == ["hamilton"]


@pytest.mark.parametrize("message, table, expected", [
    ("How many points did merc score in 2015?", "constructors", "mercedes"),
    ("Red Bull wins in 2023", "constructors", "red_bull"),
    ("Races held at COTA", "circuits", "americas"),
    ("Where is Spielberg?", "circuits", "red_bull_ring"),
])
def test_team_and_circuit_aliases(message, table, expected):
    e = extract_entities(message)
    slot = "constructor" if table == "constructors" else "circuit"
    assert ref(table, e[slot]) == expected


def test_renamed_team_suggests_lineage():
    r = required("Alpine points in 2015")
    assert not r["ok"] and "Lotus F1" in r["clarification"]


# --------------------------------------------------------------------------- #
# Entity extraction: seasons and races
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("message, season, rng", [
    ("wins in 2021", 2021, None),
    ("wins before 2020", None, (1950, 2019)),
    ("wins after 2018", None, (2019, 2024)),
    ("wins since 2015", None, (2015, 2024)),
    ("wins between 2010 and 2013", None, (2010, 2013)),
    ("wins from 2000 to 2004", None, (2000, 2004)),
])
def test_year_rules(message, season, rng):
    got_season, got_range, _, _ = extract_years(message, 1950, 2024)
    assert got_season == season
    assert (tuple(got_range) if got_range else None) == rng


def test_year_outside_data_is_reported():
    r = required("Verstappen wins in 2030")
    assert not r["ok"] and "2030" in r["clarification"]


def test_relative_season_asks():
    r = required("How many wins did Leclerc get this season?")
    assert not r["ok"] and "Which season" in r["clarification"]


def test_old_grand_prix_name_finds_that_years_race():
    race = extract_entities("Who won the Brazilian GP in 2022?")["race"]
    assert race["name"] == "São Paulo Grand Prix" and race["year"] == 2022


def test_circuit_with_two_races_in_a_season_asks():
    r = required("Who won at Silverstone in 2020?")
    assert not r["ok"] and "70th Anniversary" in r["clarification"]


@pytest.mark.parametrize("message, grid, quali", [
    ("Predict Norris at the 2024 Miami GP starting P3", 3, None),
    ("Will Leclerc podium at Monaco 2024 if he starts from pole?", 1, None),
    ("Sainz podium chance at the 2024 Australian GP if he qualifies 2nd", None, 2),
])
def test_grid_and_qualifying_positions(message, grid, quali):
    e = extract_entities(message)
    assert (e["grid"], e["qualifying"]) == (grid, quali)


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
def test_params_use_agreed_cypher_names():
    e = extract_entities("Compare Norris and Ricciardo at McLaren between 2021 and 2022")
    p = to_params(to_slots(e))
    assert {"driverId", "driverId2", "constructorId", "start_year", "end_year", "year1", "year2"} <= set(p)
    assert (p["start_year"], p["end_year"]) == (2021, 2022)


def test_summary_runs_every_answerable_metric():
    r = required("How did Leclerc do in 2022?")
    assert r["ok"] and r["metrics"] == ["wins", "points", "podiums", "avg_finish"]


def test_single_metric():
    r = required("How many points did Ferrari score in 2020?")
    assert r["ok"] and r["metrics"] == ["points"] and r["params"]["year"] == 2020


def test_missing_slot_question():
    r = required("How many wins?", intent="driver_performance", metric="wins")
    assert not r["ok"] and r["missing"] == ["driver"]


def test_analyze_rules_method():
    r = analyze("How many poles did Senna have in 1988?", method="rules")
    assert (r["intent"], r["metric"]) == ("qualifying_grid", "poles")
    assert r["slots"]["season"] == 1988 and "driver" in r["named_slots"]


# --------------------------------------------------------------------------- #
# Rule-based classifier
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("message, intent, metric", [
    ("How many podiums did Leclerc get in 2022?", "driver_performance", "podiums"),
    ("How reliable was McLaren in 2017?", "constructor_performance", "reliability"),
    ("Verstappen vs Perez points 2022", "head_to_head", "points"),
    ("Who won the 2021 Abu Dhabi Grand Prix?", "race_facts", "winner"),
    ("Who took pole at the 2021 British Grand Prix?", "qualifying_grid", "pole_sitter"),
    ("Which team had the fastest pit stop in 2021?", "pit_stops", "team_fastest"),
    ("Who won the 2021 championship?", "season_history", "points_leader"),
    ("When was Max Verstappen born?", "driver_profile", "age_dob"),
    ("Predict Norris at the 2024 Miami GP starting P3", "podium_prediction", None),
    ("What's the weather like in Monaco?", "out_of_scope", None),
    ("What is Hamilton's salary?", "out_of_scope", None),
])
def test_rule_classifier(message, intent, metric):
    r = classify_rules(message)
    assert (r["intent"], r["metric"]) == (intent, metric)


@pytest.mark.parametrize("message, intent, metric", [
    ("What about 2021?", "driver_performance", "wins"),
    ("And Norris?", "driver_performance", "wins"),
    ("Ferrari instead", "constructor_performance", "wins"),
])
def test_follow_up_keeps_previous_intent(message, intent, metric):
    r = classify_rules(message, previous={"intent": "driver_performance", "metric": "wins"})
    assert r["follow_up"] and (r["intent"], r["metric"]) == (intent, metric)


def test_no_previous_turn_means_no_follow_up():
    assert classify_rules("What about 2021?")["follow_up"] is False


# --------------------------------------------------------------------------- #
# Embedding classifier (needs sentence-transformers and the downloaded model)
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def embedding():
    pytest.importorskip("sentence_transformers")
    from preprocessing.embedding_classifier import classify_embedding, get_classifier
    get_classifier()
    return classify_embedding


def test_masking_hides_names_and_years():
    from preprocessing.embedding_classifier import mask
    message = "Did Hill beat Hunt in 1976?"
    assert mask(message, extract_entities(message)) == "Did the driver beat the driver in that year?"


@pytest.mark.parametrize("message, intent", [
    ("How strong was Ferrari in 2004?", "constructor_performance"),
    ("Leclerc or Sainz: who beat the other more in races in 2022?", "head_to_head"),
    ("Which constructor came out on top in 2017?", "season_history"),
    ("Is Piastri a podium contender at the 2024 Italian Grand Prix?", "podium_prediction"),
    ("Who won the 2022 World Cup?", "out_of_scope"),
])
def test_embedding_classifier(embedding, message, intent):
    assert embedding(message)["intent"] == intent


def test_embedding_follow_up_comes_from_rules(embedding):
    r = embedding("What about 2021?", previous={"intent": "driver_performance", "metric": "wins"})
    assert r["follow_up"] and r["decided_by"] == "rules_follow_up"


def test_embedding_low_confidence_flag(embedding):
    r = embedding("asdf qwerty zxcv")
    assert r["intent"] == "out_of_scope"
