"""
Tests for the graph retrieval layer (Cypher templates + retriever).

    python -m pytest tests/test_retrieval.py -v        (run from the repo root)

Static tests (template rules) always run. Live tests need the Milestone 2 graph in Neo4j and a
config.txt (see config.example.txt); they are skipped when the database cannot be reached.

Owner: Member 2 - Graph retrieval
"""

import re

import pytest

from preprocessing.intents import INTENTS
from retrieval.retriever import OUT_OF_SCOPE_MESSAGE, RetrievalError, Retriever, describe
from retrieval.templates import ALL_PARAMS, FACT_TEMPLATES, PREDICTION_FACTS, QA_TEMPLATES, TEMPLATES

M2_RELATIONSHIPS = {
    ("Race", "AT_CIRCUIT", "Circuit"), ("Race", "IN_SEASON", "Season"),
    ("Result", "FOR_RACE", "Race"), ("Result", "BY_DRIVER", "Driver"),
    ("Result", "FOR_CONSTRUCTOR", "Constructor"), ("Result", "HAS_STATUS", "Status"),
    ("Qualifying", "FOR_RACE", "Race"), ("Qualifying", "BY_DRIVER", "Driver"),
    ("Qualifying", "FOR_CONSTRUCTOR", "Constructor"),
    ("PitStop", "FOR_RACE", "Race"), ("PitStop", "BY_DRIVER", "Driver"),
}
M2_LABELS = {"Driver", "Constructor", "Circuit", "Season", "Status", "Race", "Result", "Qualifying", "PitStop"}
ALL_TEMPLATES = QA_TEMPLATES + PREDICTION_FACTS


# --------------------------------------------------------------------------- #
# Static rules (no database needed)
# --------------------------------------------------------------------------- #
def test_every_intent_metric_has_exactly_one_template():
    expected = {(i, m) for i, spec in INTENTS.items() for m in spec["metrics"]}
    assert set(TEMPLATES) == expected


def test_section2_requirements_hops_entities_and_new_types():
    assert len({t.intent for t in QA_TEMPLATES}) >= 8          # + out_of_scope + podium_prediction = 10
    assert sum(t.hops >= 2 for t in QA_TEMPLATES) >= 3
    multi = [t for t in QA_TEMPLATES if len([e for e in t.entities if e not in ("season_or_range",)]) >= 2]
    assert len(multi) >= 2
    assert sum(t.m2_query is None for t in QA_TEMPLATES) >= 6


@pytest.mark.parametrize("template", ALL_TEMPLATES, ids=lambda t: t.name)
def test_template_ends_with_limit_or_aggregation(template):
    cypher = template.cypher.strip()
    last_return = cypher[cypher.rfind("RETURN"):]
    has_limit = re.search(r"\bLIMIT\s+\d+\s*$", cypher) is not None
    has_aggregate = re.search(r"\b(count|sum|avg|min|max|collect)\s*\(", last_return) is not None
    assert has_limit or has_aggregate


@pytest.mark.parametrize("template", ALL_TEMPLATES, ids=lambda t: t.name)
def test_template_uses_only_parameters_and_m2_schema(template):
    for text in filter(None, [template.cypher, template.graph_cypher]):
        # no leftover Python formatting: values can only enter through $parameters
        assert "{}" not in text and "%s" not in text
        assert set(re.findall(r"\$(\w+)", text)) <= set(ALL_PARAMS)
        # labels and relationship directions exactly as in Milestone 2
        for label in re.findall(r"\(\w*:(\w+)", text):
            assert label in M2_LABELS, label
        for left, rel, right in re.findall(r"\(\w*:?(\w*)[^()]*\)<-\[:(\w+)\]-\(\w*:?(\w*)", text):
            if left and right:
                assert (right, rel, left) in M2_RELATIONSHIPS, (right, rel, left)
        for left, rel, right in re.findall(r"\(\w*:?(\w*)[^()]*\)-\[:(\w+)\]->\(\w*:?(\w*)", text):
            if left and right:
                assert (left, rel, right) in M2_RELATIONSHIPS, (left, rel, right)
        assert "MERGE" not in text and "CREATE" not in text and "DELETE" not in text and "SET " not in text


def _split_top_level(text):
    """Split a RETURN list on commas that are not inside brackets or quotes."""
    items, depth, quote, current = [], 0, None, ""
    for ch in text:
        if quote:
            quote = None if ch == quote else quote
        elif ch in "'\"":
            quote = ch
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "," and depth == 0:
            items.append(current.strip())
            current = ""
            continue
        current += ch
    return [i for i in items + [current.strip()] if i]


def test_return_columns_are_named():
    for t in ALL_TEMPLATES:
        returned = t.cypher[t.cypher.rfind("RETURN") + 6:]
        returned = re.split(r"\b(ORDER BY|LIMIT)\b", returned)[0]
        for item in _split_top_level(returned):
            assert re.search(r"\bAS\s+\w+$", item) or re.fullmatch(r"\w+", item), (t.name, item)


# --------------------------------------------------------------------------- #
# Live tests against the Milestone 2 graph
# --------------------------------------------------------------------------- #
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


HAM, BOT, NOR, RIC, LEC, SENNA, MAZEPIN = 1, 822, 846, 817, 844, 102, 853
MERCEDES, WILLIAMS, MCLAREN = 131, 3, 1
MONACO, SILVERSTONE, MONZA = 6, 9, 14
GERMAN_2019, ITALIAN_2021, QATAR_2023, MIAMI_2024 = 1020, 1065, 1115, 1126

EXAMPLES = {
    ("driver_performance", "wins"): dict(driverId=HAM, circuitId=SILVERSTONE, start_year=1950, end_year=2019),
    ("driver_performance", "points"): dict(driverId=LEC, year=2022, start_year=2022, end_year=2022),
    ("driver_performance", "podiums"): dict(driverId=LEC, year=2022, start_year=2022, end_year=2022),
    ("driver_performance", "avg_finish"): dict(driverId=SENNA, circuitId=MONACO),
    ("constructor_performance", "points"): dict(constructorId=MERCEDES, year=2021, start_year=2021, end_year=2021),
    ("constructor_performance", "wins"): dict(constructorId=WILLIAMS, start_year=2014, end_year=2021),
    ("constructor_performance", "podiums"): dict(constructorId=MCLAREN, year=2024, start_year=2024, end_year=2024),
    ("constructor_performance", "reliability"): dict(constructorId=WILLIAMS, start_year=2014, end_year=2021),
    ("head_to_head", "finish_ahead"): dict(driverId=HAM, driverId2=BOT, constructorId=MERCEDES),
    ("head_to_head", "quali_ahead"): dict(driverId=NOR, driverId2=RIC, constructorId=MCLAREN),
    ("head_to_head", "points"): dict(driverId=NOR, driverId2=RIC),
    ("head_to_head", "shared_races"): dict(driverId=HAM, driverId2=BOT),
    ("race_facts", "winner"): dict(raceId=GERMAN_2019),
    ("race_facts", "podium"): dict(raceId=GERMAN_2019),
    ("race_facts", "races_at_circuit"): dict(circuitId=SILVERSTONE),
    ("race_facts", "circuit_location"): dict(circuitId=MONZA),
    ("qualifying_grid", "poles"): dict(driverId=HAM),
    ("qualifying_grid", "q3_appearances"): dict(driverId=NOR, year=2023, start_year=2023, end_year=2023),
    ("qualifying_grid", "grid_gain"): dict(raceId=ITALIAN_2021),
    ("qualifying_grid", "pole_sitter"): dict(raceId=ITALIAN_2021),
    ("pit_stops", "fastest_stop"): dict(raceId=QATAR_2023),
    ("pit_stops", "avg_stops"): dict(year=2023),
    ("pit_stops", "driver_stops"): dict(raceId=QATAR_2023, driverId=NOR),
    ("pit_stops", "team_fastest"): dict(raceId=QATAR_2023, constructorId=MERCEDES),
    ("season_history", "points_leader"): dict(year=2021),
    ("season_history", "drivers_count"): dict(year=2021),
    ("season_history", "team_changes"): dict(year1=2020, year2=2021),
    ("season_history", "constructor_leader"): dict(year=2021),
    ("driver_profile", "nationality"): dict(driverId=HAM),
    ("driver_profile", "age_dob"): dict(driverId=HAM),
    ("driver_profile", "debut"): dict(driverId=HAM),
    ("driver_profile", "first_win"): dict(driverId=HAM),
}


def test_examples_cover_every_template():
    assert set(EXAMPLES) == set(TEMPLATES)


@pytest.mark.parametrize("key", list(EXAMPLES), ids=lambda k: f"{k[0]}.{k[1]}")
def test_every_template_returns_rows(r, key):
    block = r.run_template(TEMPLATES[key], EXAMPLES[key])
    assert not block["empty"] and block["rows"]
    assert block["columns"] and set(block["rows"][0]) == set(block["columns"])
    if block["is_graph"]:
        sg = block["subgraph"]
        assert sg["nodes"] and sg["edges"] and sg["statements"]
        assert all(s.count("-[:") == 1 for s in sg["statements"])


# The Milestone 2 verification answers, reproduced through the parameterised templates
def test_matches_m2_query1_points_and_wins(r):
    rows = r.run_template(TEMPLATES[("season_history", "points_leader")], dict(year=2021))["rows"]
    assert rows[0] == {"Season": 2021, "Driver": "Max Verstappen", "Points": 388.5, "Wins": 10}


def test_matches_m2_query2_reliability(r):
    row = r.run_template(TEMPLATES[("constructor_performance", "reliability")],
                         dict(constructorId=MERCEDES, start_year=2014, end_year=2021))["rows"][0]
    assert (row["Entries"], row["Classified"], row["Reliability"]) == (320, 298, 0.9313)


def test_matches_m2_query3_teammates(r):
    rows = r.run_template(TEMPLATES[("head_to_head", "finish_ahead")], dict(driverId=HAM, driverId2=BOT))["rows"]
    merc = next(x for x in rows if x["Team"] == "Mercedes")
    assert (merc["Shared_Races"], merc["Driver_1_Ahead"], merc["Driver_2_Ahead"]) == (100, 75, 25)


def test_matches_m2_query4_monaco(r):
    row = r.run_template(TEMPLATES[("driver_performance", "avg_finish")],
                         dict(driverId=SENNA, circuitId=MONACO, end_year=2019))["rows"][0]
    assert (row["Starts"], row["Avg_Finish"], row["Wins"]) == (10, 3.8, 6)


def test_matches_m2_query5_team_changes(r):
    rows = r.run_template(TEMPLATES[("season_history", "team_changes")], dict(year1=2020, year2=2021))["rows"]
    assert rows[0]["Drivers_Changed"] == 6 == len(rows)
    assert [x["Driver"] for x in rows] == ["Esteban Ocon", "Sergio Pérez", "Daniel Ricciardo",
                                           "Carlos Sainz", "Lance Stroll", "Sebastian Vettel"]


# Empty results and refusals
def test_empty_result_says_no_data(r):
    out = r.retrieve("pit_stops", ["fastest_stop"], dict(year=2005))
    assert out["empty"] and "no pit-stop data" in out["message"]
    assert describe(out) == out["message"]


def test_driver_without_win_gets_specific_message(r):
    out = r.retrieve("driver_profile", ["first_win"], dict(driverId=MAZEPIN))
    assert out["empty"] and "no Grand Prix win" in out["message"]


def test_aggregate_only_template_reports_empty(r):
    block = r.run_template(TEMPLATES[("pit_stops", "avg_stops")], dict(year=1990))
    assert block["empty"] and block["rows"] == []


def test_out_of_scope_is_refused_without_query(r):
    out = r.retrieve("out_of_scope", [], {})
    assert out["refused"] and out["blocks"] == [] and out["message"] == OUT_OF_SCOPE_MESSAGE


def test_summary_runs_every_metric(r):
    out = r.retrieve("driver_performance", ["wins", "points", "podiums", "avg_finish"],
                     dict(driverId=LEC, year=2022, start_year=2022, end_year=2022))
    assert [b["metric"] for b in out["blocks"]] == ["wins", "points", "podiums", "avg_finish"]
    assert not out["empty"]


def test_user_text_as_parameter_cannot_change_the_query(r):
    out = r.retrieve("driver_performance", ["wins"], dict(driverId="1} OR 1=1 //"))
    assert out["empty"]


def test_whole_career_when_no_season(r):
    row = r.run_template(TEMPLATES[("driver_performance", "wins")], dict(driverId=HAM))["rows"][0]
    assert (row["First_Season"], row["Last_Season"]) == (2007, 2024)


# Pre-race facts for the prediction explainer
def test_prerace_facts_use_only_earlier_races(r):
    blocks = r.prerace_facts(dict(driverId=NOR, constructorId=MCLAREN, circuitId=79, year=2024,
                                  before_date="2024-05-05"))
    assert {b["metric"] for b in blocks} == set(FACT_TEMPLATES)
    recent = next(b for b in blocks if b["metric"] == "driver_recent_results")
    assert all(row["Date"] < "2024-05-05" for row in recent["rows"])
    season = next(b for b in blocks if b["metric"] == "driver_season_so_far")["rows"][0]
    assert season["Races_So_Far"] == 5


def test_prerace_facts_require_a_date(r):
    with pytest.raises(ValueError):
        r.prerace_facts(dict(driverId=NOR))
