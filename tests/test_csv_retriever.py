"""
CSV adapter checks against the Milestone 2 verification figures.

    python -m pytest tests/test_csv_retriever.py -v

These numbers come from Member 2's live Neo4j tests. The adapter must reach
the same figures from data/*.csv, without a hard-coded answer table.

Owner: Member 3 - LLM layer
"""

from retrieval.templates import get_template

from llm.csv_retriever import CsvRetriever

HAM, BOT, SENNA = 1, 822, 102
MERCEDES, MCLAREN = 131, 1
MONACO = 6


def _rows(name, params):
    retriever = CsvRetriever()
    return retriever.run_named(name, params)["rows"]


def test_block_uses_the_neo4j_keys_and_marks_nothing_as_a_subgraph():
    block = CsvRetriever().run_named("driver_wins", {"driverId": HAM})
    for key in ("template", "intent", "metric", "description", "cypher", "params", "columns",
                "rows", "empty", "message", "scope", "is_graph", "subgraph", "latency_ms"):
        assert key in block
    assert block["subgraph"] is None
    assert block["empty"] is False
    assert "MATCH" in block["cypher"]


def test_mercedes_reliability_matches_milestone_2():
    row = _rows("constructor_reliability", {"constructorId": MERCEDES, "start_year": 2014, "end_year": 2021})[0]
    assert (row["Entries"], row["Classified"], row["Reliability"]) == (320, 298, 0.9313)


def test_hamilton_ahead_of_bottas_at_mercedes():
    rows = _rows("h2h_finish_ahead", {"driverId": HAM, "driverId2": BOT, "constructorId": MERCEDES})
    merc = next(row for row in rows if row["Team"] == "Mercedes")
    assert (merc["Shared_Races"], merc["Driver_1_Ahead"], merc["Driver_2_Ahead"]) == (100, 75, 25)


def test_senna_monaco_average_matches_milestone_2():
    row = _rows("driver_avg_finish", {"driverId": SENNA, "circuitId": MONACO, "end_year": 2019})[0]
    assert (row["Starts"], row["Avg_Finish"], row["Wins"]) == (10, 3.8, 6)


def test_team_changes_2020_to_2021_match_milestone_2():
    rows = _rows("season_team_changes", {"year1": 2020, "year2": 2021})
    assert rows[0]["Drivers_Changed"] == 6 == len(rows)
    assert [row["Driver"] for row in rows] == [
        "Esteban Ocon", "Sergio Pérez", "Daniel Ricciardo", "Carlos Sainz", "Lance Stroll", "Sebastian Vettel"]


def test_hamilton_career_span_and_a_real_win_count():
    row = _rows("driver_wins", {"driverId": HAM})[0]
    assert (row["First_Season"], row["Last_Season"]) == (2007, 2024)
    assert row["Wins"] > 0
    assert row["Circuit"] == "all circuits"


def test_empty_pit_stop_before_2011_uses_the_template_message():
    template = get_template("pit_stops", "fastest_stop")
    block = CsvRetriever().run_template(template, {"year": 2005})
    assert block["empty"] is True
    assert "no pit-stop data" in block["message"]


def test_driver_without_a_win_is_empty():
    block = CsvRetriever().run_named("driver_first_win", {"driverId": 853})
    assert block["empty"] is True
    assert "no Grand Prix win" in block["message"]


def test_out_of_scope_does_not_invent_rows():
    out = CsvRetriever().retrieve("out_of_scope", [], {})
    assert out["refused"] is True and out["blocks"] == [] and out["source"] == "csv"
