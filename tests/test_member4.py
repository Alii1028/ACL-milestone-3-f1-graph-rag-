"""Member 4 integration tests. Neo4j and Groq are mocked unless noted."""
import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from llm.client import LLMCallError, MissingAPIKey
from llm.models import MODEL_IDS
from prediction.features import FEATURES, FEATURE_SPECS, prefill
from preprocessing.pipeline import analyze
from retrieval.retriever import Retriever
from retrieval.templates import get_template
from session.chat import Conversation, submit
from session.podium import prepare_prediction, score, validate_features
from session.turn_log import append_turn
from session.views import draw_subgraph, feature_choices


@pytest.fixture
def chat(monkeypatch):
    calls, prompts = [], []
    behavior = {"rows": [{"Wins": 0}], "failure": None}

    def query(cypher, params):
        calls.append((cypher, params))
        if behavior["failure"]:
            raise behavior["failure"]
        return behavior["rows"], None, ["Wins"]

    retriever = Retriever.__new__(Retriever)
    monkeypatch.setattr(retriever, "_query", query)

    def complete(messages, model_id):
        prompts.append((messages, model_id))
        if model_id == MODEL_IDS[0]:
            raise LLMCallError("private provider details")
        return {"answer": "Wins: 0", "model_id": model_id, "latency_ms": 2,
                "input_tokens": 20, "output_tokens": 4}

    monkeypatch.setattr("llm.answer.complete", complete)
    return (partial(submit, model_ids=MODEL_IDS[:2], get_retriever=lambda: retriever,
                    analyze_message=partial(analyze, method="rules")), calls, prompts, behavior)


def test_context_followups_and_historical_trace(chat):
    ask, calls, prompts, _ = chat
    state = Conversation()
    first = ask(state, "How many podiums did Charles Leclerc get in 2022?")
    assert first["metric"] == "podiums"
    assert ask(state, "And in 2020?")["parameters"][0]["start_year"] == 2020
    assert ask(state, "2021?")["parameters"][0]["end_year"] == 2021
    swapped = ask(state, "What about Norris?")
    assert swapped["effective_entities"]["driver"]["name"] == "Lando Norris"
    assert swapped["effective_entities"]["season"] == 2021
    reply = ask(state, "How many points did he score in 2019?")
    assert reply["metric"] == "points"
    assert reply["effective_entities"]["driver"]["name"] == "Lando Norris"
    assert reply["parameters"] == [{"driverId": 846, "circuitId": None, "start_year": 2019,
                                   "end_year": 2019}]
    assert calls[-1][0].strip() == reply["cypher"][0]
    assert calls[-1][1] == reply["parameters"][0]
    assert len(calls) == 5
    assert len(prompts) == 10
    assert prompts[-2][0] == prompts[-1][0]
    assert first == state.history[0]
    assert state.history[0]["effective_entities"]["season"] == 2022
    assert Conversation().slots == {}


def test_refusals_and_uncertainty_preserve_cache(chat):
    ask, calls, _, _ = chat
    state = Conversation()
    ask(state, "How many wins did Lewis Hamilton have in 2019?")
    for message in ("What is the capital of France?", "Who won the sprint race in Baku in 2023?",
                    "What was the weather like at the 2021 Belgian Grand Prix?"):
        turn = ask(state, message)
        assert turn["status"] == "refusal"
        assert turn["trace"] is None
    assert len(calls) == 1
    assert ask(state, "2020?")["parameters"][0]["driverId"] == 1

    def uncertain(message, **kwargs):
        return {**analyze(message, method="rules", **kwargs), "low_confidence": True}

    turn = submit(state, "asdf qwerty zxcv", MODEL_IDS[:2], lambda: None, uncertain)
    assert turn["status"] == "uncertain"
    assert "rephrase" in turn["answer"]


def test_clarification_lifecycle(chat):
    ask, calls, _, _ = chat
    state = Conversation()
    turn = ask(state, "How many wins did Schumacher get?")
    assert turn["status"] == "clarification"
    assert "Michael Schumacher" in turn["answer"] and "Mick Schumacher" in turn["answer"]
    assert not calls and not state.slots
    resumed = ask(state, "Michael")
    assert resumed["question"] == turn["question"]
    assert resumed["parameters"][0]["driverId"] == 30
    assert state.pending is None
    turn = ask(state, "How many podiums did the driver get?")
    assert turn["status"] == "clarification"
    assert "Which driver" in turn["answer"]
    assert ask(state, "Norris")["parameters"][0]["driverId"] == 846
    ask(state, "How many wins did Schumacher get?")
    independent = ask(state, "How many points did Lando Norris score in 2023?")
    assert independent["metric"] == "points" and state.pending is None


def test_zero_empty_database_and_api_fallback(chat, monkeypatch):
    ask, calls, prompts, behavior = chat
    state = Conversation()
    question = "How many wins did Lando Norris have in 2020?"
    turn = ask(state, question)
    assert turn["status"] == "answered"
    assert turn["retrieved_results"] == [[{"Wins": 0}]]
    assert [r["model_id"] for r in turn["responses"]] == MODEL_IDS[:2]
    assert turn["responses"][0]["error"] == "API connection error"
    assert turn["responses"][0]["source"] == "fallback"
    assert turn["responses"][1]["input_tokens"] == 20

    def missing_key(*args):
        raise MissingAPIKey("private text")

    monkeypatch.setattr("llm.answer.complete", missing_key)
    turn = ask(state, question)
    assert len(turn["responses"]) == 2
    assert all(r["answer"] and r["error"] == "API connection error" for r in turn["responses"])
    behavior["rows"] = []
    assert ask(state, question)["status"] == "empty"
    behavior["failure"] = RuntimeError("private database details")
    assert ask(state, question)["status"] == "database_error"
    assert "private" not in str(state.history)
    assert len(calls) == 4 and len(prompts) == 2


def test_race_year_clarification_and_prediction_prefill(chat):
    ask, calls, _, _ = chat
    state = Conversation()
    turn = ask(state, "Predict Lando Norris at the Miami Grand Prix")
    assert turn["status"] == "clarification"
    turn = ask(state, "2024")
    assert turn["status"] == "prediction"
    assert turn["prediction"]["race"]["year"] == 2024
    assert not calls
    prepared = prepare_prediction(turn["prediction"])
    assert prepared["finish"] == "P1"
    assert prepared["values"]["grid_model"] == 5
    assert list(prepared["values"]) == FEATURES
    assert not validate_features(prepared["values"])


@pytest.mark.parametrize("field,value", [("grid_model", None), ("grid_model", 99),
                                        ("has_quali", 3), ("grid_model", 1.2),
                                        ("q_gap_pct", np.nan), ("q_gap_pct", np.inf)])
def test_validation_prevents_model_loading(field, value):
    values = prefill(846, 1126)["values"]
    values[field] = value

    def fail():
        pytest.fail("invalid input loaded a model")

    result = score(values, {}, MODEL_IDS[0], fail, load_model=fail)
    assert result["status"] == "invalid"
    assert "prediction" not in result


def test_graph_trace_preserves_ids_labels_and_properties(monkeypatch):
    class Node(dict):
        pass

    class Edge(dict):
        pass

    source, target = Node(), Node(forename="Lando", surname="Norris")
    source.element_id, source.labels = "4:a:1", {"Result"}
    target.element_id, target.labels = "4:a:2", {"Driver", "Extra"}
    edge = Edge(value=1)
    edge.element_id, edge.type = "5:b:1", "BY_DRIVER"
    edge.start_node, edge.end_node = source, target
    graph = SimpleNamespace(nodes=[source, target], relationships=[edge])
    retriever = Retriever.__new__(Retriever)
    monkeypatch.setattr(retriever, "_query", lambda cypher, params, transformer=None:
                        graph if transformer else ([{"Winner": "Lando Norris"}], None, ["Winner"]))
    block = retriever.run_template(get_template("race_facts", "winner"), {"raceId": 1126, "year": 2024})
    assert block["graph_cypher_executed"]
    assert block["raw_rows"] == [{"Winner": "Lando Norris"}]
    assert block["params"] == {"raceId": 1126}
    assert block["subgraph"]["nodes"][1]["labels"] == ["Driver", "Extra"]
    assert block["subgraph"]["edges"][0]["source"] == "4:a:1"
    assert block["subgraph"]["edges"][0]["id"] == "5:b:1"
    assert block["subgraph"]["edges"][0]["properties"] == {"value": 1}
    assert "[:BY_DRIVER]->" in block["subgraph"]["statements"][0]
    assert "0 -> 1" in draw_subgraph(block["subgraph"]).source


def test_log_records_turns_and_redacts_configured_secrets(chat, tmp_path, monkeypatch):
    ask, _, _, _ = chat
    state = Conversation()
    path = tmp_path / "test.jsonl"
    monkeypatch.setenv("GROQ_API_KEY", "example-private-key")
    for message in ("How many wins did Schumacher get?", "Michael", "Capital of France?"):
        append_turn(ask(state, message), path)
    append_turn({"answer": "example-private-key", "authorization": "private-header", "value": np.int64(3)}, path)
    records = [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines()]
    assert [record["status"] for record in records[:3]] == ["clarification", "answered", "refusal"]
    required = {"user_message", "intent", "entities", "template", "cypher", "retrieved_results",
                "prompt", "answer", "model_id", "latency_ms", "input_tokens", "output_tokens", "timestamp"}
    assert all(required <= r.keys() for r in records[:3])
    assert records[1]["responses"][0]["source"] == "fallback"
    assert "private-key" not in path.read_text(encoding="utf-8")
    assert records[-1]["value"] == 3


def test_streamlit_rerun_and_prediction_navigation(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("F1_TURN_LOG", str(tmp_path / "turns.jsonl"))
    real_submit = submit

    def rules_submit(*args):
        return real_submit(*args, analyze_message=partial(analyze, method="rules"))

    monkeypatch.setattr("session.chat.submit", rules_submit)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60).run()
    assert not app.exception
    app.chat_input[0].set_value("Predict Lando Norris at the 2024 Miami Grand Prix").run()
    assert not app.exception
    assert app.radio[0].value == "Podium Prediction"
    assert len(app.selectbox) == len(FEATURES) and not app.number_input
    assert not app.metric
    predict = next(b for b in app.button if b.label == "Predict")
    predict.click().run()
    assert not app.exception
    assert {m.label for m in app.metric} == {"Podium probability", "Predicted class", "Actual finish"}
    assert next(m.value for m in app.metric if m.label == "Actual finish") == "P1"
    assert app.get("image") or app.get("imgs")
    app.selectbox[0].set_value(6).run()
    assert not app.metric
    app.radio[0].set_value("Chat").run()
    app.radio[0].set_value("Podium Prediction").run()
    assert app.selectbox[0].value == 6
    assert len((tmp_path / "turns.jsonl").read_text(encoding="utf-8").splitlines()) == 2
    next(b for b in app.button if b.label == "Reset session").click().run()
    assert app.radio[0].value == "Chat"
    assert not app.chat_message



def test_saved_prediction_with_prematch_context_and_fallback():
    """Use the committed Keras, preprocessing and SHAP artifacts, with external services mocked."""
    pytest.importorskip("tensorflow")
    pytest.importorskip("shap")
    analysis = analyze("Predict Norris at the 2024 Miami Grand Prix", method="rules")
    prepared = prepare_prediction(analysis["slots"])
    observed = {}

    class Graph:
        def prerace_facts(self, params, names):
            observed.update(params)
            assert "driver_at_circuit" in names
            return []

    def missing_key(messages, model_id):
        observed["prompt"] = messages
        raise MissingAPIKey("private")

    result = score(prepared["values"], prepared, MODEL_IDS[0], Graph, generate=missing_key)
    assert result["status"] == "predicted"
    prediction = result["prediction"]
    assert prediction["threshold"] == 0.19
    assert 0 <= prediction["probability"] <= 1
    assert len(prediction["contributions"]) == len(FEATURES)
    assert prediction["predicted_podium"] == (prediction["probability"] >= 0.19)
    assert observed["before_date"] == "2024-05-05"
    assert "actual_podium" not in str(observed["prompt"])
    assert "global SHAP importance" in str(observed["prompt"])
    assert result["explanation"]["error"] == "API connection error"
    assert result["explanation"]["source"] == "fallback"



def test_streamlit_displays_two_answers_and_graph_once(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("F1_TURN_LOG", str(tmp_path / "turns.jsonl"))
    calls = []
    nodes = [{"id": "4:a:1", "caption": "Result", "labels": ["Result"], "properties": {"resultId": 26385}},
             {"id": "4:a:2", "caption": "Lando Norris", "labels": ["Driver"], "properties": {"driverId": 846}}]
    edge = {"id": "5:b:1", "source": "4:a:1", "target": "4:a:2", "type": "BY_DRIVER", "properties": {}}

    class FixtureRetriever:
        def retrieve(self, intent, metrics, params):
            calls.append(params)
            template = get_template(intent, metrics[0])
            # The synthetic drawing exercises rendering independently of Neo4j contents.
            block = {"template": template.name, "cypher": template.cypher.strip(),
                     "graph_cypher": template.graph_cypher.strip(), "graph_cypher_executed": True,
                     "params": {"raceId": params["raceId"]}, "columns": ["Winner"],
                     "rows": [{"Winner": "Lando Norris"}], "empty": False,
                     "description": template.description,
                     "subgraph": {"nodes": nodes, "edges": [edge],
                                  "statements": ["(Result)-[:BY_DRIVER]->(Driver)"]}}
            return {"empty": False, "blocks": [block]}

    def rules_submit(state, message, models, _get_retriever):
        return submit(state, message, models, FixtureRetriever,
                      analyze_message=partial(analyze, method="rules"))

    def unavailable(*args):
        raise MissingAPIKey("private")

    monkeypatch.setattr("session.chat.submit", rules_submit)
    monkeypatch.setattr("llm.answer.complete", unavailable)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run()
    app.chat_input[0].set_value("Who won the 2024 Miami Grand Prix?").run()
    assert not app.exception
    assert len(app.get("graphviz_chart")) == 1
    assert len(app.dataframe) == 3
    assert len(app.columns) == 2
    assert [e.value for e in app.error] == ["API connection error", "API connection error"]
    original = [m.value for m in app.markdown]
    app.pills(key="lineup").set_value(list(MODEL_IDS)).run()
    assert [m.value for m in app.markdown] == original
    assert len(calls) == 1
    assert len((tmp_path / "turns.jsonl").read_text(encoding="utf-8").splitlines()) == 1


@pytest.mark.parametrize("lineup", [MODEL_IDS[2:], MODEL_IDS], ids=["solo", "all-three"])
def test_streamlit_answers_with_the_chosen_number_of_models(lineup, tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("F1_TURN_LOG", str(tmp_path / "turns.jsonl"))
    asked = []

    class FixtureRetriever:
        def retrieve(self, intent, metrics, params):
            template = get_template(intent, metrics[0])
            block = {"template": template.name, "cypher": template.cypher.strip(), "params": {},
                     "columns": ["Winner"], "rows": [{"Winner": "Lando Norris"}], "empty": False,
                     "description": template.description}
            return {"empty": False, "blocks": [block]}

    def rules_submit(state, message, models, _get_retriever):
        return submit(state, message, models, FixtureRetriever,
                      analyze_message=partial(analyze, method="rules"))

    def complete(messages, model_id):
        asked.append(model_id)
        return {"answer": "Lando Norris", "model_id": model_id, "latency_ms": 100 * len(asked),
                "input_tokens": 20, "output_tokens": 4}

    monkeypatch.setattr("session.chat.submit", rules_submit)
    monkeypatch.setattr("llm.answer.complete", complete)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60).run()
    app.pills(key="lineup").set_value(list(lineup)).run()
    app.chat_input[0].set_value("Who won the 2024 Miami Grand Prix?").run()
    assert not app.exception
    assert asked == list(lineup)
    assert [t.value for t in app.markdown].count("Lando Norris") == len(lineup)


def test_streamlit_lineup_cannot_be_emptied_and_suggestions_ask():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60).run()
    app.pills(key="lineup").set_value([]).run()
    assert not app.exception
    assert app.pills(key="lineup").value == MODEL_IDS[:2]
    assert len([b for b in app.button if b.key and b.key.startswith("try_")]) == 4


def test_dropdown_choices_cover_the_range_and_keep_prefilled_values():
    prefilled = prefill(846, 1126)["values"]
    for name, spec in FEATURE_SPECS.items():
        if spec.kind == "flag":
            continue
        choices = feature_choices(spec)
        assert choices[0] == spec.min and choices[-1] == spec.max
        offered = feature_choices(spec, prefilled[name])
        assert prefilled[name] in offered
        assert offered == sorted(offered)
        assert all(spec.min <= value <= spec.max for value in offered)
