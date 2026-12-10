"""
LLM-layer tests that do not need Neo4j or a live Groq call.

    python -m pytest tests/test_llm.py -v

Owner: Member 3 - LLM layer
"""

from retrieval.retriever import OUT_OF_SCOPE_MESSAGE, PREDICTION_MESSAGE, describe

from llm.answer import REPHRASE, answer_all, answer_turn
from llm.metrics import correctness, faithfulness
from llm.client import API_ERROR, LLMCallError, parse_env_text
from llm.models import MODEL_IDS
from llm.prompts import build_messages


def _analysis(intent="driver_performance", metric="wins", low_confidence=False, follow_up=False):
    return {
        "intent": intent,
        "metric": metric,
        "follow_up": follow_up,
        "low_confidence": low_confidence,
        "entities": {"drivers": [{"id": "1", "name": "Lewis Hamilton"}]},
    }


def _check(ok=True, clarification=None):
    return {"ok": ok, "clarification": clarification, "params": {"driverId": "1"}, "metrics": ["wins"]}


def _rows():
    return {
        "intent": "driver_performance",
        "empty": False,
        "refused": False,
        "message": None,
        "blocks": [{
            "template": "driver_wins",
            "metric": "wins",
            "description": "Number of Grand Prix wins of a driver.",
            "columns": ["Driver", "Wins", "Races_Entered"],
            "rows": [{"Driver": "Lewis Hamilton", "Wins": 11, "Races_Entered": 17}],
            "empty": False,
            "message": None,
            "scope": "A win is an official finishing position of 1 in a Grand Prix.",
        }],
    }


def _slots():
    return {"driver": {"id": "1", "name": "Lewis Hamilton"}, "season": 2020}


def test_env_parser_ignores_spaces_and_quotes():
    values = parse_env_text("GROQ_API_KEY = 'abc'\n# comment\n\nOTHER=x")
    assert values["GROQ_API_KEY"] == "abc"
    assert values["OTHER"] == "x"


def test_prompt_has_persona_context_and_task_and_no_cypher():
    messages = build_messages(
        "How many wins did Hamilton have in 2020?",
        "driver_performance", "wins", _rows(), slots=_slots(), few_shot=False,
    )
    assert messages[0]["role"] == "system" and messages[0]["content"].startswith("Persona")
    user = messages[1]["content"]
    assert user.startswith("Context")
    assert "\nTask\n" in user
    assert "How many wins did Hamilton have in 2020?" in user
    assert "Lewis Hamilton" in user
    assert '"Wins": 11' in user
    assert "Example 1" not in user
    assert "MATCH" not in user
    assert "CYPHER" not in user.upper()


def test_few_shot_adds_examples_zero_shot_does_not():
    few = build_messages("Q", "driver_performance", "wins", _rows(), slots=_slots(), few_shot=True)
    zero = build_messages("Q", "driver_performance", "wins", _rows(), slots=_slots(), few_shot=False)
    assert "Example 1" in few[0]["content"]
    assert "Example Driver" in few[0]["content"]
    assert "Example 1" not in zero[0]["content"]
    assert "Example 1" not in few[1]["content"]
    assert "mention every one of them" in few[1]["content"]
    assert "Answer only this question: Q" in few[1]["content"]


def test_clarification_is_shown_unchanged_and_skips_the_model(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("the model must not be called")

    monkeypatch.setattr("llm.answer.complete", boom)
    question = "Which Lewis Hamilton do you mean: Lewis Hamilton or Duncan Hamilton?"
    result = answer_turn("Hamilton", _analysis(), _check(ok=False, clarification=question))
    assert result["answer"] == question
    assert result["source"] == "clarification"
    assert result["prompt"] is None
    assert result["model_id"] is None


def test_low_confidence_asks_for_a_rephrase(monkeypatch):
    monkeypatch.setattr("llm.answer.complete", lambda *a, **k: (_ for _ in ()).throw(AssertionError("called")))
    result = answer_turn(
        "hmm",
        _analysis(intent="out_of_scope", metric=None, low_confidence=True),
        _check(),
    )
    assert result["answer"] == REPHRASE
    assert result["source"] == "clarification"


def test_out_of_scope_uses_the_refusal_and_skips_the_model(monkeypatch):
    monkeypatch.setattr("llm.answer.complete", lambda *a, **k: (_ for _ in ()).throw(AssertionError("called")))
    retrieval = {"intent": "out_of_scope", "blocks": [], "empty": True, "refused": True,
                 "message": OUT_OF_SCOPE_MESSAGE}
    result = answer_turn("What is the weather?", _analysis(intent="out_of_scope", metric=None), _check(), retrieval)
    assert result["answer"] == OUT_OF_SCOPE_MESSAGE
    assert result["source"] == "refusal"
    assert result["prompt"] is None


def test_empty_results_are_not_sent_to_the_model(monkeypatch):
    monkeypatch.setattr("llm.answer.complete", lambda *a, **k: (_ for _ in ()).throw(AssertionError("called")))
    message = "The knowledge graph has no classified winner for that race."
    retrieval = {"intent": "race_facts", "blocks": [{"empty": True, "message": message, "rows": []}],
                 "empty": True, "refused": False, "message": message}
    result = answer_turn("Who won?", _analysis(intent="race_facts", metric="winner"), _check(), retrieval)
    assert result["answer"] == message
    assert result["source"] == "empty"


def test_prediction_is_routed_without_calling_the_model(monkeypatch):
    monkeypatch.setattr("llm.answer.complete", lambda *a, **k: (_ for _ in ()).throw(AssertionError("called")))
    result = answer_turn(
        "Predict Norris at the 2024 Miami Grand Prix",
        _analysis(intent="podium_prediction", metric=None),
        _check(),
        {"intent": "podium_prediction", "blocks": [], "empty": True, "refused": False, "message": PREDICTION_MESSAGE},
    )
    assert result["answer"] == PREDICTION_MESSAGE
    assert result["source"] == "prediction"


def test_api_failure_returns_the_rows_and_only_the_connection_error(monkeypatch):
    def fail(*args, **kwargs):
        raise LLMCallError("provider said the key is invalid: gsk_secret")

    monkeypatch.setattr("llm.answer.complete", fail)
    retrieval = _rows()
    result = answer_turn("How many wins?", _analysis(), _check(), retrieval, _slots(), model_id=MODEL_IDS[0])
    assert result["error"] == API_ERROR
    assert result["answer"] == describe(retrieval)
    assert "Wins: 11" in result["answer"]
    assert result["source"] == "fallback"
    assert result["prompt"][0]["content"].startswith("Persona")
    assert "gsk_secret" not in str(result)


def test_successful_call_returns_tokens_and_the_model_id(monkeypatch):
    def fake_complete(messages, model_id):
        return {
            "answer": "Lewis Hamilton won 11 races in 2020.",
            "model_id": model_id,
            "latency_ms": 12.5,
            "input_tokens": 100,
            "output_tokens": 9,
        }

    monkeypatch.setattr("llm.answer.complete", fake_complete)
    result = answer_turn("How many wins?", _analysis(), _check(), _rows(), _slots(),
                         model_id=MODEL_IDS[1], few_shot=True)
    assert result["answer"] == "Lewis Hamilton won 11 races in 2020."
    assert result["model_id"] == MODEL_IDS[1]
    assert result["prompting"] == "few-shot"
    assert result["latency_ms"] == 12.5
    assert result["input_tokens"] == 100
    assert result["output_tokens"] == 9
    assert result["source"] == "llm"
    assert result["error"] is None


def test_answer_all_calls_each_model_on_the_same_rows(monkeypatch):
    seen = []

    def fake_complete(messages, model_id):
        seen.append((model_id, messages))
        return {"answer": f"from {model_id}", "model_id": model_id,
                "latency_ms": 1.0, "input_tokens": 10, "output_tokens": 2}

    monkeypatch.setattr("llm.answer.complete", fake_complete)
    results = answer_all("How many wins?", _analysis(), _check(), _rows(), _slots(), few_shot=False)
    assert [r["model_id"] for r in results] == MODEL_IDS
    assert len({id(messages) for _, messages in seen}) == 1 or all(m == seen[0][1] for _, m in seen)
    assert len(results) == 3


def test_answer_all_does_not_call_models_for_a_clarification(monkeypatch):
    monkeypatch.setattr("llm.answer.complete", lambda *a, **k: (_ for _ in ()).throw(AssertionError("called")))
    results = answer_all("Hamilton", _analysis(), _check(ok=False, clarification="Which driver do you mean?"))
    assert len(results) == 1
    assert results[0]["answer"] == "Which driver do you mean?"


def test_improved_prompt_lists_the_row_numbers_and_baseline_does_not():
    rows = _rows()
    baseline = build_messages("How many wins?", "driver_performance", "wins", rows, prompt_version="baseline")
    improved = build_messages("How many wins?", "driver_performance", "wins", rows, prompt_version="improved")
    assert "Checklist" not in baseline[1]["content"]
    assert "Checklist" in improved[1]["content"]
    assert "11" in improved[1]["content"].split("Checklist", 1)[1]


def test_answer_correctness_ignores_columns_the_question_did_not_ask():
    from llm.metrics import answer_correctness, context_completeness, faithfulness_associations
    rows = [{"Driver": "Lewis Hamilton", "Wins": 11, "Races_Entered": 17, "First_Season": 2020}]
    short = "Lewis Hamilton won 11 races."
    assert answer_correctness(short, rows, "wins")[0] is True
    assert context_completeness(short, rows)[0] is False
    assert answer_correctness("Lewis Hamilton won 10 races.", rows, "wins")[0] is False
    swapped = "Valtteri Bottas won 11 races."
    rows_two = rows + [{"Driver": "Valtteri Bottas", "Wins": 5, "Races_Entered": 16}]
    ok, detail = faithfulness_associations(swapped, "Who won more?", rows_two, "", {"Hamilton", "Bottas"})
    assert ok is False and "11" in detail
    misnamed = faithfulness_associations(
        "Lewis Hamilton scored 17 points.", "How many wins?", rows, "", {"Hamilton"},
    )
    assert misnamed[0] is False and "Races_Entered" in misnamed[1]
    career = "Fernando Alonso won 32 of 404 races from 2001 to 2024."
    career_rows = [{"Driver": "Fernando Alonso", "Wins": 32, "Races_Entered": 404, "First_Season": 2001, "Last_Season": 2024}]
    year_ok, year_detail = faithfulness_associations(career, "How many wins?", career_rows, "", {"Alonso"})
    assert year_ok is True, year_detail


def test_neo4j_shaped_rows_do_not_open_the_csv_adapter(monkeypatch):
    """Member 4 passes Member 2's retrieval dict straight into the LLM layer."""
    def refuse(*args, **kwargs):
        raise AssertionError("the CSV adapter should not be opened")
    monkeypatch.setattr("llm.csv_retriever.CsvRetriever", refuse)
    retrieval = {
        "intent": "driver_performance",
        "blocks": [{
            "template": "driver_wins",
            "metric": "wins",
            "description": "Number of Grand Prix wins of a driver.",
            "rows": [{"Driver": "Lewis Hamilton", "Wins": 11}],
            "empty": False,
            "scope": "A win is an official finishing position of 1 in a Grand Prix.",
            "cypher": "MATCH (d:Driver) RETURN d",
        }],
        "empty": False,
        "refused": False,
    }
    messages = build_messages(
        "How many wins did Hamilton have in 2020?",
        "driver_performance", "wins", retrieval, slots=_slots(), prompt_version="improved",
    )
    assert "Lewis Hamilton" in messages[1]["content"]
    assert "MATCH" not in messages[1]["content"]
    monkeypatch.setattr("llm.answer.complete", lambda *a, **k: {
        "answer": "Lewis Hamilton won 11 races.", "model_id": "allam-2-7b",
        "latency_ms": 1.0, "input_tokens": 5, "output_tokens": 4,
    })
    result = answer_turn(
        "How many wins?", _analysis(), _check(), retrieval, _slots(), "allam-2-7b", False, "baseline",
    )
    assert result["source"] == "llm"
    assert result["answer"] == "Lewis Hamilton won 11 races."


def test_correctness_and_faithfulness_use_only_the_rows():
    rows = [{"Driver": "Lewis Hamilton", "Wins": 11, "Races_Entered": 17}]
    assert correctness("Lewis Hamilton won 11 of 17 races.", rows)[0] is True
    assert correctness("Lewis Hamilton won 10 races.", rows)[0] is False
    assert faithfulness("Lewis Hamilton won 11 of 17 races.", "How many wins?", rows, "", {"Hamilton", "Bottas"})[0] is True
    faithful, detail = faithfulness("Lewis Hamilton and Bottas won 11 races.", "How many wins?", rows, "", {"Hamilton", "Bottas"})
    assert faithful is False and "Bottas" in detail
    role = faithfulness("The driver who started won 11 races.", "How many wins?", rows, "", {"Driver", "Hamilton"})
    assert role[0] is True


def test_follow_up_entities_from_the_cache_are_in_the_prompt():
    messages = build_messages(
        "And in 2020?", "driver_performance", "wins", _rows(),
        slots=_slots(), follow_up=True, few_shot=False,
    )
    text = messages[1]["content"]
    assert "Follow-up: yes" in text
    assert "Lewis Hamilton" in text
    assert "season: 2020" in text
