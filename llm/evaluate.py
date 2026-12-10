"""
Preliminary LLM evaluation on CSV facts, reusable with Neo4j.

    python -m llm.evaluate
    python -m llm.evaluate --source neo4j --version baseline
    python -m llm.evaluate --version improved

The question set is Member 2's evaluation/qa_test_set.json. Gold rows are the
rows the active retriever returns for the gold entities at evaluation time.
Calls are cached in llm/results/<version>/calls.jsonl, so a stopped run can resume.

CSV results are preliminary. They are not the official Neo4j evaluation.

Owner: Member 3 - LLM layer
"""

import argparse
import json
import time
from pathlib import Path

from evaluation.eval_retrieval import Session, entity_diff, gold_params
from retrieval.retriever import OUT_OF_SCOPE_MESSAGE, PREDICTION_MESSAGE

from .answer import answer_turn
from .csv_retriever import CsvRetriever
from .metrics import (
    answer_correctness, context_completeness, correctness,
    faithfulness, faithfulness_associations, load_surnames, mean, summarise,
)
from .models import MODEL_IDS
from .report import before_after_table, comparison_table, error_analysis, write_charts

ROOT = Path(__file__).resolve().parent.parent
TEST_SET = ROOT / "evaluation" / "qa_test_set.json"
RESULTS = ROOT / "llm" / "results"


def open_retriever(source):
    if source == "neo4j":
        from retrieval.retriever import Retriever
        return Retriever.from_config()
    return CsvRetriever()


def _load_cache(path):
    cached = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                cached[(row["id"], row["model_id"], row["prompting"])] = row
    return cached


def _rows_of(retrieval):
    rows = []
    scopes = []
    for block in (retrieval or {}).get("blocks") or []:
        if not block.get("empty"):
            rows.extend(block.get("rows") or [])
        if block.get("scope"):
            scopes.append(block["scope"])
    return rows, "\n".join(scopes)


def judge_pipeline(item, analysis, check):
    """Return (stage, detail). None means the question reached the right rows."""
    expect = item["expect"]
    if expect == "refuse":
        if analysis["intent"] != "out_of_scope" or analysis.get("low_confidence"):
            return "intent", f"expected a refusal, got {analysis['intent']}"
        return None, ""
    if expect == "clarify":
        if check.get("ok") and not check.get("clarification"):
            return "entity", "expected a clarification"
        return None, ""
    if analysis["intent"] != item["intent"]:
        return "intent", f"intent {analysis['intent']} (gold {item['intent']})"
    if item["metric"] and analysis.get("metric") not in (item["metric"], "summary"):
        return "intent", f"metric {analysis.get('metric')} (gold {item['metric']})"
    if not check.get("ok"):
        return "entity", f"unexpected clarification: {check.get('clarification')}"
    diffs = entity_diff(gold_params(item["entities"]), check.get("params") or {})
    if diffs:
        return "entity", "; ".join(diffs)
    return None, ""


def run_item(item, retriever):
    session = Session(method="rules")
    for turn in item["turns"][:-1]:
        session.turn(turn)
    analysis, check, slots = session.turn(item["turns"][-1])
    stage, detail = judge_pipeline(item, analysis, check)
    retrieval = None
    if stage is None and item["expect"] in ("answer", "empty") and check.get("ok"):
        retrieval = retriever.retrieve(analysis["intent"], check.get("metrics"), check.get("params"))
        if item["expect"] == "empty" and not retrieval.get("empty"):
            stage, detail = "query", "expected no rows"
        elif item["expect"] == "answer" and retrieval.get("empty"):
            stage, detail = "query", "template returned no rows"
    elif stage is None and item["expect"] == "refuse":
        retrieval = retriever.retrieve("out_of_scope", [], {})
    return {
        "id": item["id"], "category": item["category"], "expect": item["expect"],
        "intent_gold": item["intent"], "question": item["turns"][-1],
        "turns": item["turns"], "intent": analysis["intent"], "metric": analysis.get("metric"),
        "follow_up": analysis.get("follow_up"), "low_confidence": analysis.get("low_confidence"),
        "stage": stage, "detail": detail, "shown_answer": _shown_answer(item, stage, retrieval),
        "slots": _public_slots(slots),
        "analysis": analysis, "check": check, "retrieval": retrieval,
    }


def _shown_answer(item, stage, retrieval):
    """The sentence the user would see when no language model is called."""
    if stage:
        return ""
    if item["expect"] == "refuse":
        return (retrieval or {}).get("message") or OUT_OF_SCOPE_MESSAGE
    if item["expect"] == "prediction":
        return PREDICTION_MESSAGE
    if item["expect"] == "clarify":
        return ""
    if retrieval and retrieval.get("empty"):
        return retrieval.get("message") or ""
    return ""


def _public_slots(slots):
    shown = {}
    for key, value in (slots or {}).items():
        if isinstance(value, dict) and value.get("name"):
            shown[key] = value["name"]
        else:
            shown[key] = value
    return shown


def score_call(item_result, model_result, surnames):
    rows, scope = _rows_of(item_result["retrieval"])
    record = {
        "id": item_result["id"], "question": item_result["question"],
        "intent": item_result["intent"], "model_id": model_result.get("model_id"),
        "prompting": model_result.get("prompting"), "answer": model_result.get("answer"),
        "latency_ms": model_result.get("latency_ms"), "input_tokens": model_result.get("input_tokens"),
        "output_tokens": model_result.get("output_tokens"), "error": model_result.get("error"),
        "source": model_result.get("source"), "prompt": model_result.get("prompt"),
    }
    if model_result.get("error") or model_result.get("source") != "llm":
        record["correct"] = None
        record["faithful"] = None
        record["detail"] = model_result.get("error") or model_result.get("source")
        return record
    correct, recall = correctness(model_result.get("answer"), rows)
    faithful, detail = faithfulness(model_result.get("answer"), item_result["question"], rows, scope, surnames)
    # Original fields. The saved CSV comparison uses these and nothing else.
    record["correct"] = correct
    record["recall"] = None if recall is None else round(recall, 3)
    record["faithful"] = faithful
    record["detail"] = "" if correct and faithful else f"recall {record['recall']}; {detail}"
    asked, asked_recall = answer_correctness(model_result.get("answer"), rows, item_result.get("metric"))
    linked, link_detail = faithfulness_associations(
        model_result.get("answer"), item_result["question"], rows, scope, surnames,
    )
    record["answer_correct"] = asked
    record["answer_recall"] = None if asked_recall is None else round(asked_recall, 3)
    record["context_complete"] = context_completeness(model_result.get("answer"), rows)[0]
    record["faithful_assoc"] = linked
    record["assoc_detail"] = link_detail
    return record


def output_dir(source, version):
    """CSV results stay where they already are. Neo4j results get their own folder."""
    if source == "neo4j":
        return RESULTS / "neo4j" / version
    return RESULTS / version


def evaluate(source="csv", version="baseline", shots=("zero", "few"), model_ids=None):
    model_ids = list(model_ids or MODEL_IDS)
    items = json.loads(TEST_SET.read_text(encoding="utf-8"))["items"]
    directory = output_dir(source, version)
    directory.mkdir(parents=True, exist_ok=True)
    cache_path = directory / "calls.jsonl"
    cache = _load_cache(cache_path)
    surnames = load_surnames()
    retriever = open_retriever(source)
    handled = []
    llm_records = []
    cache_file = cache_path.open("a", encoding="utf-8")
    try:
        for item in items:
            print(f"{item['id']} {item['turns'][-1][:70]}", flush=True)
            result = run_item(item, retriever)
            result["analysis"]["_slots_full"] = _slots_for_prompt(result)
            handled.append({k: v for k, v in result.items() if k not in ("analysis", "check", "retrieval")})
            if result["stage"] or result["expect"] != "answer" or not result["retrieval"] or result["retrieval"].get("empty"):
                continue
            prompt_version = "improved" if version == "improved" else "baseline"
            for shot in shots:
                few_shot = shot == "few"
                for model_id in model_ids:
                    key = (item["id"], model_id, "few-shot" if few_shot else "zero-shot")
                    if key in cache:
                        llm_records.append(cache[key])
                        continue
                    model_result = answer_turn(
                        result["question"], result["analysis"], result["check"], result["retrieval"],
                        result["analysis"]["_slots_full"], model_id, few_shot, prompt_version,
                    )
                    if model_result.get("error"):
                        time.sleep(3)
                        model_result = answer_turn(
                            result["question"], result["analysis"], result["check"], result["retrieval"],
                            result["analysis"]["_slots_full"], model_id, few_shot, prompt_version,
                        )
                    record = score_call(result, model_result, surnames)
                    llm_records.append(record)
                    cache[key] = record
                    cache_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                    cache_file.flush()
                    print(f"  {model_id} {record['prompting']} correct={record['correct']} faithful={record['faithful']}", flush=True)
                    time.sleep(1.2)
    finally:
        cache_file.close()
        retriever.close()

    summary = summarise(llm_records)
    refusal = [row for row in handled if row["expect"] == "refuse"]
    refusal_rate = mean([1 if row["stage"] is None else 0 for row in refusal]) if refusal else None
    pipeline_ok = mean([1 if row["stage"] is None else 0 for row in handled])
    report = {
        "label": "preliminary CSV evaluation" if source == "csv" else "Neo4j evaluation",
        "source": source, "version": version, "classifier": "rules",
        "items": len(handled),
        "pipeline_success": pipeline_ok,
        "out_of_scope_refusal": refusal_rate,
        "models": summary,
    }
    (directory / "summary.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    (directory / "items.json").write_text(json.dumps(handled, indent=1, ensure_ascii=False), encoding="utf-8")
    text = [
        f"# {report['label']}",
        "",
        f"Source: `{source}`. Prompt version: `{version}`. Classifier: rules.",
        "These CSV numbers are preliminary. The official facts are the Neo4j template rows.",
        "",
        f"Pipeline items correct through retrieval: {pipeline_ok}",
        f"Out-of-scope refusal rate: {refusal_rate}",
        "",
        comparison_table(summary),
        "",
        error_analysis(handled, llm_records),
    ]
    (directory / "report.md").write_text("\n".join(text), encoding="utf-8")
    write_charts(directory, summary)
    print(comparison_table(summary))
    write_comparison()
    return report


def write_comparison():
    """Before/after note once both prompt versions have a summary."""
    base_path = RESULTS / "baseline" / "summary.json"
    improved_path = RESULTS / "improved" / "summary.json"
    if not base_path.exists() or not improved_path.exists():
        return None
    base = json.loads(base_path.read_text(encoding="utf-8"))
    improved = json.loads(improved_path.read_text(encoding="utf-8"))
    table = before_after_table(base["models"], improved["models"])
    text = "\n".join([
        "# Before and after (preliminary CSV evaluation)",
        "",
        "Same 33 questions, same retrieved CSV rows, same three models.",
        "The first run used the baseline prompt. Correctness was the weakest metric:",
        "models quoted the number the question asked for and left out the other numbers in the row.",
        "The second run adds a checklist of those row values to the prompt. Nothing in the checklist is new; it is copied from the rows.",
        "",
        table,
        "",
        "Correctness rose for every model. Faithfulness rose for gpt-oss and stayed at 0.97 for Qwen.",
        "ALLaM's faithfulness fell: when the checklist pushes it to list every value, it also invents numbers that are not in the rows.",
        "",
        "## What the misses look like",
        "",
        "Baseline answers usually kept the one number the question asked for.",
        "A career-wins row also contains races entered and the first and last season. Those were the values left out.",
        "On the checklist prompt, gpt-oss and Qwen include them.",
        "Example, Fernando Alonso career wins, Qwen zero-shot after the change:",
        "\"Fernando Alonso has won 32 races in his career. This figure covers his Grand Prix wins from 2001 to 2024, during which he entered 404 races.\"",
        "",
        "ALLaM still drops 404, and on the 2005-2009 podium question it invents the years 2006, 2007 and 2008, which are not columns in the row.",
        "The remaining gpt-oss and Qwen misses are long rows: a full podium list, a list of pit stops, or every driver who changed teams.",
        "The answer then omits one column, such as a points value or a millisecond time.",
        "",
        "These figures are preliminary. The official run is a separate folder:",
        "`python -m llm.evaluate --source neo4j --version baseline --shot both`",
        "`python -m llm.evaluate --source neo4j --version improved --shot both`",
        "Those commands write `llm/results/neo4j/` and leave these CSV files in place.",
        "",
    ])
    path = RESULTS / "before_after.md"
    path.write_text(text, encoding="utf-8")
    from .report import _svg
    series = []
    improved_by = {(row["model_id"], row["prompting"]): row for row in improved["models"]}
    for row in base["models"]:
        after = improved_by[(row["model_id"], row["prompting"])]
        label = f"{row['model_id'].split('/')[-1]} {row['prompting']}"
        series.append((label + " before", row["correctness"]))
        series.append((label + " after", after["correctness"]))
    (RESULTS / "correctness_before_after.svg").write_text(
        _svg("Correctness before and after the checklist (preliminary CSV)", series),
        encoding="utf-8",
    )
    return path


def _slots_for_prompt(result):
    """Name dicts the prompt printer already understands."""
    slots = {}
    for key, value in result["slots"].items():
        if isinstance(value, str) and key in ("driver", "driver2", "constructor", "circuit", "race"):
            slots[key] = {"name": value}
        else:
            slots[key] = value
    return slots


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate the three Groq models on the QA test set.")
    parser.add_argument("--source", choices=["csv", "neo4j"], default="csv")
    parser.add_argument("--version", default="baseline", help="prompt version and output folder name")
    parser.add_argument("--shot", choices=["zero", "few", "both"], default="both")
    args = parser.parse_args(argv)
    shots = ("zero", "few") if args.shot == "both" else (args.shot,)
    evaluate(args.source, args.version, shots)


if __name__ == "__main__":
    main()
