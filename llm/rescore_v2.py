"""
Score the saved answers again with the split metrics.

Reads llm/results/<version>/calls.jsonl and does not change it.
Writes summary_v2.json and metric_comparison.md beside the original summary.

The original `correct` and `faithful` fields stay the context-completeness
score and the original faithfulness score.

    python -m llm.rescore_v2

Owner: Member 3 - LLM layer
"""

import json
from pathlib import Path

from .evaluate import RESULTS, run_item
from .metrics import (
    answer_correctness,
    context_completeness,
    faithfulness,
    faithfulness_associations,
    load_surnames,
    mean,
)
ROOT = Path(__file__).resolve().parent.parent
TEST_SET = ROOT / "evaluation" / "qa_test_set.json"


def _rows_of(retrieval):
    rows, scopes = [], []
    for block in (retrieval or {}).get("blocks") or []:
        if not block.get("empty"):
            rows.extend(block.get("rows") or [])
        if block.get("scope"):
            scopes.append(block["scope"])
    return rows, "\n".join(scopes)


def _facts(version):
    """Rows for every question that already has a saved model answer."""
    from .csv_retriever import CsvRetriever

    items = {item["id"]: item for item in json.loads(TEST_SET.read_text(encoding="utf-8"))["items"]}
    calls = RESULTS / version / "calls.jsonl"
    needed = []
    for line in calls.read_text(encoding="utf-8").splitlines():
        if line.strip():
            needed.append(json.loads(line)["id"])
    retriever = CsvRetriever()
    found = {}
    try:
        for item_id in sorted(set(needed)):
            result = run_item(items[item_id], retriever)
            found[item_id] = (_rows_of(result["retrieval"]), result.get("metric"))
    finally:
        retriever.close()
    return found


def rescore(version):
    path = RESULTS / version / "calls.jsonl"
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    facts = _facts(version)
    surnames = load_surnames()
    scored = []
    for record in records:
        (rows, scope), metric = facts[record["id"]]
        answer = record.get("answer")
        question = record.get("question")
        asked, asked_recall = answer_correctness(answer, rows, metric)
        complete, _ = context_completeness(answer, rows)
        original_faithful, _ = faithfulness(answer, question, rows, scope, surnames)
        linked, link_detail = faithfulness_associations(answer, question, rows, scope, surnames)
        scored.append({
            "id": record["id"],
            "question": question,
            "model_id": record.get("model_id"),
            "prompting": record.get("prompting"),
            "answer_correct": asked,
            "answer_recall": None if asked_recall is None else round(asked_recall, 3),
            "context_complete": complete,
            "faithful_original": original_faithful,
            "faithful_assoc": linked,
            "assoc_detail": link_detail,
            "stored_correct": record.get("correct"),
            "stored_faithful": record.get("faithful"),
        })
    (RESULTS / version / "scores_v2.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in scored),
        encoding="utf-8",
    )
    summary = _summarise(scored)
    payload = {
        "label": "preliminary CSV evaluation, split metrics",
        "version": version,
        "note": "Original summary.json is unchanged. context_complete is that original correctness.",
        "models": summary,
    }
    (RESULTS / version / "summary_v2.json").write_text(
        json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8",
    )
    return payload


def _summarise(records):
    groups = {}
    for record in records:
        groups.setdefault((record["model_id"], record["prompting"]), []).append(record)
    rows = []
    for (model_id, prompting), group in sorted(groups.items()):
        rows.append({
            "model_id": model_id,
            "prompting": prompting,
            "n": len(group),
            "answer_correctness": mean([1 if item["answer_correct"] else 0 for item in group if item["answer_correct"] is not None]),
            "context_completeness": mean([1 if item["context_complete"] else 0 for item in group if item["context_complete"] is not None]),
            "faithfulness_original": mean([1 if item["faithful_original"] else 0 for item in group if item["faithful_original"] is not None]),
            "faithfulness_associations": mean([1 if item["faithful_assoc"] else 0 for item in group if item["faithful_assoc"] is not None]),
        })
    return rows


def write_report(baseline, improved):
    def table(summary):
        lines = [
            "| Model | Prompting | Answer correctness | Context completeness | Faithfulness (original) | Faithfulness (associations) |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for row in summary:
            lines.append(
                f"| `{row['model_id']}` | {row['prompting']} | {row['answer_correctness']} | "
                f"{row['context_completeness']} | {row['faithfulness_original']} | {row['faithfulness_associations']} |"
            )
        return "\n".join(lines)

    text = "\n".join([
        "# Split metrics (preliminary CSV evaluation)",
        "",
        "The original files `summary.json` and `calls.jsonl` are unchanged.",
        "Context completeness is the original correctness: every number and name in the row.",
        "Answer correctness only requires the columns that answer the question.",
        "Faithfulness (associations) still rejects extra numbers and extra surnames, and also rejects a number tied to the wrong person or the wrong metric.",
        "",
        "## Baseline prompt",
        "",
        table(baseline["models"]),
        "",
        "## Checklist prompt",
        "",
        table(improved["models"]),
        "",
        "These figures use the answers already saved from the CSV runs.",
        "They are not the official Neo4j evaluation.",
        "",
    ])
    path = RESULTS / "metric_comparison.md"
    path.write_text(text, encoding="utf-8")
    return path


def main():
    baseline = rescore("baseline")
    improved = rescore("improved")
    path = write_report(baseline, improved)
    print(path)


if __name__ == "__main__":
    main()
