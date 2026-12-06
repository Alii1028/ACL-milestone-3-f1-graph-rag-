"""
Run the driver-and-race explanation cases (evaluation/prediction_cases.json).

    python -m evaluation.eval_prediction                 # fixed-wording explanation (no LLM)
    python -m evaluation.eval_prediction --prompts       # also print every explanation prompt

For each case: probability, class at the Milestone 1 threshold, actual outcome, the strongest
positive / negative SHAP contributions, the pre-race graph facts used, the explanation, its
fidelity (share of the top-3 local contributions it names) and any causal wording.
To score LLM explanations, pass a client: evaluate(generate=llm_call) from Python (Member 3).

Results: printed + evaluation/results/prediction_eval.json and .md

Owner: Member 2 - Graph retrieval / prediction
"""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from preprocessing.entities import _gaz
from prediction import causal_flags, fidelity, predict_and_explain, prefill
from retrieval.retriever import Retriever

HERE = Path(__file__).resolve().parent
CASES = HERE / "prediction_cases.json"
RESULTS = HERE / "results"


def resolve(case):
    g = _gaz()
    drivers = {v["ref"]: k for k, v in g["drivers"].items()}
    races = {f"{v['year']} {v['name']}": k for k, v in g["races"].items()}
    return drivers[case["driver"]], races[case["race"]]


def evaluate(generate=None, few_shot=False):
    cases = json.loads(CASES.read_text(encoding="utf-8"))["cases"]
    out = []
    with Retriever.from_config() as retriever:
        for case in cases:
            row = {"id": case["id"], "mode": case["mode"], "why": case["why"]}
            if case["mode"] == "chat":
                driver_id, race_id = resolve(case)
                form = prefill(driver_id, race_id, {"grid": case.get("grid")} if case.get("grid") else {})
                values, meta = form["values"], form["meta"]
                row.update(driver=case["driver"], race=case["race"],
                           user_fields=[k for k, v in form["source"].items() if v == "user"])
            else:
                values, meta = case["values"], {}
            res = predict_and_explain(values, meta, retriever, generate=generate, few_shot=few_shot)
            if not res["ok"]:
                row.update(refused=True, errors=res["errors"])
                out.append(row)
                continue
            p, expl = res["prediction"], res["explanation"]
            row.update(
                refused=False,
                grid=values["grid_model"],
                probability=p["probability"],
                predicted=p["predicted_class"],
                actual=None if res["actual"] is None else res["actual"]["Finish"],
                actual_podium=meta.get("actual_podium"),
                up=[(c["label"], c["contribution"]) for c in res["context"]["positive"]],
                down=[(c["label"], c["contribution"]) for c in res["context"]["negative"]],
                facts=[b["template"] for b in res["context"]["facts"] if not b["empty"]],
                explanation=expl["text"],
                source=expl["source"],
                fidelity=round(fidelity(expl["text"], p), 2),
                causal=causal_flags(expl["text"]),
                prompt=expl["messages"][1]["content"],
            )
            out.append(row)
    return out


def report(rows):
    lines = ["# Podium prediction explanation cases", "",
             "| Case | Driver / race | Grid | Probability | Predicted | Actual finish | Fidelity | Causal words |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["refused"]:
            lines.append(f"| {r['id']} | {r['why']} | - | refused | - | - | - | - |")
            continue
        who = f"{r.get('driver', 'manual')} {r.get('race', '')}".strip()
        lines.append(f"| {r['id']} | {who} | {r['grid']} | {r['probability']:.3f} | {r['predicted']} | "
                     f"{r['actual'] or '-'} | {r['fidelity']:.2f} | {', '.join(r['causal']) or 'none'} |")
    scored = [r for r in rows if not r["refused"] and r.get("actual_podium") is not None]
    hits = sum((r["predicted"] == "podium") == bool(r["actual_podium"]) for r in scored)
    lines += ["", f"Chat cases with a known outcome: {hits}/{len(scored)} classified correctly "
                  f"(threshold 0.19). Fidelity is the share of the 3 largest local contributions the "
                  f"explanation names.", ""]
    for r in rows:
        lines.append(f"## {r['id']} - {r['why']}")
        if r["refused"]:
            lines += ["Refused, no probability returned:", *[f"- {e}" for e in r["errors"]], ""]
            continue
        lines += [f"- pushed up: " + ", ".join(f"{l} ({c:+.3f})" for l, c in r["up"]),
                  f"- pushed down: " + ", ".join(f"{l} ({c:+.3f})" for l, c in r["down"]),
                  f"- graph facts used: {', '.join(r['facts']) or 'none'}",
                  f"- explanation ({r['source']}): {r['explanation']}", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--prompts", action="store_true", help="print every explanation prompt")
    parser.add_argument("--few-shot", action="store_true")
    args = parser.parse_args()
    rows = evaluate(few_shot=args.few_shot)
    text = report(rows)
    print(text)
    if args.prompts:
        for r in rows:
            if not r["refused"]:
                print(f"\n===== prompt {r['id']} =====\n{r['prompt']}")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "prediction_eval.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    (RESULTS / "prediction_eval.md").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
