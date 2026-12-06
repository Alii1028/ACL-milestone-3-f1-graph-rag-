"""
End-to-end evaluation of question answering up to the retrieved rows, with error analysis.

    python -m evaluation.eval_retrieval                     # embedding classifier (deployed)
    python -m evaluation.eval_retrieval --method rules      # rule baseline
    python -m evaluation.eval_retrieval --answers answers.jsonl   # also score LLM answers (Member 3)

For every item of evaluation/qa_test_set.json the earlier turns build a session cache, then the
last turn runs: analyze -> cache merge -> check_required -> retrieve. Gold facts are the rows of
the correct template run with the gold entities *now* (not hand-written numbers).

Each failure is assigned to the first stage that went wrong:
    intent         wrong intent or metric (or refused / not refused wrongly)
    entity         wrong or missing entity, missed or unneeded clarification
    query          template error, or rows differ from gold although intent and entities are right
    misread        (with --answers) the answer misses the key value of the rows
    hallucination  (with --answers) the answer contains a number not in the rows or the question

Results: printed report + evaluation/results/qa_eval_<method>.json and .md

Owner: Member 2 - Graph retrieval
"""

import argparse
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

from preprocessing.entities import _gaz
from preprocessing.pipeline import analyze, check_required
from retrieval.retriever import Retriever, RetrievalError
from retrieval.templates import get_template

HERE = Path(__file__).resolve().parent
TEST_SET = HERE / "qa_test_set.json"
RESULTS = HERE / "results"
STAGES = ["intent", "entity", "query", "misread", "hallucination"]


# --------------------------------------------------------------------------- #
# Session cache (the merge rules agreed in the Member 1 team notes; Member 4's
# session/ module should give the same behaviour)
# --------------------------------------------------------------------------- #
class Session:
    def __init__(self, method="embedding"):
        self.method = method
        self.slots = {}
        self.previous = None

    def _context(self):
        years = None
        if "season" in self.slots:
            years = (self.slots["season"], self.slots["season"])
        elif "range" in self.slots:
            years = (self.slots["range"]["start"], self.slots["range"]["end"])
        ids = {"driver": [self.slots[k]["id"] for k in ("driver", "driver2") if k in self.slots]}
        for k in ("constructor", "circuit"):
            if k in self.slots:
                ids[k] = [self.slots[k]["id"]]
        return years, ids

    def turn(self, message):
        years, ids = self._context()
        a = analyze(message, years, ids, self.previous, method=self.method)
        intent, metric = a["intent"], a["metric"]
        if intent == "out_of_scope":            # out-of-domain does not clear the cache
            return a, {"ok": True, "params": {}, "metrics": [], "clarification": None}, dict(self.slots)
        if a["follow_up"]:
            merged = dict(self.slots)
        else:
            merged = {k: v for k, v in self.slots.items() if k in a["entities"]["pronouns"]
                      or (k == "driver2" and "driver" in a["entities"]["pronouns"])}
        named = a["named_slots"]
        if "driver" in named:
            merged.pop("driver", None)
            merged.pop("driver2", None)
        if "season" in named or "range" in named:
            merged.pop("season", None)
            merged.pop("range", None)
        if "race" in named:
            merged.pop("race", None)
            merged.pop("grand_prix", None)
        for slot in named:
            merged.pop(slot, None)
        merged.update(a["slots"])
        check = check_required(intent, metric, merged, a["entities"])
        self.slots = merged
        self.previous = {"intent": intent, "metric": metric}
        return a, check, merged


# --------------------------------------------------------------------------- #
# Gold
# --------------------------------------------------------------------------- #
def _ref_index(table):
    return {v["ref"]: k for k, v in _gaz()[table].items()}


def gold_params(entities):
    g = _gaz()
    drivers, teams, circuits = _ref_index("drivers"), _ref_index("constructors"), _ref_index("circuits")
    races = {f"{v['year']} {v['name']}": k for k, v in g["races"].items()}
    p = {}
    if "driver" in entities:
        p["driverId"] = drivers[entities["driver"]]
    if "driver2" in entities:
        p["driverId2"] = drivers[entities["driver2"]]
    if "constructor" in entities:
        p["constructorId"] = teams[entities["constructor"]]
    if "circuit" in entities:
        p["circuitId"] = circuits[entities["circuit"]]
    if "race" in entities:
        p["raceId"] = races[entities["race"]]
        race_year = g["races"][p["raceId"]]["year"]       # naming a race names its season (to_params)
        p["year"] = p["start_year"] = p["end_year"] = race_year
    if "season" in entities:
        p["year"] = p["start_year"] = p["end_year"] = entities["season"]
    if "range" in entities:
        p["start_year"], p["end_year"] = entities["range"]
        p["year1"], p["year2"] = entities["range"]
    if "grid" in entities:
        p["grid"] = entities["grid"]
    return p


ENTITY_KEYS = ["driverId", "driverId2", "constructorId", "circuitId", "raceId", "start_year", "end_year"]


def entity_diff(gold, system):
    """Differences on the entity parameters (driver pair compared as a set)."""
    diffs = []
    gd = {gold.get("driverId"), gold.get("driverId2")} - {None}
    sd = {system.get("driverId"), system.get("driverId2")} - {None}
    if gd != sd:
        diffs.append(f"drivers {sorted(sd)} != gold {sorted(gd)}")
    for k in ENTITY_KEYS[2:]:
        if gold.get(k) != system.get(k):
            diffs.append(f"{k}={system.get(k)} (gold {gold.get(k)})")
    return diffs


# --------------------------------------------------------------------------- #
# LLM answer checks (heuristic; Member 3 owns the full answer metrics)
# --------------------------------------------------------------------------- #
NUM = re.compile(r"(?<![\w.])-?\d+(?:[.,]\d+)?")


def _numbers(text):
    out = set()
    for n in NUM.findall(str(text)):
        n = n.replace(",", "")
        try:
            out.add(round(float(n), 2))
        except ValueError:
            pass
    return out


def check_answer(answer, question, rows, params):
    allowed = set()
    for row in rows:
        for v in row.values():
            allowed |= _numbers(json.dumps(v) if isinstance(v, (list, dict)) else v)
            if isinstance(v, float):
                allowed |= {round(v, 1), round(v, 0), round(v * 100, 1), round(v * 100, 0)}
    allowed |= _numbers(question) | _numbers(json.dumps(params)) | set(range(0, 6))
    extra = sorted(_numbers(answer) - allowed)
    key = None
    if rows:
        last_col = list(rows[0])[-1]
        key = rows[0][last_col]
    key_ok = key is None or not isinstance(key, (int, float)) or round(float(key), 2) in _numbers(answer) \
        or round(float(key) * 100, 1) in _numbers(answer)
    if extra:
        return "hallucination", f"numbers not in the context: {extra}"
    if not key_ok:
        return "misread", f"key value {key} missing from the answer"
    return None, None


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def evaluate(method="embedding", answers=None):
    items = json.loads(TEST_SET.read_text(encoding="utf-8"))["items"]
    retriever = Retriever.from_config()
    results = []
    for item in items:
        session = Session(method)
        started = time.perf_counter()
        for message in item["turns"][:-1]:
            session.turn(message)
        a, check, merged = session.turn(item["turns"][-1])
        latency = (time.perf_counter() - started) * 1000
        res = {"id": item["id"], "category": item["category"], "tags": item["tags"],
               "question": " | ".join(item["turns"]), "expect": item["expect"],
               "gold_intent": item["intent"], "gold_metric": item["metric"],
               "intent": a["intent"], "metric": a["metric"], "follow_up": a["follow_up"],
               "low_confidence": a["low_confidence"], "clarification": check.get("clarification"),
               "params": check.get("params", {}), "stage": None, "detail": "", "latency_ms": round(latency, 1)}
        gp = gold_params(item["entities"])
        res["gold_params"] = gp
        expect = item["expect"]

        def fail(stage, detail):
            res["stage"], res["detail"] = stage, detail

        if expect == "refuse":
            if a["intent"] != "out_of_scope" or a["low_confidence"]:
                fail("intent", f"expected a refusal, got {a['intent']}"
                     + (" (low confidence: asks to rephrase)" if a["low_confidence"] else ""))
        elif expect == "clarify":
            if check.get("ok") and not check.get("clarification"):
                fail("entity", f"expected a clarification question, got intent {a['intent']} with "
                               f"params {check.get('params')}")
        elif a["intent"] != item["intent"]:
            fail("intent", f"intent {a['intent']} (gold {item['intent']})")
        elif item["metric"] and a["metric"] != item["metric"] and a["metric"] != "summary":
            fail("intent", f"metric {a['metric']} (gold {item['metric']})")
        elif not check.get("ok"):
            fail("entity", f"unexpected clarification: {check.get('clarification')}")
        elif expect == "prediction":
            diffs = entity_diff(gp, check["params"])
            if gp.get("grid") is not None and check["params"].get("grid") != gp["grid"]:
                diffs.append(f"grid={check['params'].get('grid')} (gold {gp['grid']})")
            if diffs:
                fail("entity", "; ".join(diffs))
        else:
            diffs = entity_diff(gp, check["params"])
            template = get_template(item["intent"], item["metric"])
            try:
                gold_block = retriever.run_template(template, gp)
                sys_metrics = check["metrics"] if a["metric"] != "summary" else [item["metric"]]
                sys_out = retriever.retrieve(a["intent"], sys_metrics, check["params"])
                sys_block = next((b for b in sys_out["blocks"] if b["metric"] == item["metric"]), None)
            except RetrievalError as exc:
                fail("query", str(exc))
                results.append(res)
                continue
            res["gold_rows"] = gold_block["rows"]
            res["rows"] = sys_block["rows"] if sys_block else []
            res["template"] = template.name
            if diffs:
                fail("entity", "; ".join(diffs))
            elif sys_block is None:
                fail("query", "the gold metric's template was not run")
            elif sys_block["rows"] != gold_block["rows"]:
                used = {k: (check["params"].get(k), gp.get(k)) for k in template.params_used
                        if check["params"].get(k) != gp.get(k)}
                fail("entity" if used else "query",
                     f"rows differ from gold; extra/different parameters {used}" if used else "rows differ from gold")
            elif expect == "empty" and not gold_block["empty"]:
                fail("query", "expected an empty result but the template returned rows")
            elif expect == "answer" and gold_block["empty"]:
                fail("query", "gold template returned no rows")
            if answers and res["stage"] is None and expect == "answer":
                for model, text in answers.get(item["id"], {}).items():
                    stage, detail = check_answer(text, " ".join(item["turns"]), res["rows"], check["params"])
                    res.setdefault("answers", {})[model] = {"answer": text, "stage": stage, "detail": detail}
        res["correct"] = res["stage"] is None
        results.append(res)
    retriever.close()
    return results


def load_answers(path):
    """JSONL lines {"id": "QA01", "model": "...", "answer": "..."} -> {id: {model: answer}}"""
    out = defaultdict(dict)
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            out[rec["id"]][rec["model"]] = rec["answer"]
    return out


def report(results, method):
    n = len(results)
    ok = sum(r["correct"] for r in results)
    lines = [f"# QA retrieval evaluation ({method})", "",
             f"Items: {n} | correct end-to-end up to retrieval: {ok}/{n} ({ok / n:.1%})", ""]
    by_cat = defaultdict(list)
    for r in results:
        by_cat[r["category"]].append(r)
    lines += ["| Category | Items | Correct |", "|---|---|---|"]
    for cat, rs in by_cat.items():
        lines.append(f"| {cat} | {len(rs)} | {sum(x['correct'] for x in rs)} |")
    stages = Counter(r["stage"] for r in results if r["stage"])
    lines += ["", "## Failures by stage", ""]
    lines += [f"- **{s}**: {stages.get(s, 0)}" for s in STAGES[:3]]
    llm = Counter(v["stage"] for r in results for v in r.get("answers", {}).values() if v["stage"])
    if any(r.get("answers") for r in results):
        lines += [f"- **{s}** (LLM answers): {llm.get(s, 0)}" for s in STAGES[3:]]
    for stage in STAGES[:3]:
        bad = [r for r in results if r["stage"] == stage]
        if bad:
            lines += ["", f"### {stage} errors", ""]
            for r in bad:
                lines.append(f"- {r['id']} `{r['question']}` -> {r['detail']}")
    llm_bad = [(r, m, v) for r in results for m, v in r.get("answers", {}).items() if v["stage"]]
    if llm_bad:
        lines += ["", "### LLM answer errors", ""]
        for r, m, v in llm_bad:
            lines.append(f"- {r['id']} [{m}] {v['stage']}: {v['detail']} -- \"{v['answer'][:160]}\"")
    lat = sorted(r["latency_ms"] for r in results)
    lines += ["", f"Median preprocessing + retrieval latency per item: {lat[len(lat) // 2]:.0f} ms"]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--method", choices=["embedding", "rules"], default="embedding")
    parser.add_argument("--answers", help="JSONL of LLM answers to also score")
    args = parser.parse_args()
    results = evaluate(args.method, load_answers(args.answers) if args.answers else None)
    text = report(results, args.method)
    print(text)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"qa_eval_{args.method}.json").write_text(json.dumps(results, indent=1, ensure_ascii=False))
    (RESULTS / f"qa_eval_{args.method}.md").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
