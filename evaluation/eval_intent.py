"""
Evaluate intent classification (rule-based vs embedding) and entity extraction
on the labelled test set evaluation/intent_test_set.csv.

    python -m evaluation.eval_intent                  # both approaches
    python -m evaluation.eval_intent --method rules   # rule baseline only (no model needed)

Reports, for each approach: accuracy, macro F1, per-intent precision / recall / F1,
intent + metric accuracy, ms per message, the confusion matrix and every mistake.
Confusion matrices are also saved as evaluation/confusion_<approach>.png
(skipped if matplotlib is not installed). Entity extraction is scored per slot.

Test set columns: question, intent, metric (blank for podium_prediction /
out_of_scope; "summary" for general questions), driver, driver2 (driverRef;
"AMBIGUOUS" = a clarification question is expected), constructor (constructorRef),
circuit (circuitRef), race ("<year> <Grand Prix name>"), season, start_year,
end_year, grid, qualifying. Blank = not mentioned.

Owner: Member 1 - Intent classification and entity extraction
"""

import argparse
import csv
import time
from pathlib import Path

from preprocessing.entities import _gaz, extract_entities
from preprocessing.intents import INTENT_LABELS
from preprocessing.rule_classifier import classify_rules

HERE = Path(__file__).resolve().parent
TEST_SET = HERE / "intent_test_set.csv"
SHORT = {"driver_performance": "drv_perf", "constructor_performance": "team_perf",
         "head_to_head": "h2h", "race_facts": "race", "qualifying_grid": "quali",
         "pit_stops": "pits", "season_history": "season", "driver_profile": "profile",
         "podium_prediction": "predict", "out_of_scope": "oos"}


def load_test_set(path=TEST_SET):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


# --------------------------------------------------------------------------- #
# Intent metrics
# --------------------------------------------------------------------------- #
def per_intent_scores(gold, pred):
    rows = {}
    for label in INTENT_LABELS:
        tp = sum(g == label and p == label for g, p in zip(gold, pred))
        fp = sum(g != label and p == label for g, p in zip(gold, pred))
        fn = sum(g == label and p != label for g, p in zip(gold, pred))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows[label] = {"precision": precision, "recall": recall, "f1": f1, "support": tp + fn}
    return rows


def confusion(gold, pred):
    idx = {label: i for i, label in enumerate(INTENT_LABELS)}
    m = [[0] * len(INTENT_LABELS) for _ in INTENT_LABELS]
    for g, p in zip(gold, pred):
        m[idx[g]][idx[p]] += 1
    return m


def print_confusion(m):
    names = [SHORT[label] for label in INTENT_LABELS]
    width = max(len(n) for n in names) + 1
    print("gold \\ predicted".ljust(width + 2) + "".join(n.rjust(width) for n in names))
    for name, row in zip(names, m):
        print(name.ljust(width + 2) + "".join((str(v) if v else ".").rjust(width) for v in row))


def save_confusion_png(m, title, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print(f"(matplotlib not installed - {path.name} not saved)")
        return
    names = [SHORT[label] for label in INTENT_LABELS]
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(m, cmap="Blues")
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted intent")
    ax.set_ylabel("True intent")
    ax.set_title(title)
    top = max(max(row) for row in m) or 1
    for i, row in enumerate(m):
        for j, v in enumerate(row):
            if v:
                ax.text(j, i, v, ha="center", va="center", color="white" if v > top / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path.relative_to(HERE.parent)}")


def evaluate(name, classify, rows, entities):
    gold, pred, metric_ok, metric_n, mistakes = [], [], 0, 0, []
    start = time.perf_counter()
    results = [classify(row["question"], ents) for row, ents in zip(rows, entities)]
    ms = (time.perf_counter() - start) / len(rows) * 1000
    for row, r in zip(rows, results):
        gold_metric = row["metric"] or None
        gold.append(row["intent"])
        pred.append(r["intent"])
        if r["intent"] == row["intent"]:
            metric_n += 1
            metric_ok += r["metric"] == gold_metric
            if r["metric"] != gold_metric:
                mistakes.append(f"  metric  {row['question']!r}: {r['metric']} (want {gold_metric})")
        else:
            mistakes.append(f"  intent  {row['question']!r}: {r['intent']}/{r['metric']} "
                            f"(want {row['intent']}/{gold_metric})" +
                            (f" [by {r['decided_by']}]" if "decided_by" in r else ""))
    acc = sum(g == p for g, p in zip(gold, pred)) / len(gold)
    scores = per_intent_scores(gold, pred)
    macro_f1 = sum(s["f1"] for s in scores.values()) / len(scores)
    full = sum(r["intent"] == row["intent"] and r["metric"] == (row["metric"] or None)
               for row, r in zip(rows, results)) / len(rows)

    print(f"\n{'=' * 70}\n{name}\n{'=' * 70}")
    print(f"Intent accuracy      : {acc:.1%} ({sum(g == p for g, p in zip(gold, pred))}/{len(gold)})")
    print(f"Macro F1             : {macro_f1:.3f}")
    print(f"Intent + metric      : {full:.1%}  (metric right on {metric_ok}/{metric_n} correct intents)")
    print(f"Time per message     : {ms:.1f} ms")
    print(f"\n{'intent':26}{'precision':>10}{'recall':>8}{'f1':>7}{'n':>4}")
    for label, s in scores.items():
        print(f"{label:26}{s['precision']:>10.2f}{s['recall']:>8.2f}{s['f1']:>7.2f}{s['support']:>4}")
    print("\nConfusion matrix:")
    m = confusion(gold, pred)
    print_confusion(m)
    print(f"\nMistakes ({len(mistakes)}):")
    print("\n".join(mistakes) or "  none")
    save_confusion_png(m, f"{name} - accuracy {acc:.1%}", HERE / f"confusion_{name.split()[0].lower()}.png")
    return {"accuracy": acc, "macro_f1": macro_f1, "full": full, "ms": ms}


# --------------------------------------------------------------------------- #
# Entity extraction
# --------------------------------------------------------------------------- #
def predicted_slots(ents):
    g = _gaz()
    drivers = {g["drivers"][d["id"]]["ref"] for d in ents["drivers"]}
    if ents["ambiguous"].get("driver"):
        drivers.add("AMBIGUOUS")
    race = f"{ents['race']['year']} {ents['race']['name']}" if ents["race"] else ""
    rng = ents["range"] or {}
    return {
        "drivers": drivers,
        "constructor": g["constructors"][ents["constructor"]["id"]]["ref"] if ents["constructor"] else "",
        "circuit": g["circuits"][ents["circuit"]["id"]]["ref"] if ents["circuit"] else "",
        "race": race,
        "years": (str(ents["season"] or ""), str(rng.get("start", "")), str(rng.get("end", ""))),
        "grid": "" if ents["grid"] is None else str(ents["grid"]),
        "qualifying": "" if ents["qualifying"] is None else str(ents["qualifying"]),
    }


def evaluate_entities(rows, entities):
    slots = ["drivers", "constructor", "circuit", "race", "years", "grid", "qualifying"]
    found = {s: [0, 0] for s in slots}   # [correct, expected]
    extra = {s: 0 for s in slots}        # extracted when nothing was expected
    all_ok, mistakes = 0, []
    for row, ents in zip(rows, entities):
        p = predicted_slots(ents)
        gold = {
            "drivers": {d for d in (row["driver"], row["driver2"]) if d},
            "constructor": row["constructor"], "circuit": row["circuit"], "race": row["race"],
            "years": (row["season"], row["start_year"], row["end_year"]),
            "grid": row["grid"], "qualifying": row["qualifying"],
        }
        row_ok = True
        for s in slots:
            expected = gold[s] if s != "years" else any(gold[s]) and gold[s]
            got = p[s] if s != "years" else any(p[s]) and p[s]
            if s == "circuit" and not expected and gold["race"]:
                continue  # "Monaco 2019" names the race; a circuit found as well is fine
            if expected:
                found[s][1] += 1
                if got == expected:
                    found[s][0] += 1
                else:
                    row_ok = False
                    mistakes.append(f"  {s:11} {row['question']!r}: got {got or '-'} (want {expected})")
            elif got:
                extra[s] += 1
                row_ok = False
                mistakes.append(f"  {s:11} {row['question']!r}: got {got} (want nothing)")
        all_ok += row_ok

    print(f"\n{'=' * 70}\nEntity extraction\n{'=' * 70}")
    print(f"Questions with every slot right: {all_ok}/{len(rows)} ({all_ok / len(rows):.1%})")
    print(f"\n{'slot':12}{'correct':>9}{'expected':>10}{'accuracy':>10}{'spurious':>10}")
    total_c = total_e = 0
    for s in slots:
        c, e = found[s]
        total_c, total_e = total_c + c, total_e + e
        print(f"{s:12}{c:>9}{e:>10}{(c / e if e else 1):>10.1%}{extra[s]:>10}")
    print(f"{'all':12}{total_c:>9}{total_e:>10}{total_c / total_e:>10.1%}{sum(extra.values()):>10}")
    print(f"\nMistakes ({len(mistakes)}):")
    print("\n".join(mistakes) or "  none")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["both", "rules", "embedding"], default="both")
    args = parser.parse_args()

    rows = load_test_set()
    counts = {}
    for row in rows:
        counts[row["intent"]] = counts.get(row["intent"], 0) + 1
    print(f"Test set: {len(rows)} questions, " + ", ".join(f"{SHORT[k]} {v}" for k, v in counts.items()))

    entities = [extract_entities(row["question"]) for row in rows]
    summary = {}
    if args.method in ("both", "rules"):
        summary["Rules"] = evaluate("Rules (baseline)", lambda q, e: classify_rules(q, e), rows, entities)
    if args.method in ("both", "embedding"):
        from preprocessing.embedding_classifier import classify_embedding, get_classifier
        t = time.perf_counter()
        get_classifier()
        print(f"\nEmbedding model loaded in {time.perf_counter() - t:.1f} s")
        summary["Embedding"] = evaluate("Embedding (all-MiniLM-L6-v2 + rule fallback)",
                                        lambda q, e: classify_embedding(q, e), rows, entities)
    evaluate_entities(rows, entities)

    if len(summary) > 1:
        print(f"\n{'=' * 70}\nComparison\n{'=' * 70}")
        print(f"{'approach':12}{'accuracy':>10}{'macro F1':>10}{'intent+metric':>15}{'ms/msg':>8}")
        for name, s in summary.items():
            print(f"{name:12}{s['accuracy']:>10.1%}{s['macro_f1']:>10.3f}{s['full']:>15.1%}{s['ms']:>8.1f}")


if __name__ == "__main__":
    main()
