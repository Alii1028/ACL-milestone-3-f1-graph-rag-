"""
Comparison tables, SVG charts and the error notes for the LLM evaluation.

Owner: Member 3 - LLM layer
"""

from collections import defaultdict
from pathlib import Path


def _bar(value):
    if value is None:
        return "n/a"
    return f"{value:.3f}" if isinstance(value, float) and value <= 1 else str(value)


def comparison_table(summary):
    lines = ["| Model | Prompting | Items | Correctness | Faithfulness | Mean latency ms | Mean input tokens | Mean output tokens | API errors |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in summary:
        lines.append(
            f"| `{row['model_id']}` | {row['prompting']} | {row['n']} | {_bar(row['correctness'])} | "
            f"{_bar(row['faithfulness'])} | {row['mean_latency_ms']} | {row['mean_input_tokens']} | "
            f"{row['mean_output_tokens']} | {row['api_errors']} |"
        )
    return "\n".join(lines)


def _svg(title, series):
    """series: list of (label, value 0-1). One horizontal bar chart."""
    width, row_h, left = 760, 28, 280
    height = 40 + row_h * max(1, len(series))
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
             f'<text x="8" y="18" font-family="Segoe UI, sans-serif" font-size="14">{title}</text>']
    for index, (label, value) in enumerate(series):
        y = 32 + index * row_h
        length = int((value or 0) * 420)
        parts.append(f'<text x="8" y="{y + 14}" font-family="Segoe UI, sans-serif" font-size="12">{label}</text>')
        parts.append(f'<rect x="{left}" y="{y}" width="{length}" height="16" fill="#2f6f4e"/>')
        shown = "n/a" if value is None else f"{value:.0%}"
        parts.append(f'<text x="{left + length + 8}" y="{y + 13}" font-family="Segoe UI, sans-serif" font-size="12">{shown}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def write_charts(directory, summary):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    faith = [(f"{row['model_id'].split('/')[-1]} {row['prompting']}", row["faithfulness"]) for row in summary]
    correct = [(f"{row['model_id'].split('/')[-1]} {row['prompting']}", row["correctness"]) for row in summary]
    (directory / "faithfulness.svg").write_text(_svg("Faithfulness (preliminary CSV run)", faith), encoding="utf-8")
    (directory / "correctness.svg").write_text(_svg("Correctness (preliminary CSV run)", correct), encoding="utf-8")


def error_analysis(scored_items, llm_records):
    """Group pipeline failures and LLM failures, with a few examples each."""
    lines = ["## Error analysis", ""]
    stages = defaultdict(list)
    for item in scored_items:
        if item.get("stage"):
            stages[item["stage"]].append(item)
    if not stages:
        lines.append("No preprocessing or retrieval failures on this run.")
    for stage, items in stages.items():
        lines.append(f"### {stage} ({len(items)})")
        for item in items[:6]:
            lines.append(f"- {item['id']} `{item['question']}`: {item.get('detail')}")
        lines.append("")
    llm_bad = [row for row in llm_records if row.get("correct") is False or row.get("faithful") is False]
    lines.append(f"### LLM misses ({len(llm_bad)})")
    for row in llm_bad[:12]:
        kind = "missed a fact" if row.get("correct") is False else "added a fact"
        if row.get("correct") is False and row.get("faithful") is False:
            kind = "missed a fact and added a fact"
        lines.append(f"- {row['id']} [{row['model_id']} {row['prompting']}] {kind}: {row.get('detail')}")
    lines.append("")
    return "\n".join(lines)


def before_after_table(baseline_summary, improved_summary):
    """Same models and prompting styles, baseline prompt against the checklist prompt."""
    improved = {(row["model_id"], row["prompting"]): row for row in improved_summary}
    lines = [
        "| Model | Prompting | Correctness before | Correctness after | Faithfulness before | Faithfulness after |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in baseline_summary:
        after = improved.get((row["model_id"], row["prompting"]))
        if not after:
            continue
        lines.append(
            f"| `{row['model_id']}` | {row['prompting']} | {_bar(row['correctness'])} | "
            f"{_bar(after['correctness'])} | {_bar(row['faithfulness'])} | {_bar(after['faithfulness'])} |"
        )
    return "\n".join(lines)

