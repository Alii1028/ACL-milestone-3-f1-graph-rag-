"""Custom components of the Pit Wall design system (see DESIGN.md).

HTML and CSS only, no JavaScript. Every dynamic string goes through escape().
st.html strips inline <svg>, so drawings are embedded as SVG images with their own animations.
"""
import math
from base64 import b64encode
from html import escape
from pathlib import Path

import streamlit as st

from llm.models import BY_ID, MODEL_IDS

STYLES = Path(__file__).with_name("styles.css")

# A model keeps its colour everywhere. The set is checked for colour-blind separation on white,
# and the model name is always printed beside it. Mirrors --pw-model-N in styles.css.
MODEL_COLORS = ("#2a78d6", "#d9591f", "#a8327e")

SLOT_LABELS = {"driver": "Driver", "driver2": "Second driver", "constructor": "Team", "circuit": "Circuit",
               "race": "Race", "grand_prix": "Grand Prix", "season": "Season", "range": "Seasons",
               "grid": "Grid position", "qualifying": "Qualifying position"}

TRACK = ("M40 150C20 148 18 120 36 110L88 82C106 71 98 45 120 34C142 23 166 32 170 53C174 76 196 81 "
         "220 71L264 51C296 39 310 71 291 96L256 141C246 155 231 162 211 161Z")


def model_name(model_id):
    spec = BY_ID.get(model_id)
    return f"{spec['family']} {spec['size']}" if spec else str(model_id)


def model_slot(model_id):
    return MODEL_IDS.index(model_id) if model_id in MODEL_IDS else 0


def describe_slot(value):
    if isinstance(value, dict):
        if "start" in value:
            return f"{value['start']}–{value['end']}"
        if "name" in value:
            return f"{value['year']} {value['name']}" if "year" in value else value["name"]
    if isinstance(value, list):
        return ", ".join(describe_slot(item) for item in value)
    return str(value)


def load_styles():
    st.html(STYLES)


def brand():
    st.html('<div class="pw-brand"><span class="pw-flag" aria-hidden="true"></span>'
            '<div><strong>Pit Wall</strong><small>Formula 1 Graph-RAG</small></div></div>')


def _svg(view_box, style, body, css_class):
    """An <img> holding a self-contained animated SVG."""
    document = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{view_box}"><style>{style}'
                "@media (prefers-reduced-motion: reduce){*{animation:none!important}}</style>"
                f"{body}</svg>")
    return f'<img class="{css_class}" alt="" src="data:image/svg+xml;base64,{b64encode(document.encode()).decode()}">'


def _circuit():
    style = ("path{fill:none;stroke-linecap:round;stroke-linejoin:round}"
             ".a{stroke:#0e2621;stroke-width:16}"
             ".c{stroke:#6f8d82;stroke-width:1.2;stroke-dasharray:100;animation:draw 2s .3s ease-out both}"
             ".car{stroke:#d4f25a;stroke-width:9;stroke-dasharray:5 95;animation:lap 4.5s linear infinite}"
             "@keyframes draw{from{stroke-dashoffset:100}}@keyframes lap{to{stroke-dashoffset:-100}}")
    body = (f'<path class="a" d="{TRACK}"/><path class="c" pathLength="100" d="{TRACK}"/>'
            f'<path class="car" pathLength="100" d="{TRACK}"/>')
    return _svg("0 0 320 190", style, body, "pw-track")


def hero():
    stats = (("51,113", "graph nodes"), ("163,510", "relationships"), ("1950–2024", "race history"),
             (str(len(MODEL_IDS)), "language models"))
    items = "".join(f'<li style="--i:{i}"><b>{value}</b><span>{label}</span></li>'
                    for i, (value, label) in enumerate(stats))
    st.html(f"""
<section class="pw-hero">
  <div>
    <p class="pw-eyebrow">Race control for F1 data</p>
    <h1>Every answer,<br><span class="pw-marker">traced to the graph.</span></h1>
    <p class="pw-lede">Ask a question and watch it become a graph query. Then put one, two or three
    language models on the grid, all answering from the same facts.</p>
  </div>
  {_circuit()}
</section>
<ul class="pw-stats">{items}</ul>
""")


def start_lights(label):
    lamps = "".join(f'<i style="--i:{i}"></i>' for i in range(5))
    st.html(f'<div class="pw-lights" role="status"><span class="pw-lamps" aria-hidden="true">{lamps}</span>'
            f"<span>{escape(label)}</span></div>")


def pipeline(turn):
    """The route this question took: intent, entities, graph query, models."""
    intent = " · ".join(filter(None, (turn.get("intent"), turn.get("metric")))).replace("_", " ")
    entities = ", ".join(describe_slot(v) for k, v in (turn.get("effective_entities") or {}).items()
                         if not (k == "season" and "race" in turn["effective_entities"]))
    rows = sum(len(block.get("raw_rows", block["rows"]) or []) for block in turn["trace"])
    templates = ", ".join(block["template"] for block in turn["trace"])
    models = sum(1 for reply in turn["responses"] if reply.get("model_id"))
    steps = [("Intent", intent or "unknown"), ("Entities", entities or "none"),
             ("Graph query", f"{templates} · {rows} row{'s' if rows != 1 else ''}"),
             ("Answered by", f"{models} model{'s' if models != 1 else ''}" if models else "no model")]
    items = "".join(f'<li style="--i:{i}"><span>{name}</span><b>{escape(value)}</b></li>'
                    for i, (name, value) in enumerate(steps))
    st.html(f'<ol class="pw-flow" aria-label="How this answer was built">{items}</ol>')


def reply_header(model_id, fastest):
    badge = '<em class="pw-fastest">Fastest lap</em>' if fastest else ""
    st.html(f'<div class="pw-model" style="--model:{MODEL_COLORS[model_slot(model_id)]}"><i></i>'
            f"<b>{escape(model_name(model_id))}</b>{badge}</div>")


def telemetry(model_id, latency_ms, slowest_ms, input_tokens, output_tokens):
    """Response time as a bar (relative to the slowest model of the turn) plus token counts."""
    if latency_ms is None:
        return
    share = 100 * latency_ms / slowest_ms if slowest_ms else 100
    tokens = f"{input_tokens} in · {output_tokens} out tokens" if output_tokens is not None else ""
    st.html(f'<div class="pw-telemetry" style="--model:{MODEL_COLORS[model_slot(model_id)]}">'
            f'<div class="pw-lap-bar" aria-hidden="true"><i style="width:{share:.0f}%"></i></div>'
            f'<div class="pw-nums"><span>{latency_ms / 1000:.2f} s</span><span>{tokens}</span></div></div>')


def _dial(probability, threshold, podium):
    angle = math.pi * (1 - threshold)
    x1, y1 = 110 + 76 * math.cos(angle), 112 - 76 * math.sin(angle)
    x2, y2 = 110 + 102 * math.cos(angle), 112 - 102 * math.sin(angle)
    arc = "M21 112A89 89 0 0 1 199 112"
    style = ("path{fill:none;stroke-width:18;stroke-linecap:round}"
             f".v{{stroke:{'#d4f25a' if podium else '#9fb8ae'};animation:sweep 1.3s .2s ease-out both}}"
             "@keyframes sweep{from{stroke-dasharray:0 100}}"
             "text{fill:#fff;text-anchor:middle;font-family:system-ui,sans-serif}")
    body = (f'<path stroke="#1f4a3f" d="{arc}"/>'
            f'<path class="v" pathLength="100" stroke-dasharray="{max(probability * 100, .5):.1f} 100" d="{arc}"/>'
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#fff" stroke-width="2.5"/>'
            f'<text x="110" y="104" font-size="36" font-weight="700">{probability:.1%}</text>'
            f'<text x="110" y="126" font-size="10" style="fill:#a9c0b6">white mark = {threshold:.0%} threshold</text>')
    return _svg("0 0 220 132", style, body, "pw-dial")


def gauge(probability, threshold, podium, finish):
    verdict = "Podium predicted" if podium else "No podium predicted"
    check = ""
    if finish:
        matched = podium == (finish in ("P1", "P2", "P3"))
        outcome = "the model called it" if matched else "the model missed"
        check = f'<br><span class="pw-check">{"✓" if matched else "✗"} Finished {escape(finish)}: {outcome}</span>'
    st.html(f'<div class="pw-gauge" role="img" aria-label="Podium probability {probability:.1%}, '
            f'threshold {threshold:.0%}. {verdict}.">{_dial(probability, threshold, podium)}'
            f'<span class="pw-verdict">{verdict}</span>{check}</div>')


def contribution_bars(contributions, limit=8):
    """The strongest local SHAP contributions as diverging bars, in percentage points."""
    top = sorted(contributions, key=lambda c: abs(c["contribution"]), reverse=True)[:limit]
    scale = max((abs(c["contribution"]) for c in top), default=0) or 1
    rows = []
    for i, item in enumerate(top):
        points = item["contribution"] * 100
        value = "blank" if item["value"] is None else f"{item['value']:g}"
        direction = "up" if points >= 0 else "down"
        width = 48 * abs(item["contribution"]) / scale
        rows.append(
            f'<li style="--i:{i}"><span class="pw-name">{escape(item["label"])}'
            f"<small>value {value}</small></span>"
            f'<span class="pw-axis" aria-hidden="true"><i class="{direction}" style="--w:{width:.1f}%"></i></span>'
            f'<span class="pw-pp">{points:+.1f} pp</span></li>')
    st.html('<div class="pw-legend"><span><i style="background:var(--pw-down)"></i>Lowers the chance</span>'
            '<span><i style="background:var(--pw-up)"></i>Raises the chance</span></div>'
            f'<ul class="pw-shap">{"".join(rows)}</ul>')
