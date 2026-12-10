"""Render stored turns and the editable prediction inputs."""
import json
import re
from threading import Lock
from uuid import uuid4

import graphviz
import streamlit as st

from prediction.features import FEATURE_SPECS, FEATURES
from prediction.model import top_contributions, waterfall_figure
from . import ui
from .podium import prediction_event, score
from .turn_log import append_turn

_PLOT_LOCK = Lock()

USER_AVATAR = ":material/person:"
ASSISTANT_AVATAR = ":material/sports_score:"

# Statuses worth flagging above a reply: (badge text, icon, colour).
STATUS_BADGES = {
    "clarification": ("Needs a detail", ":material/help:", "orange"),
    "uncertain": ("Not understood", ":material/help:", "orange"),
    "refusal": ("Out of scope", ":material/block:", "gray"),
    "empty": ("No data", ":material/search_off:", "gray"),
    "database_error": ("Graph unavailable", ":material/database_off:", "red"),
    "error": ("Something went wrong", ":material/error:", "red"),
    "prediction": ("Podium prediction", ":material/trophy:", "blue"),
}

# Node fills for the subgraph drawing; all keep white text readable.
NODE_COLORS = {
    "Driver": "#c40500",
    "Constructor": "#1d4ed8",
    "Race": "#6d28d9",
    "Circuit": "#047857",
    "Season": "#a14a07",
    "Qualifying": "#0e7490",
    "PitStop": "#9d174d",
}
OTHER_NODE_COLOR = "#4b5563"

GROUP_ICONS = {
    "Grid & qualifying": ":material/grid_view:",
    "Standings before the race": ":material/leaderboard:",
    "Recent form": ":material/trending_up:",
    "Reliability": ":material/build:",
}


def _prose(text):
    """Model text as Markdown that keeps bold and lists but cannot add links, images or HTML."""
    return re.sub(r"([\\`\[\]<>$#!|~:])", r"\\\1", str(text))


def persist(record):
    try:
        append_turn(record)
    except (OSError, ValueError):
        st.session_state.log_failed = True


def _literal(value):
    return graphviz.escape(str(value))


def draw_subgraph(graph):
    drawing = graphviz.Digraph(
        graph_attr={"rankdir": "LR", "bgcolor": "transparent"},
        node_attr={"shape": "box", "style": "rounded,filled", "color": "transparent",
                   "fontcolor": "#ffffff", "fontname": "Helvetica", "margin": "0.18,0.1"},
        edge_attr={"color": "#8c928c", "fontcolor": "#3f4a45", "fontname": "Helvetica", "fontsize": "10"},
    )
    drawing_ids = {node["id"]: str(index) for index, node in enumerate(graph["nodes"])}
    for node in graph["nodes"]:
        color = next((NODE_COLORS[label] for label in node.get("labels", []) if label in NODE_COLORS),
                     OTHER_NODE_COLOR)
        drawing.node(drawing_ids[node["id"]], _literal(node["caption"]), fillcolor=color)
    for edge in graph["edges"]:
        drawing.edge(drawing_ids[edge["source"]], drawing_ids[edge["target"]], _literal(edge["type"]))
    return drawing


def _show_graph(block):
    graph = block["subgraph"]
    st.graphviz_chart(draw_subgraph(graph), alt="; ".join(graph["statements"]))
    st.markdown("**Nodes**")
    st.dataframe([{**n, "properties": json.dumps(n["properties"], ensure_ascii=False)}
                  for n in graph["nodes"]], hide_index=True,
                 column_order=("label", "caption", "key", "properties", "id"),
                 alt="Nodes in the retrieved subgraph")
    st.markdown("**Relationships**")
    st.dataframe([{**e, "properties": json.dumps(e.get("properties", {}), ensure_ascii=False)}
                  for e in graph["edges"]], hide_index=True,
                 column_order=("type", "source", "target", "properties", "id"),
                 alt="Relationships in the retrieved subgraph")
    st.code("\n".join(graph["statements"]), language="text")


def _show_trace(turn):
    blocks = turn["trace"]
    with_graph = [b for b in blocks if b.get("subgraph") and b["subgraph"]["nodes"]]
    with st.expander("Retrieval trace", icon=":material/account_tree:"):
        names = [":material/table: Results", ":material/code: Query", ":material/psychology: Interpretation"]
        if with_graph:
            names.insert(0, ":material/hub: Graph")
        tabs = st.tabs(names)
        if with_graph:
            with tabs[0]:
                for block in with_graph:
                    _show_graph(block)
        results, query, interpretation = tabs[-3:]
        with results:
            for block in blocks:
                st.markdown(f"**{block['template']}**")
                rows = block.get("raw_rows", block["rows"])
                if rows:
                    st.dataframe(rows, hide_index=True, alt=f"Rows returned by {block['template']}")
                    st.json(rows, expanded=False)
                if block["empty"]:
                    st.caption(block["message"])
        with query:
            for block in blocks:
                st.markdown(f"**{block['template']}**")
                st.code(block["cypher"], language="cypher", wrap_lines=True)
                st.caption("Parameters")
                st.json(block["params"])
                if block.get("graph_cypher_executed"):
                    st.caption("Query used for the graph drawing")
                    st.code(block["graph_cypher"], language="cypher", wrap_lines=True)
        with interpretation:
            st.markdown(f"**Detected intent:** `{turn.get('detected_intent')}`  \n"
                        f"**Resolved intent:** `{turn['intent']}`")
            st.caption("Entities found in the message")
            st.json(turn["entities"], expanded=False)
            st.caption("Entities used for the query, including remembered ones")
            st.json(turn["effective_entities"])


def _show_model_cards(turn):
    """One card per model: side by side for two or three, full width for a solo run."""
    replies = turn["responses"]
    times = [r["latency_ms"] for r in replies if r.get("latency_ms") is not None]
    timed = [r for r in replies if r.get("source") == "llm" and r.get("latency_ms") is not None]
    fastest = min(timed, key=lambda r: r["latency_ms"]) if len(timed) > 1 else None
    columns = st.columns(len(replies)) if len(replies) > 1 else [st.container()]
    for position, (column, reply) in enumerate(zip(columns, replies)):
        model_id = reply.get("requested_model_id") or reply["model_id"]
        key = f"reply_m{ui.model_slot(model_id)}_p{position}_{turn['turn_id']}"
        with column, st.container(key=key, border=True, height="stretch"):
            ui.reply_header(model_id, reply is fastest)
            st.markdown(_prose(reply["answer"]))
            if reply.get("error"):
                st.error(reply["error"], icon=":material/cloud_off:")
            ui.telemetry(model_id, reply.get("latency_ms"), max(times, default=None),
                         reply.get("input_tokens"), reply.get("output_tokens"))


def show_turn(turn, latest=False):
    with st.container(key="turn_latest" if latest else f"turn_{turn['turn_id']}"):
        with st.chat_message("user", avatar=USER_AVATAR):
            st.text(turn["user_message"])
        with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
            if turn["status"] in STATUS_BADGES:
                label, icon, color = STATUS_BADGES[turn["status"]]
                st.badge(label, icon=icon, color=color)
            if turn["trace"]:
                ui.pipeline(turn)
            if any(reply.get("model_id") for reply in turn["responses"]):
                _show_model_cards(turn)
            else:
                for reply in turn["responses"]:
                    st.markdown(_prose(reply["answer"]))
            if turn["trace"]:
                _show_trace(turn)


def manual_draft():
    return {"id": uuid4().hex, "values": dict.fromkeys(FEATURES), "source": {},
            "meta": {}, "names": {}, "finish": None, "notes": [], "result": None}


def _edited(draft, name, key):
    raw = st.session_state[key]
    draft["values"][name] = {"Yes": 1, "No": 0, "": None}[raw] if FEATURE_SPECS[name].kind == "flag" else raw
    draft["source"][name] = "edited"
    draft["result"] = None


def _number(value):
    """Dropdown label: up to four decimals, no trailing zeros."""
    return f"{round(value, 4):g}"


def feature_choices(spec, value=None):
    """Every value in the feature's valid range, one per step, plus the pre-filled value.

    Pre-race values often fall between steps. They are offered exactly, never rounded,
    so choosing a dropdown instead of typing does not change a prediction."""
    cast = int if spec.kind == "int" else float
    count = round((spec.max - spec.min) / spec.step)
    choices = [cast(round(spec.min + i * spec.step, 4)) for i in range(count + 1)]
    if value is not None:
        current = cast(value)
        choices = sorted([c for c in choices if _number(c) != _number(current)] + [current])
    return choices


def _feature_input(draft, spec, key):
    name = spec.name
    value = draft["values"][name]
    label = f"{spec.label} ({spec.unit})" if spec.unit else spec.label
    help_text = f"{spec.help} Valid range {spec.describe_range()}."
    options = {"key": key, "help": help_text, "on_change": _edited, "args": (draft, name, key)}
    if spec.kind == "flag":
        st.selectbox(label, ["", "No", "Yes"], index={None: 0, "": 0, 0: 1, 1: 2}[value],
                     format_func=lambda choice: choice or "Choose a value", **options)
        st.caption("Yes or No")
    else:
        # Built once per draft, so the list stays the same while the user changes the value.
        choices = draft.setdefault("choices", {})
        if name not in choices:
            choices[name] = [None, *feature_choices(spec, value)]
        current = None if value is None else (int if spec.kind == "int" else float)(value)
        st.selectbox(label, choices[name], index=choices[name].index(current),
                     format_func=lambda choice: "Choose a value" if choice is None else _number(choice),
                     **options)
        st.caption(f"Range {spec.describe_range()}")
    if draft["source"].get(name) == "default":
        st.caption(f"Training-median default · {value}")


def _show_result(result, finish):
    prediction = result["prediction"]
    podium = prediction["predicted_class"] == "podium"
    dial, facts = st.columns([3, 2], vertical_alignment="center")
    with dial:
        ui.gauge(prediction["probability"], prediction["threshold"], podium, finish)
    with facts:
        st.metric("Podium probability", f"{prediction['probability']:.1%}", border=True)
        st.metric("Predicted class", prediction["predicted_class"].capitalize(), border=True)
        st.metric("Actual finish", finish or "Unavailable", border=True)
    for warning in prediction["warnings"]:
        st.warning(warning, icon=":material/warning:")

    with st.container(key="panel_shap", border=True):
        st.subheader("What moved the probability", anchor=False)
        st.caption("The strongest local SHAP contributions for this driver and race, in percentage points.")
        ui.contribution_bars(prediction["contributions"])
        with st.expander("Full SHAP waterfall", icon=":material/waterfall_chart:"):
            _show_waterfall(prediction)

    with st.container(key="panel_explanation", border=True):
        st.subheader("Prediction explanation", anchor=False)
        st.caption(f"Written by {ui.model_name(result['response']['model_id'])}, "
                   "the first model in your lineup.")
        st.markdown(_prose(result["explanation"]["text"]))
        if result["explanation"]["error"]:
            st.error(result["explanation"]["error"], icon=":material/cloud_off:")
        if result["graph_available"] is False:
            st.caption("Pre-race graph facts were unavailable.")


def _show_waterfall(prediction):
    up, down = top_contributions(prediction["contributions"])
    summary = (f"Raised most by: {', '.join(c['label'] for c in up) or 'nothing'}. "
               f"Lowered most by: {', '.join(c['label'] for c in down) or 'nothing'}.")
    try:
        import matplotlib.pyplot as plt
        with _PLOT_LOCK:
            figure = waterfall_figure(prediction)
            try:
                # Wider than the default so long feature labels leave room for the bars.
                figure.set_size_inches(15, 6.5)
                figure.tight_layout()
                st.pyplot(figure, alt=summary)
            finally:
                plt.close(figure)
    except Exception:
        st.warning("The local SHAP plot could not be displayed.")


def prediction_view(draft, conversation, model_id, get_retriever):
    st.title("Podium prediction", icon=":material/trophy:", anchor=False)
    if draft["names"]:
        with st.container(horizontal=True, vertical_alignment="center"):
            for key, name in draft["names"].items():
                st.badge(name, icon=":material/person:" if key == "driver" else ":material/flag:",
                         color="gray")
            if st.button("Start manual entry", icon=":material/edit:", type="tertiary"):
                st.session_state.draft = manual_draft()
                st.rerun()
    else:
        st.caption("Enter the pre-race values below, or ask in the chat, for example "
                   "“Predict Lando Norris at the 2024 Miami Grand Prix”.")
    for note in draft["notes"]:
        st.info(note, icon=":material/info:")

    groups = list(dict.fromkeys(spec.group for spec in FEATURE_SPECS.values()))
    tabs = st.tabs([f"{GROUP_ICONS.get(group, ':material/tune:')} {group}" for group in groups])
    for tab, group in zip(tabs, groups):
        with tab:
            columns = st.columns(2)
            fields = [s for s in FEATURE_SPECS.values() if s.group == group]
            for index, spec in enumerate(fields):
                with columns[index % 2]:
                    _feature_input(draft, spec, f"feature_{draft['id']}_{spec.name}")

    if st.button("Predict", key="predict", type="primary", icon=":material/bolt:", width="stretch"):
        with st.spinner("Scoring the pre-race inputs…"):
            result = score(draft["values"], draft, model_id, get_retriever)
        draft["result"] = result
        persist({"kind": "prediction", "session_id": conversation.id, "turn_id": uuid4().hex,
                 **prediction_event(result, draft["values"])})
    result = draft["result"]
    if not result:
        return
    if result.get("errors"):
        for error in result["errors"]:
            st.error(error, icon=":material/error:")
        return
    _show_result(result, draft["finish"])
