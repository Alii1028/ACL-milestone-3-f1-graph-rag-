"""Render stored turns and the editable prediction inputs."""
import json
from threading import Lock
from uuid import uuid4

import graphviz
import streamlit as st

from prediction.features import FEATURE_SPECS, FEATURES
from prediction.model import waterfall_figure
from .podium import prediction_event, score
from .turn_log import append_turn

_PLOT_LOCK = Lock()


def persist(record):
    try:
        append_turn(record)
    except (OSError, ValueError):
        st.session_state.log_failed = True


def _literal(value):
    return graphviz.escape(str(value))


def draw_subgraph(graph):
    drawing = graphviz.Digraph(graph_attr={"rankdir": "LR"})
    drawing_ids = {node["id"]: str(index) for index, node in enumerate(graph["nodes"])}
    for node in graph["nodes"]:
        drawing.node(drawing_ids[node["id"]], _literal(node["caption"]), shape="box")
    for edge in graph["edges"]:
        drawing.edge(drawing_ids[edge["source"]], drawing_ids[edge["target"]], _literal(edge["type"]))
    return drawing


def _show_trace(turn):
    with st.expander("Retrieval trace"):
        st.write("Detected intent", turn.get("detected_intent"))
        st.write("Resolved intent", turn["intent"])
        st.write("Extracted entities")
        st.json(turn["entities"], expanded=False)
        st.write("Effective entities")
        st.json(turn["effective_entities"], expanded=False)
        for block in turn["trace"]:
            st.markdown(f"**{block['template']}**")
            st.code(block["cypher"], language="cypher")
            st.json(block["params"], expanded=False)
            if block.get("graph_cypher_executed"):
                st.code(block["graph_cypher"], language="cypher")
            rows = block.get("raw_rows", block["rows"])
            if rows:
                st.dataframe(rows, hide_index=True)
                st.json(rows, expanded=False)
            if block["empty"]:
                st.caption(block["message"])
            graph = block.get("subgraph")
            if graph and graph["nodes"]:
                st.graphviz_chart(draw_subgraph(graph))
                st.write("Nodes")
                st.dataframe([{**n, "properties": json.dumps(n["properties"], ensure_ascii=False)}
                              for n in graph["nodes"]], hide_index=True)
                st.write("Edges")
                st.dataframe([{**e, "properties": json.dumps(e.get("properties", {}), ensure_ascii=False)}
                              for e in graph["edges"]], hide_index=True)
                st.code("\n".join(graph["statements"]), language="text")


def show_turn(turn):
    with st.chat_message("user"):
        st.text(turn["user_message"])
    with st.chat_message("assistant"):
        replies = turn["responses"]
        columns = st.columns(len(replies)) if len(replies) > 1 else [st.container()]
        for column, reply in zip(columns, replies):
            with column:
                if reply.get("model_id"):
                    st.markdown(f"**{reply['model_id']}**")
                st.text(reply["answer"])
                if reply.get("error"):
                    st.error(reply["error"])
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


def prediction_view(draft, conversation, model_id, get_retriever):
    st.header("Podium Prediction")
    if draft["names"]:
        st.write(" · ".join(draft["names"].values()))
        if st.button("Start manual entry"):
            st.session_state.draft = manual_draft()
            st.rerun()
    for note in draft["notes"]:
        st.info(note)

    groups = dict.fromkeys(spec.group for spec in FEATURE_SPECS.values())
    for group in groups:
        with st.expander(group, expanded=True):
            columns = st.columns(2)
            fields = [s for s in FEATURE_SPECS.values() if s.group == group]
            for index, spec in enumerate(fields):
                name = spec.name
                key = f"feature_{draft['id']}_{name}"
                value = draft["values"][name]
                label = f"{spec.label} ({spec.unit})" if spec.unit else spec.label
                help_text = f"{spec.help} Valid range {spec.describe_range()}."
                options = {"key": key, "help": help_text, "on_change": _edited, "args": (draft, name, key)}
                with columns[index % 2]:
                    if spec.kind == "flag":
                        st.selectbox(label, ["", "No", "Yes"],
                                     index={None: 0, "": 0, 0: 1, 1: 2}[value],
                                     format_func=lambda choice: choice or "Choose a value", **options)
                    else:
                        cast = int if spec.kind == "int" else float
                        st.number_input(label, value=None if value is None else cast(value),
                                        step=cast(spec.step), placeholder="Enter a value", **options)
                    if draft["source"].get(name) == "default":
                        st.markdown(f":gray[Training-median default · {value}]")

    if st.button("Predict", type="primary"):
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
            st.error(error)
        return
    prediction = result["prediction"]
    left, middle, right = st.columns(3)
    left.metric("Podium probability", f"{prediction['probability']:.1%}")
    middle.metric("Predicted class", prediction["predicted_class"].capitalize())
    right.metric("Actual finish", draft["finish"] or "Unavailable")
    st.caption(f"Decision threshold {prediction['threshold']:.0%}")
    for warning in prediction["warnings"]:
        st.warning(warning)
    plot, wording = st.columns(2)
    with plot:
        st.subheader("Local SHAP contributions")
        try:
            import matplotlib.pyplot as plt
            with _PLOT_LOCK:
                figure = waterfall_figure(prediction)
                try:
                    st.pyplot(figure)
                finally:
                    plt.close(figure)
        except Exception:
            st.warning("The local SHAP plot could not be displayed.")
    with wording:
        st.subheader("Prediction explanation")
        st.caption(result["response"]["model_id"])
        st.text(result["explanation"]["text"])
        if result["explanation"]["error"]:
            st.error(result["explanation"]["error"])
        if result["graph_available"] is False:
            st.caption("Pre-race graph facts were unavailable.")
