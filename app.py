"""Streamlit entry point for the Formula 1 Graph-RAG assistant."""
import streamlit as st

from llm.models import MODEL_IDS
from retrieval.retriever import Retriever
from session.chat import Conversation, submit
from session.podium import prepare_prediction
from session.views import manual_draft, persist, prediction_view, show_turn

CHAT = "Chat"
PREDICTION = "Podium Prediction"


@st.cache_resource
def get_retriever():
    return Retriever.from_config()


def reset():
    for key in list(st.session_state):
        del st.session_state[key]


def main():
    st.set_page_config(page_title="Formula 1 Graph-RAG", page_icon="🏁", layout="wide")
    state = st.session_state
    if "conversation" not in state:
        state.conversation = Conversation()
        state.draft = manual_draft()
    if state.pop("open_prediction", False):
        state.view = PREDICTION

    st.title("Formula 1 Graph-RAG")
    view = st.sidebar.radio("View", [CHAT, PREDICTION], key="view")
    first = st.sidebar.selectbox("Primary model", MODEL_IDS, key="first_model")
    other_models = [model for model in MODEL_IDS if model != first]
    second = st.sidebar.selectbox("Comparison model", other_models, key="second_model")
    st.sidebar.button("Reset session", on_click=reset)
    if state.get("log_failed"):
        st.sidebar.warning("A turn could not be saved to the log.")

    if view == PREDICTION:
        prediction_view(state.draft, state.conversation, first, get_retriever)
        return

    with st.sidebar.expander("Confirmed entity cache", expanded=True):
        previous = state.conversation.previous
        if previous:
            st.write("Cached intent", previous["intent"])
            if previous["metric"]:
                st.write("Cached metric", previous["metric"])
        if state.conversation.slots:
            st.json(state.conversation.slots)
        else:
            st.caption("No confirmed entities yet.")
        if state.conversation.pending:
            st.write("Pending clarification")
            st.caption(state.conversation.pending["clarification"])
    for turn in state.conversation.history:
        show_turn(turn)
    message = st.chat_input("Ask a Formula 1 question")
    if message and message.strip():
        with st.spinner("Processing your question…"):
            turn = submit(state.conversation, message.strip(), (first, second), get_retriever)
            if turn["prediction"]:
                try:
                    state.draft = {**manual_draft(), **prepare_prediction(turn["prediction"])}
                    state.open_prediction = True
                except (OSError, ValueError, AssertionError):
                    turn["status"] = "prediction_prefill_error"
                    answer = "The pre-race feature artifacts could not be loaded. Manual entry is available."
                    turn["answer"] = answer
                    turn["responses"] = [{"answer": answer}]
                    state.conversation.history[-1] = turn
        persist(turn)
        st.rerun()


if __name__ == "__main__":
    main()
