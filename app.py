"""Streamlit entry point for the Formula 1 Graph-RAG assistant."""
import streamlit as st

from llm.models import MODEL_IDS
from retrieval.retriever import Retriever
from session import ui
from session.chat import Conversation, submit
from session.podium import prepare_prediction
from session.views import (ASSISTANT_AVATAR, USER_AVATAR, manual_draft, persist, prediction_view,
                           show_turn)

CHAT = "Chat"
PREDICTION = "Podium Prediction"
VIEW_LABELS = {CHAT: ":material/forum: Ask the graph", PREDICTION: ":material/trophy: Podium predictor"}
MODES = {1: "Solo run: one model answers.", 2: "Head to head: two models, same facts.",
         3: "Full grid: all three models, same facts."}

# (icon, title, question)
SUGGESTIONS = (
    (":material/emoji_events:", "Season stats", "How many podiums did Charles Leclerc get in 2022?"),
    (":material/flag:", "Race result", "Who won the 2024 Miami Grand Prix?"),
    (":material/person_search:", "Which Schumacher?", "How many wins did Schumacher get?"),
    (":material/query_stats:", "Predict a podium", "Predict Lando Norris at the 2024 Miami Grand Prix"),
)


@st.cache_resource
def get_retriever():
    return Retriever.from_config()


def reset():
    for key in list(st.session_state):
        del st.session_state[key]


def queue(question):
    st.session_state.queued = question


def keep_one_model():
    """The lineup can hold one to three models, never none."""
    if st.session_state.lineup:
        st.session_state.last_lineup = st.session_state.lineup
    else:
        st.session_state.lineup = st.session_state.last_lineup
        st.toast("At least one model has to stay on the grid.", icon=":material/info:")


def show_memory(conversation):
    """What a follow-up question will reuse."""
    with st.expander("Conversation memory", icon=":material/memory:", expanded=bool(conversation.slots)):
        if conversation.slots:
            st.markdown("  \n".join(f"**{ui.SLOT_LABELS.get(key, key)}:** {ui.describe_slot(value)}"
                                    for key, value in conversation.slots.items()))
        else:
            st.caption("Nothing yet. Follow-up questions reuse the drivers, races and seasons you mention.")
        previous = conversation.previous
        if previous:
            topic = " · ".join(filter(None, (previous["intent"], previous["metric"])))
            st.caption(f"Last topic: {topic.replace('_', ' ')}")
        if conversation.pending:
            st.warning(conversation.pending["clarification"], icon=":material/help:")


def show_welcome():
    ui.hero()
    columns = st.columns(2)
    for index, (icon, title, question) in enumerate(SUGGESTIONS):
        columns[index % 2].button(f"**{title}**  \n{question}", key=f"try_{index}", icon=icon,
                                  width="stretch", on_click=queue, args=(question,))


def chat_view(state, models):
    typed = st.chat_input("Ask a Formula 1 question", submit_mode="disable")
    message = (state.pop("queued", None) or typed or "").strip()
    history = state.conversation.history
    welcome = st.empty()
    if not history and not message:
        with welcome.container():
            show_welcome()
        return
    for index, turn in enumerate(history):
        show_turn(turn, latest=index == len(history) - 1 and not message)
    if not message:
        return

    with st.chat_message("user", avatar=USER_AVATAR):
        st.text(message)
    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
        ui.start_lights(f"Lights out for {len(models)} model{'s' if len(models) > 1 else ''}…")
        turn = submit(state.conversation, message, models, get_retriever)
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


def main():
    st.set_page_config(page_title="Pit Wall · Formula 1 Graph-RAG", page_icon=":material/sports_score:",
                       layout="wide")
    ui.load_styles()
    state = st.session_state
    if "conversation" not in state:
        state.conversation = Conversation()
        state.draft = manual_draft()
        state.lineup = MODEL_IDS[:2]
        state.last_lineup = MODEL_IDS[:2]
    if state.pop("open_prediction", False):
        state.view = PREDICTION

    with st.sidebar:
        ui.brand()
        view = st.radio("View", [CHAT, PREDICTION], format_func=VIEW_LABELS.get, key="view",
                        label_visibility="collapsed")
        st.pills("Models on the grid", MODEL_IDS, selection_mode="multi", format_func=ui.model_name,
                 key="lineup", on_change=keep_one_model, help="Pick one, two or all three.", wrap=True)
        # Keep the models in their fixed order, whatever order they were clicked in.
        models = tuple(model for model in MODEL_IDS if model in state.lineup)
        st.caption(MODES[len(models)])
        if view == CHAT:
            show_memory(state.conversation)
        st.button("Reset session", on_click=reset, icon=":material/restart_alt:", width="stretch")
        if state.get("log_failed"):
            st.warning("A turn could not be saved to the log.")

    if view == PREDICTION:
        prediction_view(state.draft, state.conversation, models[0], get_retriever)
    else:
        chat_view(state, models)


if __name__ == "__main__":
    main()
