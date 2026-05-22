import streamlit as st

from assistants.memory import ConversationMemory
from assistants.oss import OSSAssistant
from assistants.frontier import FrontierAssistant

import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="AI Assistant Comparison")

st.title("Dual AI Assistant System")

assistant_type = st.sidebar.selectbox(
    "Choose Assistant",
    ["Open Source", "Frontier"]
)

if "memory" not in st.session_state:
    st.session_state.memory = ConversationMemory()

if "oss" not in st.session_state:
    st.session_state.oss = OSSAssistant()

if "frontier" not in st.session_state:
    st.session_state.frontier = FrontierAssistant()


for msg in st.session_state.memory.get_history():
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


prompt = st.chat_input("Ask something...")

if prompt:

    st.session_state.memory.add_message("user", prompt)

    with st.chat_message("user"):
        st.markdown(prompt)

    history = st.session_state.memory.get_history()

    if assistant_type == "Open Source":
        response = st.session_state.oss.generate_response(
            history,
            prompt
        )
    else:
        response = st.session_state.frontier.generate_response(
            history,
            prompt
        )

    st.session_state.memory.add_message(
        "assistant",
        response
    )

    with st.chat_message("assistant"):
        st.markdown(response)
