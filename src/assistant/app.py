import streamlit as st
from nl_query import ask_assistant, get_db_snapshot

st.set_page_config(page_title="AI Insight 360 Assistant", layout="centered")
st.title("AI Insight 360 — Analytics Assistant")
st.caption("Ask questions about model rankings, anomalies, latency, and cost forecasts.")

with st.sidebar:
    st.subheader("Live DB Snapshot")
    if st.button("Refresh Snapshot"):
        st.cache_data.clear()
    st.code(get_db_snapshot(), language="text")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Why is gpt-4o ranked #1?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Querying PostgreSQL..."):
            try:
                reply = ask_assistant(prompt)
            except Exception as e:
                reply = (
                    "**Offline Demo Mode (No OpenAI API Key Configured)**\n\n"
                    "Live PostgreSQL snapshot is active in the sidebar.\n\n"
                    "_Add a valid `OPENAI_API_KEY` in `.env` or switch `nl_query.py` to local Ollama for full natural-language replies._"
                )
        st.markdown(reply)
    st.session_state.messages.append({"role": "assistant", "content": reply})

