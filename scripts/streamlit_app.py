"""
Finn demo frontend.

Streamlit chat UI that hits the FastAPI backend. This is purely for the
take-home demo — the production iOS app talks directly to the API.

Run:
    streamlit run scripts/streamlit_app.py
"""
import uuid

import httpx
import streamlit as st

API_URL = "http://localhost:8000/chat"

st.set_page_config(page_title="Finn — fini wellness companion", page_icon="🌱")

st.title("🌱 Finn")
st.caption("Your fini wellness companion — fitness, nutrition, sleep, stress, habits.")

# Stable session ID per browser session.
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar: simulated user context (in prod, pulled from Firestore).
with st.sidebar:
    st.header("Demo: user context")
    st.caption(
        "In production, this is pulled from Firestore using the authenticated "
        "Firebase user ID. Here it's editable so you can see how Finn adapts."
    )
    name = st.text_input("Name", value="Red")
    goals = st.text_input("Goals (comma-separated)", value="body recomposition, better sleep")
    recent = st.text_area("Recent activity", value="3 strength sessions this week, averaged 6.5 hrs sleep")
    user_context = {
        "name": name.strip() or None,
        "goals": [g.strip() for g in goals.split(",") if g.strip()],
        "recent_activity": recent.strip() or None,
    }

    if st.button("Reset conversation"):
        st.session_state.messages = []
        st.session_state.session_id = str(uuid.uuid4())
        st.rerun()

# Render existing messages.
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            st.caption(f"Sources: {', '.join(msg['sources'])}")
        if msg.get("safety_verdict") and msg["safety_verdict"] != "ok":
            st.warning(f"Safety verdict: {msg['safety_verdict']}")

# Input.
if prompt := st.chat_input("Ask Finn about wellness..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Finn is thinking..."):
            try:
                resp = httpx.post(
                    API_URL,
                    json={
                        "session_id": st.session_state.session_id,
                        "message": prompt,
                        "user_context": user_context,
                    },
                    timeout=30.0,
                )
                resp.raise_for_status()
                data = resp.json()
                st.markdown(data["reply"])
                if data.get("sources"):
                    st.caption(f"Sources: {', '.join(data['sources'])}")
                if data.get("safety_verdict") and data["safety_verdict"] != "ok":
                    st.warning(f"Safety verdict: {data['safety_verdict']}")
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": data["reply"],
                    "sources": data.get("sources", []),
                    "safety_verdict": data.get("safety_verdict"),
                })
            except Exception as exc:
                st.error(f"Could not reach Finn: {exc}")
