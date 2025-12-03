# frontend.py
import streamlit as st
import requests
import json

# --- Config ---
BACKEND_URL = "http://127.0.0.1:9999/chat"

st.set_page_config(
    page_title="AI Agent Chat",
    page_icon="robot",
    layout="centered"
)

st.title("AI Agent with Real-Time Search")
st.caption("Powered by LangGraph + Groq/OpenAI + Tavily Search")

# --- Sidebar Settings ---
with st.sidebar:
    st.header("Model Settings")
    
    model_name = st.selectbox(
        "Choose Model",
        options=[
            "gpt-4o-mini",
            "gpt-4o",
            "llama3-70b-8192",
            "mixtral-8x7b-32768",
            "llama-3.3-70b-versatile"
        ],
        index=0
    )
    
    provider = st.radio("Provider", ["OpenAI", "Groq"])
    
    allow_search = st.checkbox("Enable Real-Time Web Search (Tavily)", value=True)
    
    system_prompt = st.text_area(
        "System Prompt (optional)",
        value="You are a smart, friendly, and concise AI assistant.",
        height=100
    )

# --- Initialize chat history ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- User input ---
if prompt := st.chat_input("Ask me anything..."):
    # Add user message to history
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Prepare messages for backend (only send text content)
    user_messages = [msg["content"] for msg in st.session_state.messages if msg["role"] == "user"]
    
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = requests.post(
                    BACKEND_URL,
                    json={
                        "model_name": model_name,
                        "model_provider": provider,
                        "system_prompt": system_prompt,
                        "messages": user_messages,   # full history sent
                        "allow_search": allow_search
                    },
                    timeout=60
                )

                if response.status_code == 200:
                    result = response.json()
                    reply = result["response"]
                else:
                    reply = f"Error {response.status_code}: {response.text}"

            except requests.exceptions.RequestException as e:
                reply = f"Connection error: {e}"

            st.markdown(reply)
            
            # Save assistant reply
            st.session_state.messages.append({"role": "assistant", "content": reply})

# --- Footer ---
st.markdown("---")
st.caption("Your AI agent is running locally • Fully private • Real-time search enabled when checked")