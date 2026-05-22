import streamlit as st
import requests
import uuid

BACKEND_URL = "http://backend:8000"

st.set_page_config(page_title="Enterprise Policy Assistant")
st.title("Enterprise Policy & Compliance Assistant")

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Sidebar: document upload
with st.sidebar:
    st.header("Upload Policy Document")
    uploaded_file = st.file_uploader("Choose a PDF/DOCX/TXT", type=["pdf", "docx", "txt"])
    if uploaded_file:
        with st.spinner("Ingesting..."):
            resp = requests.post(
                f"{BACKEND_URL}/upload",
                files={"file": (uploaded_file.name, uploaded_file.getvalue())}
            )
            if resp.status_code == 200:
                st.success(f"Document ingested ({resp.json()['chunks']} chunks)")
            else:
                st.error("Upload failed")

# Chat input
if prompt := st.chat_input("Ask a question about policies..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            resp = requests.post(
                f"{BACKEND_URL}/chat",
                json={"session_id": st.session_state.session_id, "message": prompt}
            )
            if resp.status_code == 200:
                answer = resp.json()["response"]
            else:
                answer = "Sorry, an error occurred."
        st.markdown(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})