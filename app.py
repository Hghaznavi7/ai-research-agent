import streamlit as st
from pathlib import Path
#import agent function
from agent import run_agent_with_debug_and_history, rebuild_index, DOCS_DIR #DOCS_DIR must exist in agent.py

st.set_page_config(page_title="Research Agent", page_icon="🤖")

st.title("🤖 AI Research Assistant")
st.write("Ask questions about your document.")

st.sidebar.header("📂 Knowledge Base")

uploaded = st.sidebar.file_uploader(
    "Upload .txt or .pdf files to docs/",
    type=["txt", "pdf"],
    accept_multiple_files=True
)

if uploaded:
    DOCS_DIR.mkdir(exist_ok=True)
    for f in uploaded:
        save_path = Path(DOCS_DIR) / f.name
        save_path.write_bytes(f.getvalue())

    st.sidebar.success(f"Saved {len(uploaded)} file(s) into {DOCS_DIR}/")

    # ✅ show what's actually in docs/
    st.sidebar.write("Files in docs/:", [p.name for p in Path(DOCS_DIR).iterdir()])

    # ✅ auto-rebuild immediately so the agent can see new uploads
    with st.sidebar.spinner("Rebuilding embeddings/index..."):
        rebuild_index()
    st.sidebar.success("Index rebuilt ✅")

# Keep manual rebuild too (optional)
if st.sidebar.button("Rebuild Index"):
    with st.sidebar.spinner("Rebuilding embeddings/index..."):
        rebuild_index()
    st.sidebar.success("Index rebuilt ✅")

#chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

#display past messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

#user input 
prompt = st.chat_input("Ask Something...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer, debug = run_agent_with_debug_and_history(prompt, st.session_state.messages)
        
        # --- Streaming effect (simple "type out") ---
        placeholder = st.empty()
        built = ""
        for ch in answer:
            built += ch
            placeholder.markdown(built)

# ---- Debug panel (retrieved chunks + scores) ----
        with st.expander("🔎 Retrieved chunks (debug)", expanded=False):
            st.write("Tools used:", debug.get("tools_used", []))

            hits = debug.get("retrieval_hits", [])
            if not hits:
                st.info("No retrieval hits (agent may not have used retrieve_notes).")
            else:
                for i, h in enumerate(hits, start=1):
                    st.markdown(f"**{i}. {h['source']}** — score `{h['score']:.3f}`")
                    st.write(h["text"])

    st.session_state.messages.append({"role": "assistant", "content": answer})