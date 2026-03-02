# AI Research Agent (RAG + Memory)

A Streamlit-based AI assistant that answers questions using your uploaded documents (PDF/TXT) with Retrieval-Augmented Generation (RAG), tool-calling, and conversational memory — plus a debug panel that shows retrieved chunks and similarity scores.

## Features
- **PDF + TXT ingestion** (upload via UI)
- **Semantic retrieval (Embeddings + FAISS)** for relevant context
- **Tool-calling agent** (retrieval + sentiment tool)
- **Conversational memory** (multi-turn follow-ups like “rewrite it shorter”)
- **Guardrails** (won’t guess if the knowledge base doesn’t contain the answer)
- **Debug transparency**: view retrieved chunks + scores

## How it works (Architecture)
1. User asks a question in the Streamlit UI  
2. Agent retrieves relevant chunks from uploaded docs (vector search)  
3. LLM generates a grounded answer using retrieved context + conversation memory  
4. UI displays answer + sources + optional debug view

## Demo (add screenshots)
Create an `assets/` folder and add screenshots:
- `assets/ui.png` (chat UI)
- `assets/debug.png` (retrieval panel)

![UI](assets/ui.png)
![Retrieval Debug](assets/debug.png)