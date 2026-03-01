# agent.py
from pypdf import PdfReader
from pathlib import Path
import numpy as np
import faiss

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage

load_dotenv()

# ---------- Config ----------
DOCS_DIR = Path("docs")  # folder containing your .txt files
EMBED_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"   # change if you're using something else
TOP_K = 4

# --- Debug / state ---
LAST_DEBUG = {"retrieval_hits": [], "tools_used": []}

def read_document(file_path: Path) -> str:
    """Read text from .txt files or PDF files"""

    if file_path.suffix.lower() == ".txt":
        return file_path.read_text(encoding="utf-8")
    
    elif file_path.suffix.lower() == ".pdf":
        reader = PdfReader(str(file_path))
        text = ""
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        return text
    else:
        return ""

def rebuild_index():
    """Rebuild embeddings + FAISS index from files in DOCS_DIR"""
    global doc_chunks, X, index

    doc_chunks = []

    for p in DOCS_DIR.iterdir():
        if p.suffix.lower() not in [".txt", ".pdf"]:
            continue

        text = read_document(p)
        print("INDEXING:", p.name, "| chars:", len(text or ""))

        if not text or not text.strip():
            continue

        for c in chunk_text(text):
            doc_chunks.append({"source": p.name, "text": c})

    print("TOTAL CHUNKS:", len(doc_chunks))

    if not doc_chunks:
        raise RuntimeError("No .txt files foudn in ./docs")
    
    text = [d["text"] for d in doc_chunks]
    vectors = emb.embed_documents(text)
    X = np.array(vectors, dtype="float32")

    faiss.normalize_L2(X)
    index = faiss.IndexFlatIP(X.shape[1])
    index.add(X)


# ---------- LLM + Embeddings ----------
llm = ChatOpenAI(model=CHAT_MODEL, temperature=0.2)
emb = OpenAIEmbeddings(model=EMBED_MODEL)

# ---------- Chunking ----------
def chunk_text(text: str, chunk_size: int = 600, overlap: int = 120):
    chunks = []
    i = 0
    while i < len(text):
        chunk = text[i:i+chunk_size]
        if chunk.strip():
            chunks.append(chunk)
        i += max(1, chunk_size - overlap)
    return chunks

# ---------- Build Vector Index ----------
rebuild_index()

def vector_retrieve(query: str, k: int = TOP_K):
    qv = emb.embed_query(query)
    q = np.array([qv], dtype="float32")
    faiss.normalize_L2(q)

    scores, ids = index.search(q, k)
    results = []
    for score, idx in zip(scores[0], ids[0]):
        if idx == -1:
            continue
        results.append({
            "score": float(score),
            "source": doc_chunks[idx]["source"],
            "text": doc_chunks[idx]["text"]
        })
    return results

@tool
def retrieve_notes(query: str) -> str:
    """Semantic search over local docs using embeddings + FAISS."""
    global LAST_DEBUG
    hits = vector_retrieve(query, k=TOP_K)
    LAST_DEBUG["retrieval_hits"] = hits
    LAST_DEBUG["tools_used"].append("retrieve_notes")

    if not hits:
        return "NO_RELEVANT_DOCS_FOUND"

    out = []
    for h in hits:
        excerpt = h["text"].strip().replace("\n", " ")
        out.append(f"SOURCE: {h['source']} | score={h['score']:.3f}\n{excerpt}")
    return "\n\n---\n\n".join(out)

# ---------- Sentiment (simple prompt-based) ----------
# NOTE: This doesn't depend on your notebook anymore.
# If you want to reuse your existing analyze_sentiment(), tell me and I’ll wire it in.
@tool
def classify_sentiment(text: str) -> str:
    """Classify sentiment as Positive, Neutral, or Negative."""
    global LAST_DEBUG
    LAST_DEBUG["tools_used"].append("classify_sentiment")

    r = llm.invoke([
        SystemMessage(content="Output exactly one word: Positive, Neutral, or Negative."),
        HumanMessage(content=f"Text: {text}\nAnswer:")
    ])
    ans = r.content.strip().split()[0].capitalize()
    if ans not in {"Positive", "Neutral", "Negative"}:
        ans = "Neutral"
    return ans

# ---------- Agent ----------
tools = [retrieve_notes, classify_sentiment]
llm_with_tools = llm.bind_tools(tools)

SYSTEM = SystemMessage(content=(
    "You are a research agent.\n"
    "Use retrieve_notes when the question needs facts/definitions from the docs folder.\n"
    "Use classify_sentiment only when asked to classify sentiment.\n"
    "If retrieve_notes was used, end your answer with: Sources: <comma-separated filenames>.\n"
    "Be concise."
))

def run_agent(user_text: str) -> str:
    messages = [SYSTEM, HumanMessage(content=user_text)]

    ai = llm_with_tools.invoke(messages)
    messages.append(ai)

    # Tool execution
    if getattr(ai, "tool_calls", None):
        used_sources = set()
        retrieval_used = False
        retrieval_had_no_results = False

        for call in ai.tool_calls:
            tool_name = call["name"]
            tool_args = call["args"]
            tool_call_id = call["id"]

            if tool_name == "retrieve_notes":
                retrieval_used = True
                result = retrieve_notes.invoke(tool_args)

                # Detect "no results"
                if "NO_RELEVANT_DOCS_FOUND" in str(result):
                    retrieval_had_no_results = True

                # Track sources from the tool output
                for line in str(result).splitlines():
                    if line.startswith("SOURCE: "):
                        # "SOURCE: filename | score=..."
                        src = line.split("|")[0].replace("SOURCE:", "").strip()
                        if src and not src.endswith("_tool"):
                            used_sources.add(src)

                messages.append(ToolMessage(
                    content=f"SOURCE: retrieve_notes_tool\n{result}",
                    tool_call_id=tool_call_id
                ))

            elif tool_name == "classify_sentiment":
                result = classify_sentiment.invoke(tool_args)
                messages.append(ToolMessage(
                    content=f"SOURCE: classify_sentiment_tool\nRESULT: {result}",
                    tool_call_id=tool_call_id
                ))

        # ✅ GUARDRAIL: if retrieval was used but nothing found, do NOT guess
        if retrieval_used and retrieval_had_no_results:
            return (
                "I couldn’t find anything relevant in your docs folder for that question.\n\n"
                "To help, you can:\n"
                "- Upload/paste a document that contains the info you want me to use, or\n"
                "- Tell me what topic/source you want added (e.g., a PDF, lecture notes, meeting notes).\n\n"
                "What document should this answer come from?"
            )

        # Otherwise, let the LLM answer normally
        final = llm.invoke(messages).content

        # ✅ Always append sources if retrieval was used and we have sources
        if retrieval_used and used_sources:
            # Remove any existing "Sources:" line to avoid duplicates
            lines = [ln for ln in final.splitlines() if not ln.strip().lower().startswith("sources:")]
            final = "\n".join(lines).strip()
            final += f"\n\nSources: {', '.join(sorted(used_sources))}"

        return final

    return ai.content


def run_agent_with_debug(user_text: str):
    """Return (answer, debug_dict)."""
    global LAST_DEBUG
    LAST_DEBUG["retrieval_hits"] = []
    LAST_DEBUG["tools_used"] = []

    # ✅ HARD RULE: If user asks to summarize/uploaded/document/resume, retrieve first
    trigger_words = ["summarize", "summary", "uploaded", "document", "pdf", "resume", "cv"]
    must_retrieve = any(w in user_text.lower() for w in trigger_words)

    if must_retrieve:
        # Run retrieval directly so the model always has context
        retrieved = retrieve_notes.invoke({"query": user_text})
        # If nothing found, return guardrail response immediately
        if "NO_RELEVANT_DOCS_FOUND" in str(retrieved):
            answer = (
                "I couldn’t find anything relevant in your docs folder for that request.\n\n"
                "Try uploading a different document or ask using keywords from the document."
            )
            debug = {"tools_used": ["retrieve_notes"], "retrieval_hits": LAST_DEBUG["retrieval_hits"]}
            return answer, debug

        # Now ask the model with the retrieved context included
        answer = llm.invoke([
            SystemMessage(content=(
                "You are a document assistant. Use the provided context to answer.\n"
                "If context includes multiple docs, prefer the most relevant.\n"
                "End with: Sources: <filenames>."
            )),
            HumanMessage(content=f"USER REQUEST:\n{user_text}\n\nCONTEXT:\n{retrieved}")
        ]).content

        # Build sources list from retrieval hits
        sources = sorted({h["source"] for h in LAST_DEBUG["retrieval_hits"]})
        if sources and "Sources:" not in answer:
            answer = answer.strip() + f"\n\nSources: {', '.join(sources)}"

        debug = {
            "tools_used": ["retrieve_notes"],
            "retrieval_hits": LAST_DEBUG["retrieval_hits"],
        }
        return answer, debug

    # Otherwise use normal agent behavior
    answer = run_agent(user_text)
    debug = {
        "tools_used": list(dict.fromkeys(LAST_DEBUG["tools_used"])),
        "retrieval_hits": LAST_DEBUG["retrieval_hits"],
    }
    return answer, debug


def run_agent_with_debug_and_history(user_text: str, history: list):
    global LAST_DEBUG
    LAST_DEBUG["retrieval_hits"] = []
    LAST_DEBUG["tools_used"] = []

    #Build a memory string
    history = history or []
    
    mem_lines = []
    for m in history[-8:]: #Last 8 messages
        role = "USER" if m["role"] == "user" else "ASSISTANT"
        mem_lines.append(f"{role}: {m['content']}")
    memory = "\n".join(mem_lines).strip()

    trigger_words = ["summarize", "summary", "uploaded", "document", "pdf", "resume", "cv", "that", "this", "it"]
    must_recieve = any(w in user_text.lower() for w in trigger_words)

    if must_recieve:
        retrieval_query = (memory + "\n\n" + user_text).strip()
        retrieved = retrieve_notes.invoke({"query": retrieval_query})

        if "NO_RELEVANT_DOCS_FOUND" in str(retrieved):
            answer = (
                "I couldn’t find anything relevant in your docs folder for that request.\n\n"
                "Try uploading a document that contains the info, or ask using keywords from the document."
            )

            debug = {"tools_used": ["retrieve_notes"], "retrieval_hits": LAST_DEBUG["retrieval_hits"]}
            return answer, debug
        
        answer = llm.invoke([
            SystemMessage(content=(
                "You are a document assistant.\n"
                "Use the provided conversation memory + retrieved context to answer.\n"
                "If the user refers to 'it/that/this', resolve using memory.\n"
                "End with: Sources: <filenames>."
            )),
            HumanMessage(content=f"CONVERSATION MEMORY:\n{memory}\n\nUSER REQUEST:\n{user_text}\n\nRETRIEVED CONTEXT:\n{retrieved}")
        ]).content

        sources = sorted({h["source"] for h in LAST_DEBUG["retrieval_hits"]})
        if sources and "Sources:" not in answer:
            answer = answer.strip() + f"\n\nSources: {', '.join(sources)}"

        debug = {"tools_used": ["retrieve_notes"], "retrieval_hits": LAST_DEBUG["retrieval_hits"]}
        return answer, debug

    # Default: fall back to your normal agent
    answer = run_agent(user_text)
    debug = {
        "tools_used": list(dict.fromkeys(LAST_DEBUG["tools_used"])),
        "retrieval_hits": LAST_DEBUG["retrieval_hits"],
    }
    return answer, debug