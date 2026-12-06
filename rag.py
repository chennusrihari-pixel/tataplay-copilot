"""Policy retrieval: chunking, ChromaDB (cosine) collection, retrieve(), grounded answer()."""
import glob
import itertools
import os

import chromadb
from chromadb.utils import embedding_functions

from llm_client import call_llm

POLICY_DIR = "data/policies"
FALLBACK = "I don't have enough information to answer that."
EMBEDDER_USED = {"name": None}
_counter = itertools.count()
_state = {"collection": None, "threshold": None, "client": None}


def chunk_text(text, size=400, overlap=60):
    """Split text into overlapping character chunks starting every (size - overlap) characters.

    A start position is used only while start + overlap < len(text).
    """
    chunks, start = [], 0
    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


def get_embedding_function():
    """Return all-MiniLM-L6-v2: sentence-transformers if installed, else Chroma's ONNX build."""
    if os.getenv("EMBEDDER", "").lower() != "onnx":
        try:
            fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
            EMBEDDER_USED["name"] = "SentenceTransformerEmbeddingFunction"
            return fn
        except Exception as err:
            print("[rag] sentence-transformers unavailable, using ONNXMiniLM_L6_V2:", type(err).__name__)
    EMBEDDER_USED["name"] = "ONNXMiniLM_L6_V2"
    return embedding_functions.ONNXMiniLM_L6_V2()


def load_policies():
    """Return {file name: text} for the five policy files."""
    out = {}
    for path in sorted(glob.glob(os.path.join(POLICY_DIR, "*.txt"))):
        with open(path, encoding="utf-8") as f:
            out[os.path.basename(path)] = f.read()
    return out


def build_collection(size=400, overlap=60, embedding_function=None):
    """Build a fresh in-memory cosine collection and make it the active one. Returns chunk count."""
    if _state["client"] is None:
        _state["client"] = chromadb.Client()
    ef = embedding_function or get_embedding_function()
    col = _state["client"].create_collection(
        f"policies_{size}_{overlap}_{next(_counter)}", embedding_function=ef,
        metadata={"hnsw:space": "cosine"})
    ids, docs, metas = [], [], []
    for fname, text in load_policies().items():
        for i, ch in enumerate(chunk_text(text, size, overlap)):
            ids.append(f"{fname}::{i}"); docs.append(ch); metas.append({"source": fname, "chunk": i})
    col.add(ids=ids, documents=docs, metadatas=metas)
    _state["collection"] = col
    return len(ids)


def retrieve(query, k=3, source=None):
    """Return the top-k chunks as dicts with source, similarity (1 - cosine distance) and text."""
    kwargs = {"where": {"source": source}} if source else {}
    res = _state["collection"].query(query_texts=[query], n_results=k, **kwargs)
    return [{"source": m["source"], "similarity": 1.0 - d, "text": t}
            for m, d, t in zip(res["metadatas"][0], res["distances"][0], res["documents"][0])]


def format_chunks(chunks):
    """Each chunk preceded by [file name] on its own line, chunks separated by blank lines."""
    return "\n\n".join(f"[{c['source']}]\n{c['text']}" for c in chunks)


GROUNDED_SYSTEM = ("POLICY ASSISTANT. Answer the question using only the context below. "
                   "If the context does not contain the answer, say you do not have enough information.")
UNGROUNDED_SYSTEM = "POLICY ASSISTANT. Answer the question."


def set_threshold(value):
    """Set the similarity below which answer() refuses without calling the model."""
    _state["threshold"] = value


def answer(question):
    """Grounded answer: refuse below the threshold, else answer from the top-3 chunks only."""
    chunks = retrieve(question, k=3)
    if chunks[0]["similarity"] < _state["threshold"]:
        return {"answer": FALLBACK, "sources": [], "called_model": False}
    user = f"CONTEXT:\n{format_chunks(chunks)}\nQUESTION:\n{question}"
    text = call_llm([{"role": "system", "content": GROUNDED_SYSTEM},
                     {"role": "user", "content": user}])
    return {"answer": text, "sources": [c["source"] for c in chunks], "called_model": True}


def answer_ungrounded(question):
    """Ungrounded baseline: no context, no threshold."""
    return call_llm([{"role": "system", "content": UNGROUNDED_SYSTEM},
                     {"role": "user", "content": question}])