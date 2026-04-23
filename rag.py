"""
RAG Pipeline — Step 2: Retrieval + Answer Generation
Used by the Streamlit app via @st.cache_resource.
"""

import os
import pickle
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
STORE_FILE = os.path.join(BASE_DIR, "vector_store.pkl")
TOP_K      = 3


# ── Retriever ─────────────────────────────────────────────────────────────────
class HRRetriever:
    def __init__(self):
        with open(STORE_FILE, "rb") as f:
            store = pickle.load(f)
        self.chunks     = store["chunks"]
        self.vectorizer = store["vectorizer"]
        self.matrix     = store["matrix"]

    def retrieve(self, query: str, top_k: int = TOP_K) -> list[dict]:
        q_vec  = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.matrix)[0]
        idxs   = np.argsort(scores)[::-1][:top_k]
        return [{"title": self.chunks[i]["title"],
                 "text":  self.chunks[i]["text"],
                 "score": float(scores[i])} for i in idxs]

    @property
    def all_titles(self) -> list[str]:
        return sorted({c["title"] for c in self.chunks})

    @property
    def total_chunks(self) -> int:
        return len(self.chunks)


# ── Answer generator ──────────────────────────────────────────────────────────
def generate_answer(query: str, retrieved: list[dict]) -> dict:
    if not retrieved or retrieved[0]["score"] < 0.05:
        return {
            "answer":     "I couldn't find relevant information for your question in the HR policy documents.",
            "sources":    [],
            "confidence": 0.0,
        }

    sources, parts = [], []
    for r in retrieved:
        parts.append(r["text"])
        if r["title"] not in sources:
            sources.append(r["title"])

    context     = " ".join(parts)
    query_words = set(query.lower().split())
    sentences   = [s.strip() for s in context.replace(". ", ".|").split("|") if s.strip()]
    ranked      = sorted(sentences,
                         key=lambda s: len(query_words & set(s.lower().split())),
                         reverse=True)
    answer = " ".join(ranked[:3])
    if answer and not answer.endswith("."):
        answer += "."

    return {
        "answer":     answer or context[:400],
        "sources":    sources,
        "confidence": round(retrieved[0]["score"] * 100, 1),
        "retrieved":  retrieved,
    }


# ── Public API ────────────────────────────────────────────────────────────────
def ask(query: str) -> dict:
    retriever = HRRetriever()
    retrieved = retriever.retrieve(query)
    return generate_answer(query, retrieved)
