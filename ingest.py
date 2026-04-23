"""
RAG Pipeline — Step 1: Ingestion
Loads HR policy documents → chunks → TF-IDF embeddings → saves vector_store.pkl
Run once before launching the Streamlit app.
"""

import os
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_FILE  = os.path.join(BASE_DIR, "data", "hr_policies.txt")
STORE_FILE = os.path.join(BASE_DIR, "vector_store.pkl")


# ── 1. Load ───────────────────────────────────────────────────────────────────
def load_documents(filepath: str) -> list[dict]:
    docs = []
    with open(filepath, "r", encoding="utf-8") as f:
        raw = f.read()
    for block in raw.split("\n\n"):
        block = block.strip()
        if not block:
            continue
        lines = block.splitlines()
        title = lines[0].strip()
        body  = " ".join(l.strip() for l in lines[1:] if l.strip())
        if body:
            docs.append({"title": title, "content": body})
    return docs


# ── 2. Chunk ──────────────────────────────────────────────────────────────────
def chunk_documents(docs: list[dict], chunk_size: int = 4) -> list[dict]:
    chunks = []
    for doc in docs:
        sentences = [s.strip() for s in doc["content"].replace(". ", ".|").split("|") if s.strip()]
        if len(sentences) <= chunk_size:
            chunks.append({"title": doc["title"], "text": doc["content"]})
        else:
            for i in range(0, len(sentences), chunk_size - 1):
                chunks.append({
                    "title": doc["title"],
                    "text":  " ".join(sentences[i : i + chunk_size])
                })
    return chunks


# ── 3. Vectorise & save ───────────────────────────────────────────────────────
def build_vector_store():
    print("=" * 55)
    print("  HR RAG — Building Vector Store")
    print("=" * 55)

    print("\n[1/4] Loading documents …")
    docs = load_documents(DATA_FILE)
    print(f"      {len(docs)} policy documents loaded.")

    print("[2/4] Chunking …")
    chunks = chunk_documents(docs)
    print(f"      {len(chunks)} chunks created.")

    print("[3/4] Fitting TF-IDF vectorizer …")
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1,
                                 stop_words="english", sublinear_tf=True)
    matrix = vectorizer.fit_transform([c["text"] for c in chunks])
    print(f"      Vocab: {len(vectorizer.vocabulary_)}  |  Matrix: {matrix.shape}")

    print("[4/4] Saving vector_store.pkl …")
    with open(STORE_FILE, "wb") as f:
        pickle.dump({"chunks": chunks, "vectorizer": vectorizer,
                     "matrix": matrix}, f)

    print(f"\n✅  Done — vector_store.pkl saved ({len(chunks)} chunks)\n")


if __name__ == "__main__":
    build_vector_store()
