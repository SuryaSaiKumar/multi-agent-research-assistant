import chromadb
from chromadb.utils import embedding_functions
from rank_bm25 import BM25Okapi
import os, glob


_index_cache = None

def _get_index():
    global _index_cache
    if _index_cache is None:
        _index_cache = build_index()
    return _index_cache   


CHROMA_DIR = "./chroma_db"
KB_DIR = "./kb"

def load_kb():
    """Load all text files from kb/ directory."""
    chunks = []
    for filepath in glob.glob(os.path.join(KB_DIR, "*.txt")):
        with open(filepath, "r", encoding="utf-8") as f:
            text = f.read()
        # Chunk by ~300 words
        words = text.split()
        i = 0
        while i < len(words):
            chunk = " ".join(words[i:i+300])
            chunks.append({"text": chunk, "source": os.path.basename(filepath)})
            i += 250  # 50-word overlap
    return chunks

def build_index():
    """Build ChromaDB + BM25 index from KB."""
    chunks = load_kb()
    print(f"KB: {len(chunks)} chunks from {len(glob.glob(os.path.join(KB_DIR, '*.txt')))} files")

    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        client.delete_collection("knowledge_base")   
    except:
        pass
    col = client.get_or_create_collection("knowledge_base", embedding_function=ef)   

    ids = [f"doc_{i}" for i in range(len(chunks))]
    docs = [c["text"] for c in chunks]
    metadatas = [{"source": c["source"]} for c in chunks]
    col.add(ids=ids, documents=docs, metadatas=metadatas)

    # BM25
    tokenized = [c["text"].lower().split() for c in chunks]
    bm25 = BM25Okapi(tokenized)

    return col, bm25, chunks

def search(query: str, top_k: int = 3) -> list[dict]:
    """Hybrid search: BM25 + vector, merged."""
    col, bm25, chunks = _get_index()   

    # Vector
    vec_results = col.query(query_texts=[query], n_results=top_k)
    vec_ids = vec_results["ids"][0]
    vec_dists = vec_results["distances"][0]

    # BM25
    query_tokens = query.lower().split()
    bm25_scores = bm25.get_scores(query_tokens)
    bm25_top = sorted(range(len(bm25_scores)), key=lambda x: -bm25_scores[x])[:top_k]

    # Merge
    all_ids = list(set(vec_ids + [f"doc_{i}" for i in bm25_top]))
    merged = []
    for doc_id in all_ids:
        idx = int(doc_id.split("_")[1])
        v_score = 1.0 - vec_dists[vec_ids.index(doc_id)] if doc_id in vec_ids else 0.0
        b_score = bm25_scores[idx] / (max(bm25_scores) + 1e-10)
        merged.append((doc_id, 0.5 * v_score + 0.5 * b_score))

    merged.sort(key=lambda x: -x[1])
    top = merged[:top_k]

    results = []
    for doc_id, score in top:
        idx = int(doc_id.split("_")[1])
        results.append({
            "text": chunks[idx]["text"],
            "source": chunks[idx]["source"],
            "score": round(score, 3)
        })
    return results

# --- Test ---
if __name__ == "__main__":
    print("Testing search...")
    results = search("What is Law 1 of the 48 Laws of Power?")
    for i, r in enumerate(results):
        print(f"\n[{i+1}] Source: {r['source']} (score: {r['score']})")
        print(f"    {r['text'][:150]}...")   