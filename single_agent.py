from groq import Groq
from retriever import search
import os 
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
import json, time

client = Groq(api_key=GROQ_API_KEY)

MODEL = "openai/gpt-oss-20b"

def answer(question: str) -> dict:
    """Single agent: search KB, build prompt, call LLM, return answer."""
    t0 = time.time()

    # 1. Retrieve
    results = search(question, top_k=3)
    context = "\n\n".join([f"[Source {i+1}: {r['source']}]\n{r['text']}" for i, r in enumerate(results)])

    # 2. Build prompt
    prompt = f"""Answer the following question using ONLY the provided context.
If the answer is not in the context, say "I don't have enough information to answer this."
Cite your sources as [Source 1], [Source 2], etc.

Context:
{context}

Question: {question}

Answer:"""

    # 3. Call LLM
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=512
    )
    answer_text = response.choices[0].message.content.strip()
    elapsed = time.time() - t0

    return {
        "question": question,
        "answer": answer_text,
        "sources": [r["source"] for r in results],
        "latency_ms": int(elapsed * 1000)
    }

# --- Test ---
if __name__ == "__main__":
    test_questions = [
        "What is Law 1 of the 48 Laws of Power?",
        "What is Law 7 and what does it advise?",
        "What is RAG in AI?",
    ]
    for q in test_questions:
        print(f"\n{'='*60}")
        print(f"Q: {q}")
        print(f"{'='*60}")
        result = answer(q)
        print(f"A: {result['answer']}")
        print(f"Sources: {result['sources']}")
        print(f"Latency: {result['latency_ms']}ms")   