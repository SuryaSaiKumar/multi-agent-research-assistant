from groq import Groq
from retriever import search
import os 
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
import json, time

client = Groq(api_key=GROQ_API_KEY)
MODEL = "openai/gpt-oss-20b"

# --- Agent functions ---

def planner_node(state: dict) -> dict:
    """Decompose the question into sub-tasks."""
    prompt = f"""You are a planning agent. Break the user's question into 1-3 sub-questions that need to be researched separately.
Return ONLY a JSON array of strings. Each string is one sub-question.
If the question is simple (one fact), return a single-item array.

Question: {state['question']}

Sub-questions (JSON array):"""

    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=256
    )
    raw = response.choices[0].message.content.strip()
    # Parse JSON array
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1].rsplit("\n", 1)[0]
    try:
        sub_questions = json.loads(raw)
    except json.JSONDecodeError:
        sub_questions = [state['question']]

    print(f"  [PLANNER] Sub-questions: {sub_questions}")
    return {**state, "sub_questions": sub_questions}

def researcher_node(state: dict) -> dict:
    """Search KB for each sub-question independently."""
    all_contexts = []
    for sq in state["sub_questions"]:
        results = search(sq, top_k=3)
        context_block = "\n\n".join([
            f"[Source: {r['source']}]\n{r['text']}" for r in results
        ])
        all_contexts.append({
            "sub_question": sq,
            "context": context_block,
            "sources": [r["source"] for r in results]
        })
        print(f"  [RESEARCHER] '{sq[:40]}...' → {len(results)} chunks")

    return {**state, "research": all_contexts}

def writer_node(state: dict) -> dict:
    """Synthesise the final answer from all researched context."""
    context_blocks = "\n\n---\n\n".join([
        f"### Research for: {r['sub_question']}\n{r['context']}"
        for r in state["research"]
    ])

    prompt = f"""You are a writer agent. Synthesise a clear, well-structured answer to the user's question using ONLY the research provided below.
Cite sources as [Source: filename].
If the research doesn't contain enough information, say so.

User's question: {state['question']}

Research:
{context_blocks}

Answer:"""

    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=1024
    )
    answer = response.choices[0].message.content.strip()
    print(f"  [WRITER] Answer length: {len(answer)} chars")
    return {**state, "answer": answer}

# --- Run the pipeline (sequential for now, LangGraph in Segment 4) ---

def run(question: str) -> dict:
    t0 = time.time()
    state = {"question": question}

    state = planner_node(state)
    state = researcher_node(state)
    state = writer_node(state)

    elapsed = time.time() - t0
    return {
        "question": question,
        "answer": state["answer"],
        "sub_questions": state["sub_questions"],
        "sources": list(set(s for r in state["research"] for s in r["sources"])),
        "latency_ms": int(elapsed * 1000),
        "agent_calls": 3
    }

# --- Test ---
if __name__ == "__main__":
    test_questions = [
        "What is Law 1 of the 48 Laws of Power?",
        "Compare Law 1 and Law 7. How do they relate?",
        "What is RAG and how does it relate to vector databases?",
    ]
    for q in test_questions:
        print(f"\n{'='*60}")
        print(f"Q: {q}")
        print(f"{'='*60}")
        result = run(q)
        print(f"A: {result['answer'][:500]}...")
        print(f"Sub-questions: {result['sub_questions']}")
        print(f"Sources: {result['sources']}")
        print(f"Latency: {result['latency_ms']}ms | Agent calls: {result['agent_calls']}")   