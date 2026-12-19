\# Multi-Agent Research Assistant



LangGraph-based multi-agent RAG system with a Gradio chat UI.

Compares single-agent vs multi-agent pipelines on 20 questions.



\## Live Demo

(Add Render URL after deployment)





Question → Planner (decomposes into sub-questions)

→ Researcher (hybrid BM25+vector search per sub-question)

→ Writer (synthesises final answer with citations)







\## Architecture



| Agent | Role | LLM calls |

|---|---|---|

| Planner | Decompose question into 1-3 sub-questions | 1 |

| Researcher | Search KB for each sub-question independently | 0 (retrieval only) |

| Writer | Synthesise answer from all retrieved context | 1 |



\*\*Total: 2 LLM calls + N retrieval calls\*\* (N = number of sub-questions)



\## Stack

\- \*\*Orchestration:\*\* LangGraph (sequential pipeline)

\- \*\*Inference:\*\* Groq API (`openai/gpt-oss-20b`, \~300 tok/s, free tier)

\- \*\*Retrieval:\*\* ChromaDB (vector) + BM25 (keyword), hybrid 0.5/0.5 merge

\- \*\*Embeddings:\*\* all-MiniLM-L6-v2 (local, sentence-transformers)

\- \*\*Frontend:\*\* Gradio (chat UI with mode toggle)

\- \*\*Backend:\*\* FastAPI (for Render deployment)



\## Eval Results (20 questions, 3 complexity levels)



| Complexity | Multi-Agent GOOD | Single-Agent GOOD | Multi Latency | Single Latency |

|---|---|---|---|---|

| Simple (5) | 5/5 (100%) | 2/5 (40%) | 11.4s | 6.6s |

| Medium (7) | 6/7 (86%) | 2/7 (29%) | 23.2s | 11.7s |

| Complex (8) | 6/8 (75%) | 3/8 (38%) | 30.8s | 12.0s |



\### Key Findings



1\. \*\*Multi-agent wins on quality at every complexity level.\*\*

&#x20;  Targeted sub-question searches fix the retrieval problem that

&#x20;  causes 60% of single-agent answers to be refused or truncated.



2\. \*\*The cost is latency (\~2×).\*\*

&#x20;  3 LLM calls vs 1. On Groq (\~2s/call) this is the ceiling.

&#x20;  On local CPU it would be 3× worse.



3\. \*\*Single agent's failure mode is retrieval, not reasoning.\*\*

&#x20;  One broad search over 23 chunks misses the right text.

&#x20;  Multi-agent's 3 targeted searches compensate for the weak retriever.



\### When to use which



| Use case | Recommendation |

|---|---|

| Simple factual ("What is X?") | Single agent (faster, quality is comparable when retrieval works) |

| Multi-part / comparison questions | \*\*Multi-agent\*\* (decomposition + targeted retrieval) |

| Latency-sensitive (<5s SLA) | Single agent (or cache frequent queries) |

| Small KB (<50 chunks) | Multi-agent advantage is largest (retrieval precision matters more) |

| Large KB (1000+ chunks) | Single agent with better retriever may close the gap |



\## Files

\- `retriever.py` — hybrid BM25+vector search over local KB

\- `single\_agent.py` — baseline: 1 search + 1 LLM call

\- `multi\_agent.py` — 3-agent pipeline (Planner → Researcher → Writer)

\- `app.py` — Gradio chat UI with mode toggle

\- `eval\_questions.json` — 20 questions, 3 complexity levels

\- `run\_eval.py` — comparison eval harness

\- `eval\_results.json` — raw per-question results

\- `kb/` — knowledge base (48 Laws of Power + AI concepts)



\## Run Locally

```bash

pip install langgraph groq chromadb sentence-transformers gradio fastapi uvicorn

python app.py

\# Open http://localhost:7860   





\*\*Note:\*\* Free tier sleeps after 15 min of inactivity. First request after

> a sleep takes 30–60s (cold start). Subsequent requests are \~2–3s.   





\*\*2. Push to GitHub:\*\*

```powershell

cd C:\\multi-agent

git init

git add .

git commit -m "Multi-agent research assistant: LangGraph, Gradio UI, eval comparison"   





