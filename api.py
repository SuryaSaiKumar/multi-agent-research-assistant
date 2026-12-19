from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from multi_agent import run as multi_run
from single_agent import answer as single_run

app = FastAPI(title="Multi-Agent Research Assistant API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

class Question(BaseModel):
    question: str
    mode: str = "multi-agent"  # or "single-agent"

@app.post("/ask")
def ask(q: Question):
    if q.mode == "multi-agent":
        result = multi_run(q.question)
        return {
            "answer": result["answer"],
            "sub_questions": result["sub_questions"],
            "sources": result["sources"],
            "latency_ms": result["latency_ms"],
            "agent_calls": result["agent_calls"]
        }
    else:
        result = single_run(q.question)
        return {
            "answer": result["answer"],
            "sources": result["sources"],
            "latency_ms": result["latency_ms"]
        }

@app.get("/health")
def health():
    return {"status": "ok"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)   