import json, time
from multi_agent import run as multi_run
from single_agent import answer as single_run

with open("eval_questions.json") as f:
    questions = json.load(f)

results = []

for i, q in enumerate(questions):
    print(f"\n[{i+1}/{len(questions)}] ({q['complexity']}) {q['question'][:50]}...")

    # Multi-agent
    t0 = time.time()
    try:
        ma_result = multi_run(q["question"])
        ma_time = time.time() - t0
        ma_answer = ma_result["answer"]
        ma_sources = ma_result["sources"]
        ma_sub_q = ma_result["sub_questions"]
    except Exception as e:
        ma_time = time.time() - t0
        ma_answer = f"[ERROR: {e}]"
        ma_sources = []
        ma_sub_q = []

    # Single agent
    t0 = time.time()
    try:
        sa_result = single_run(q["question"])
        sa_time = time.time() - t0
        sa_answer = sa_result["answer"]
        sa_sources = sa_result["sources"]
    except Exception as e:
        sa_time = time.time() - t0
        sa_answer = f"[ERROR: {e}]"
        sa_sources = []

    # Score
    def score(answer, sources):
        a = answer.lower()
        if "i don't have enough" in a or "i can't" in a or "i cannot" in a:
            return "REFUSED"
        if "[ERROR" in answer:
            return "ERROR"
        has_citation = "source" in a or "[1]" in a or "[2]" in a
        length = len(answer)
        if length < 100:
            return "SHORT"
        if has_citation and length > 300:
            return "GOOD"
        return "OK"

    ma_score = score(ma_answer, ma_sources)
    sa_score = score(sa_answer, sa_sources)

    results.append({
        "id": q["id"],
        "question": q["question"],
        "complexity": q["complexity"],
        "multi": {
            "score": ma_score,
            "answer_len": len(ma_answer),
            "latency_ms": int(ma_time * 1000),
            "sub_questions": ma_sub_q,
            "sources": ma_sources
        },
        "single": {
            "score": sa_score,
            "answer_len": len(sa_answer),
            "latency_ms": int(sa_time * 1000),
            "sources": sa_sources
        }
    })
    print(f"  Multi: {ma_score} ({ma_time:.1f}s, {len(ma_answer)} chars)")
    print(f"  Single: {sa_score} ({sa_time:.1f}s, {len(sa_answer)} chars)")
    time.sleep(1)

# --- Summary ---
print(f"\n\n{'='*70}")
print("EVAL RESULTS: Multi-Agent vs Single-Agent")
print(f"{'='*70}")

for complexity in ["simple", "medium", "complex"]:
    subset = [r for r in results if r["complexity"] == complexity]
    if not subset:
        continue
    ma_good = sum(1 for r in subset if r["multi"]["score"] == "GOOD")
    sa_good = sum(1 for r in subset if r["single"]["score"] == "GOOD")
    ma_avg_ms = sum(r["multi"]["latency_ms"] for r in subset) / len(subset)
    sa_avg_ms = sum(r["single"]["latency_ms"] for r in subset) / len(subset)
    ma_avg_len = sum(r["multi"]["answer_len"] for r in subset) / len(subset)
    sa_avg_len = sum(r["single"]["answer_len"] for r in subset) / len(subset)
    print(f"\n{complexity.upper()} ({len(subset)} questions):")
    print(f"  {'':12} {'Multi-Agent':<15} {'Single-Agent':<15}")
    print(f"  {'GOOD score':12} {ma_good}/{len(subset)} (<{ma_good/len(subset)*100:.0f}%)   {sa_good}/{len(subset)} ({sa_good/len(subset)*100:.0f}%)")
    print(f"  {'Avg latency':12} {ma_avg_ms:.0f}ms          {sa_avg_ms:.0f}ms")
    print(f"  {'Avg length':12} {ma_avg_len:.0f} chars       {sa_avg_len:.0f} chars")

print(f"\n{'='*70}")
print("Saved to eval_results.json")
with open("eval_results.json", "w") as f:
    json.dump(results, f, indent=2)   