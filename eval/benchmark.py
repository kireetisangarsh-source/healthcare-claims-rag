"""Bounded opt-in live pipeline benchmark; synthetic questions only."""
import argparse
import json
import os
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from src.rag_pipeline import profile_answer

def summarize(rows, elapsed, rates):
    good = [r for r in rows if r["success"]]
    times = sorted(r["total_ms"] for r in good)
    def percentile(p):
        if not times:
            return None
        import math
        return times[max(0, math.ceil(p * len(times)) - 1)]
    keys = ("input_tokens", "output_tokens", "embedding_tokens")
    complete = all(all(k in r for k in keys) and not r.get("embedding_usage_missing") for r in rows)
    totals = {k: sum(r.get(k, 0) for r in rows) for k in keys}
    cost = sum(totals[k]*rate/1e6 for k,rate in zip(keys,rates)) if complete and all(x is not None for x in rates) else None
    return {"requests":len(rows), "successes":len(good), "errors":len(rows)-len(good),
            "mean_ms":statistics.mean(times) if times else None,
            "p50_ms":percentile(.5), "p95_ms":percentile(.95), "p99_ms":percentile(.99),
            "successful_requests_per_second":len(good)/max(elapsed,1e-9),
            "reported_tokens":totals, "usage_complete":complete, "estimated_usd":cost,
            "cost_note":"Provider-reported usage only; failed calls/retries or missing usage can omit charges."}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--requests",type=int,default=12,choices=range(1,51))
    parser.add_argument("--workers",type=int,default=1,choices=[1,2,5])
    parser.add_argument("--model",default="gpt-4o-mini",choices=["gpt-4o-mini","gpt-4.1-mini"])
    parser.add_argument("--stream",action="store_true")
    for name in ("input","output","embedding"):
        parser.add_argument("--"+name+"-usd-per-million",type=float)
    args=parser.parse_args()
    rates=[args.input_usd_per_million,args.output_usd_per_million,args.embedding_usd_per_million]
    if any(x is not None and (not __import__("math").isfinite(x) or x<0) for x in rates):
        parser.error("Rates must be finite and nonnegative")
    if not os.getenv("OPENAI_API_KEY"):
        parser.error("Missing OPENAI_API_KEY")
    os.environ["OPENAI_MODEL"]=args.model
    os.environ["RAG_STREAM"]="1" if args.stream else "0"
    cases=json.loads((Path(__file__).parent/"cases.json").read_text())
    def run(i):
        case=cases[i%len(cases)]
        answer,m=profile_answer(case["question"])
        return {**m,"case":i%len(cases),"success":answer.mode=="llm" and m["semantic_ok"] and bool(answer.sources),
                "expected_source_hit":any(case["source"] in s for s in answer.sources)}
    start=time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows=list(pool.map(run,range(args.requests)))
    report={"model":args.model,"workers":args.workers,"stream":args.stream,"summary":summarize(rows,time.perf_counter()-start,rates),"rows":rows}
    print(json.dumps(report,indent=2))
    if not all(r["success"] for r in rows):
        raise SystemExit("One or more requests failed")

if __name__=="__main__":
    main()
