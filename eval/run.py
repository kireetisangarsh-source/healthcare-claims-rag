"""Small document retrieval smoke benchmark."""
import argparse
import json
import os
import time
from pathlib import Path
from dotenv import load_dotenv
from src.rag_pipeline import retrieve

load_dotenv()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hybrid", action="store_true", help="Uses paid embedding API")
    args = parser.parse_args()
    os.environ["ENABLE_SEMANTIC"] = "1" if args.hybrid else "0"
    if args.hybrid and not os.getenv("OPENAI_API_KEY"):
        parser.error("OPENAI_API_KEY is required for hybrid evaluation")
    cases = json.loads((Path(__file__).resolve().parents[1] / "eval" / "cases.json").read_text())
    rows = []
    for case in cases:
        start = time.perf_counter()
        matches = retrieve(case["question"])
        sources = [chunk.source for chunk, _ in matches]
        rows.append({"question": case["question"], "hit": any(case["source"] in s for s in sources),
                     "latency_ms": round((time.perf_counter() - start) * 1000, 2)})
    print(json.dumps({"cases": len(rows), "document_hit_at_4": sum(row["hit"] for row in rows) / len(rows),
                      "mode_requested": "hybrid" if args.hybrid else "lexical", "results": rows}, indent=2))

if __name__ == "__main__":
    main()
