"""Opt-in policy quality regression; heuristic checks, not semantic accuracy."""
import json
import os
from pathlib import Path
from src.rag_pipeline import profile_answer

def evaluate(case, answer):
    mode_ok = answer.mode == case["expected"]
    source_ok = (any(case["source"] in s for s in answer.sources)
                 if case["source"] else not answer.sources)
    text = answer.text.casefold()
    terms_ok = all(term.casefold() in text for term in case["terms"])
    return {"mode": answer.mode, "mode_ok": mode_ok, "source_ok": source_ok,
            "terms_ok": terms_ok, "passed": mode_ok and source_ok and terms_ok}

def main():
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("Missing OPENAI_API_KEY")
    cases = json.loads((Path(__file__).parent / "quality_cases.json").read_text())
    rows = []
    for i, case in enumerate(cases):
        answer, metrics = profile_answer(case["question"])
        result = evaluate(case, answer)
        # A provider failure is not a correct abstention.
        result["semantic_ok"] = metrics.get("semantic_ok", False)
        result["passed"] = result["passed"] and result["semantic_ok"]
        rows.append({"case": i+1, **result, "latency_ms": metrics["total_ms"]})
    print(json.dumps({"cases": len(rows), "passed": sum(r["passed"] for r in rows),
                      "rows": rows, "note": "Keyword/source/abstention checks only; manual review needed for entailment."}, indent=2))
    if not all(r["passed"] for r in rows):
        raise SystemExit("Quality regression cases require review")

if __name__ == "__main__":
    main()
