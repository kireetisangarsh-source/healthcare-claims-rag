"""Opt-in live provider test. Uses paid API calls and synthetic policy data only."""
import os
import json
from src.rag_pipeline import profile_answer
from src.hybrid import query_vector

def main():
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("Set the repository OPENAI_API_KEY secret first.")
    question = "What information is required for claim submission?"
    query_vector.cache_clear()
    for label in ("cold", "warm"):
        answer, metrics = profile_answer(question)
        assert answer.mode == "llm" and answer.sources and answer.text
        assert metrics["semantic_ok"], "Semantic retrieval did not succeed"
        assert metrics["query_cache_hit"] == (label == "warm"), "Unexpected cache state"
        print(label + " metrics: " + json.dumps(metrics, sort_keys=True))
    print("Live embeddings and LLM smoke test passed")
    print("Validated source IDs:", ", ".join(answer.sources))
    print("Two sequential requests; not a statistically meaningful benchmark or answer-accuracy evaluation.")

if __name__ == "__main__":
    main()
