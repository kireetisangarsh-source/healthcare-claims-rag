"""Opt-in live provider test. Uses paid API calls and synthetic policy data only."""
import os
import time
from src.rag_pipeline import get_rag_answer, load_documents
from src.hybrid import semantic_scores

def main():
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("Set the repository OPENAI_API_KEY secret first.")
    question = "What information is required for claim submission?"
    start = time.perf_counter()
    scores = semantic_scores(question, load_documents())
    assert len(scores) > 0
    answer = get_rag_answer(question)
    assert answer.mode == "llm" and answer.sources and answer.text
    print(f"Live embeddings and LLM smoke test passed; latency_ms={round((time.perf_counter()-start)*1000)}")
    print("Validated source IDs:", ", ".join(answer.sources))
    print("This is one integration check, not an answer-accuracy evaluation.")

if __name__ == "__main__":
    main()
