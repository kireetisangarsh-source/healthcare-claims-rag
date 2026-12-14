"""Deterministic, bounded LangGraph workflow for synthetic claims policy Q&A."""
import os
import re
import time
from functools import lru_cache
from typing import TypedDict, NotRequired
from langgraph.graph import StateGraph, START, END
from src import rag_pipeline as rag

class State(TypedDict):
    question: str
    metrics: dict | None
    records: NotRequired[list]
    matches: NotRequired[list]
    answer: NotRequired[rag.Answer]

def validate(state):
    q = state["question"].strip()
    if not q or len(q) > rag.MAX_QUESTION:
        return {"question": q, "answer": rag.Answer("Enter a question of 1–2000 characters.", (), "", 0.0, "invalid")}
    if not os.getenv("OPENAI_API_KEY"):
        return {"question": q, "answer": rag.Answer("Configure OPENAI_API_KEY to enable LLM-generated answers.", (), "", 0.0, "not_configured")}
    return {"question": q}

def next_or_end(state):
    return "stop" if "answer" in state else "continue"

def lookup(state):
    start = time.perf_counter()
    try:
        records = [rag.Chunk(source, content) for source, content in rag.record_evidence(state["question"])]
    except ValueError:
        return {"answer": rag.Answer("Ask about one valid synthetic record at a time.", (), "", 0.0, "invalid")}
    except Exception:
        rag.LOG.warning("Record lookup unavailable.")
        return {"answer": rag.Answer("Record lookup unavailable. Please retry or seek human review.", (), "", 0.0, "unavailable")}
    metrics = state["metrics"]
    if metrics is not None:
        metrics["record_lookup_ms"] = round((time.perf_counter()-start)*1000, 2)
    return {"records": records, "metrics": metrics}

def retrieve(state):
    q = re.sub(r"\b(?:CLM\d+|LN\d+)\b", "", state["question"], flags=re.I).strip()
    metrics = state["metrics"]
    token = rag._TIMINGS.set(metrics)
    try:
        matches = rag.retrieve(q) if q else []
    except Exception:
        rag.LOG.warning("Policy retrieval unavailable.")
        return {"answer": rag.Answer("Policy retrieval unavailable. Please seek human review.", (), "", 0.0, "unavailable")}
    finally:
        rag._TIMINGS.reset(token)
    if not matches and not state["records"]:
        return {"answer": rag.Answer("No matching policy evidence found. Please seek human review.", (), "", 0.0, "abstained"), "metrics": metrics}
    return {"matches": matches, "metrics": metrics}

def generate(state):
    matches = state["matches"]
    chunks = state["records"] + [chunk for chunk, _ in matches]
    context = "\n\n".join(f"[{chunk.source}]\n{chunk.content}" for chunk in chunks)
    score = matches[0][1] if matches else 0.0
    metrics = state["metrics"]
    token = rag._TIMINGS.set(metrics)
    try:
        answer, cited = rag._generate(state["question"], chunks)
        result = rag.Answer(answer, cited, context, score, "llm" if cited else "abstained")
    except Exception:
        rag.LOG.warning("Policy generation unavailable.")
        result = rag.Answer("LLM generation unavailable. Please retry or seek human review.", (), "", score, "unavailable")
    finally:
        rag._TIMINGS.reset(token)
    return {"answer": result, "metrics": metrics}

@lru_cache(maxsize=1)
def workflow():
    builder = StateGraph(State)
    for name, node in (("validate_input", validate), ("record_lookup", lookup), ("policy_retrieval", retrieve), ("generate_and_validate", generate)):
        builder.add_node(name, node)
    builder.add_edge(START, "validate_input")
    for node, following in (("validate_input", "record_lookup"), ("record_lookup", "policy_retrieval"), ("policy_retrieval", "generate_and_validate")):
        builder.add_conditional_edges(node, next_or_end, {"stop": END, "continue": following})
    builder.add_edge("generate_and_validate", END)
    return builder.compile()
