"""Authenticated API for synthetic-data RAG demonstrations."""
import hmac
import logging
import os
import time
from dataclasses import asdict
from uuid import uuid4
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field
from src.rag_pipeline import build_index, profile_answer
from src.operations import limiter, observe, metrics_snapshot

load_dotenv()
logging.basicConfig(level=logging.INFO)
log = logging.getLogger("rag.api")
app = FastAPI(title="healthcare claims AI copilot", docs_url=None, redoc_url=None, openapi_url=None)


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


def authorize(authorization: str = Header(default="")):
    key = os.getenv("APP_API_TOKEN", "")
    if not key:
        raise HTTPException(503, "API token not configured")
    if not hmac.compare_digest(authorization.encode(), ("Bearer " + key).encode()):
        raise HTTPException(401, "Unauthorized")


@app.get("/health")
def health():
    return {"status": "alive"}


@app.get("/ready")
def ready():
    if not os.getenv("OPENAI_API_KEY") or not os.getenv("APP_API_TOKEN"):
        raise HTTPException(503, "Service configuration incomplete")
    try:
        build_index()
    except Exception:
        raise HTTPException(503, "Policy index unavailable")
    return {"status": "configured", "live_provider_verified": False}


@app.get("/metrics", dependencies=[Depends(authorize)])
def metrics():
    return metrics_snapshot()


@app.post("/v1/ask", dependencies=[Depends(authorize)])
def ask(request: Question):
    request_id = str(uuid4())
    start = time.perf_counter()
    if not limiter.allow():
        raise HTTPException(429, "Request rate exceeded", headers={"Retry-After": "60"})
    result, stages = profile_answer(request.question)
    observe(result.mode, stages)
    elapsed = round((time.perf_counter() - start) * 1000, 1)
    log.info("request_id=%s mode=%s latency_ms=%s", request_id, result.mode, elapsed)
    if result.mode in {"not_configured", "unavailable"}:
        raise HTTPException(503, detail={"request_id": request_id, "message": result.text})
    if result.mode == "invalid":
        raise HTTPException(422, detail=result.text)
    response = asdict(result)
    response.pop("context", None)
    return {**response, "request_id": request_id, "latency_ms": elapsed}
