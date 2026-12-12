# healthcare claims AI copilot — production-oriented portfolio

Independent synthetic-data project, not an employer production deployment. The LLM generates answers from retrieved policy evidence and allowlisted record lookups. Documents are grounding, not prewritten replies. No key or a failed model call results in an explicit status, not a document dump.

## Architecture

Streamlit or authenticated FastAPI → record-ID routing → paragraph-level TF-IDF and OpenAI embeddings → reciprocal rank fusion → grounded OpenAI JSON generation → citation ID validation → answer or abstention. Embeddings persist in a local SQLite cache keyed by model and content. This small-corpus implementation uses exact cosine scoring, not pgvector, ANN or a cross-encoder.

## Local setup (Python 3.11)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit .env locally with your own OPENAI_API_KEY and a random APP_API_TOKEN (generate with python -c "import secrets; print(secrets.token_urlsafe(32))"). Never commit the file. Use synthetic questions only. API requests incur provider charges.

```powershell
streamlit run app.py
# or start API in another terminal
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Sample: What are common claim denial reasons? Or ask why CLM1002 has its recorded status. UI is local only; API requires bearer token. For Docker, run docker compose up --build and open http://localhost:8501 (API: http://localhost:8000). Existing record lookup and dashboards are preserved.

## Tests and evaluation

```bash
python -m unittest discover -s tests -v
python -m eval.run
python -m eval.run --hybrid
```

Three-question smoke test measures document hit@4 and retrieval latency, not answer quality. Hybrid mode can fall back to lexical if embeddings fail. Tests mock external model calls. No results or performance claims are published until measured.

## Deployment checklist

- Keep private until TLS, individual user authentication, rate limiting, privacy checks, load tests and external monitoring are configured.
- Use a managed secret store, restrict egress, set provider budgets, use synthetic data only.
- Health checks process; readiness checks config/index, not live model availability. API logs request IDs, modes and latency without questions.
- Source-ID validation does not prove entailment. Human review is required; do not make automated claims or lending decisions.
- Next: larger labeled evaluation dataset, answer-faithfulness tests, token usage tracking, distributed tracing, pgvector if corpus grows, orchestration and cloud deployment. No real users or compliance certification claimed.
