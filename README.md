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

## Staging and hosted demo

CI builds and starts both containers and checks HTTP health, authentication and missing-credential handling without calling a paid model. These containers are temporary CI staging services, not a persistent deployment.

To run a real model integration check, set the repository Actions secret OPENAI_API_KEY, then run the **Live LLM smoke test** workflow manually. It makes paid API calls on synthetic policy text. Never paste secrets into issues, commits or logs.

For a private hosted Streamlit demo, deploy app.py from main after merge. Configure OPENAI_API_KEY, REQUIRE_UI_PASSWORD=1 and a strong UI_DEMO_PASSWORD as secret environment settings; use host-level private access in addition to the basic demo password. Never expose the unauthenticated local UI publicly. Keep the API private unless TLS, rate limits, and stronger authentication are configured. This is a synthetic-data portfolio demonstration, not a regulated enterprise production service.

## Performance profiling

The manual Live LLM smoke test now performs two sequential requests: cold query cache and warm query cache. It reports lexical retrieval, document vector loading, query embedding, vector scoring, rank fusion, record lookup, LLM call, validation and total latency in milliseconds. It fails if semantic retrieval silently falls back. Query embeddings are cached in process (128 entries, model and credential scoped); no generated answers are cached, and record lookups remain fresh. Use synthetic questions only. The cache-hit indicator is intended for sequential tests; concurrent activity can affect its measurement. Two requests are not a P95 benchmark. Previous smoke timings included a redundant embedding probe and are not directly comparable.

## Live performance benchmark

Manually run Live performance benchmark with 12 requests and one worker first. Compare gpt-4o-mini and gpt-4.1-mini in separate runs with identical inputs and settings (model access required). Optional streaming measures first content-token latency; streamed JSON is buffered and validated before display, not shown unvalidated. Reports successful-request P50/P95/P99 (nearest rank), mean, throughput, errors, expected-source hits and token counts. Supply current provider rates per million tokens to estimate cost; missing usage and retries limit estimates. No hard spending guarantee. Three repeated synthetic questions are a small workload, not a quality or production scale test. Cache-hit timing is only reliable sequentially. Maximum 50 requests and five workers per run. Prompt is compact and completion cap is 350 tokens; verify quality before claiming improvement.

## Policy quality regression

Manual **Live policy quality evaluation** runs 14 synthetic policy questions, including two unsupported or adversarial questions. Expected answer terms, source document and abstention are checked; semantic retrieval must succeed. These are heuristic checks and may reject valid paraphrases or accept incomplete answers. They do not establish factual entailment or a hallucination rate. Review failures before release. Live tests incur provider charges; no automatic paid runs are enabled.

## Operational controls

Authenticated GET /metrics reports process-local request modes, reported tokens and mean latency over up to 1,000 recent completed requests. Both UI and API enforce a shared per-process sliding window (RAG_REQUESTS_PER_MINUTE, default 30). Separate containers/workers have separate budgets; this is not distributed rate limiting or a hard spending cap. Metrics omit questions and answers. Keep behind private host access and TLS; do not expose the demo as a public healthcare service. For persistent telemetry, export aggregate metrics to a managed monitoring service.

### Quality diagnostics
The quality workflow logs only its fixed synthetic test questions, reference answers, generated answers and cited source IDs for manual review. Case 9 checks correction, resubmission, review and approval with accepted wording variants, retaining the old exact keyword flag for comparison. Concept matching does not establish negation, factual entailment or hallucination rate; inspect answers before declaring quality acceptable. Never run this workflow on private or real patient data.

## LangGraph orchestration

The active RAG pipeline is a compiled StateGraph with input validation, deterministic read-only record lookup, hybrid policy retrieval, and grounded generation/citation validation. Conditional edges stop early for invalid requests, missing configuration, unavailable evidence, or abstention. The graph does not let an LLM choose arbitrary tools, execute writes, or automatically decide claims. Human review is recommended on abstention; no persisted human approval workflow or agent memory is implemented. Existing API, UI and benchmark entry points remain unchanged. Re-run live evaluation and benchmark after this change.
