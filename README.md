# Healthcare Claims Policy RAG Assistant

Independent portfolio project using synthetic data and illustrative healthcare claims policies. This branch introduces a production-oriented RAG foundation; it is not a live enterprise deployment.

## Architecture

Streamlit → cached paragraph-level TF-IDF index → top-4 nonzero matches → optional OpenAI chat completion → validated source IDs or explicit abstention. Without an API key, or after a provider failure, the app returns labeled policy excerpts rather than pretending to generate an AI answer.

Claim lookup, claims KPIs and synthetic claims data remain available in Streamlit.

## Run locally

Python 3.10+ recommended.

```bash
python -m venv .venv
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Optional: copy .env.example to .env and configure your own OPENAI_API_KEY and OPENAI_MODEL. Never commit secrets. API calls may incur charges; only use synthetic, non-sensitive questions. Without a key, the app remains usable in retrieval-only mode.

## Tests

```bash
python -m unittest discover -s tests -v
````

Tests cover cache reuse, retrieval, no-key fallback, provider failures, invalid citations, abstention, and blank input. Tests mock the model provider; a live integration test and measured evaluation are still needed.

## Sample question

missing prior authorization?

## Limitations and next milestones

- Three small policy files; lexical retrieval is a baseline, not dense semantic or hybrid search.
- Similarity is not confidence. Source-ID validation prevents fabricated IDs, but does not establish factual entailment. Human review is required for consequential decisions.
- The index is cached per process; restart the app after editing policy files.
- Next: semantic embeddings, persistent vector store, hybrid retrieval and reranking, structured-data tool calling, FastAPI, authentication, evaluation, Docker, CI/CD, monitoring and cloud deployment.
- No production users, measured performance, compliance certification or employer affiliation is claimed.
