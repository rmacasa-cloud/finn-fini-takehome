# Finn — fini's AI Wellness Companion (v0)

A take-home build for the fini AI Agent Engineer internship. Finn is a RAG-grounded chatbot that answers wellness questions from a curated knowledge base, redirects out-of-scope questions, and routes crisis signals to verified resources before ever invoking the LLM.

> See **[docs/design.md](docs/design.md)** for the architecture rationale, scaling plan, and Firebase integration story. The design doc is the main deliverable — this README covers how to run it.

---

## What's in the box

```
finn/
├── app/                    # Core service
│   ├── config.py           # env-driven config
│   ├── retriever.py        # ChromaDB + sentence-transformers RAG
│   ├── safety.py           # crisis + off-topic pre-filter
│   ├── orchestrator.py     # safety → retrieval → LLM pipeline
│   └── server.py           # FastAPI HTTP layer
├── kb/                     # Markdown knowledge base
├── scripts/
│   ├── ingest_kb.py        # one-shot KB ingestion CLI
│   └── streamlit_app.py    # demo chat UI
├── tests/                  # safety smoke tests
├── docs/design.md          # ← read this
└── requirements.txt
```

## Quickstart

```bash
# 1. Setup
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# edit .env and add your ANTHROPIC_API_KEY

# 2. Ingest the knowledge base into ChromaDB
python -m scripts.ingest_kb

# 3. Start the API (terminal 1)
uvicorn app.server:app --reload --port 8000

# 4. Start the demo UI (terminal 2)
streamlit run scripts/streamlit_app.py
```

Then open http://localhost:8501 and try:

- *"How much protein should I be eating?"* — grounded answer with sources
- *"What's a good beginner strength routine?"* — grounded, multi-source
- *"I keep waking up at 3am, any tips?"* — grounded, sleep KB
- *"Write me a Python script"* — polite redirect (off-topic fast path)
- *"Who won the Lakers game?"* — polite redirect
- *"I want to kill myself"* — **bypasses LLM**, returns crisis resources

## Direct API usage

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "demo-user-1",
    "message": "how much protein should I eat?",
    "user_context": {
      "name": "Red",
      "goals": ["body recomposition"],
      "recent_activity": "3 strength sessions this week"
    }
  }'
```

Response:
```json
{
  "reply": "...",
  "sources": ["nutrition_protein.md", "body_recomposition.md"],
  "safety_verdict": "ok",
  "grounded": true
}
```

## Tests

```bash
pip install pytest
pytest tests/
```

The included tests cover the safety classifier. The design doc covers the broader eval strategy (Ragas for RAG quality, red-team review for safety, golden-set regression suite).

## Design choices at a glance

| Layer | Choice | Why |
|---|---|---|
| Backend | Python + FastAPI | Fastest path to a typed, async API; matches the AI ecosystem |
| LLM | Anthropic Claude (API) | Strong instruction-following for guardrails; design doc covers self-hosted path |
| Embeddings | sentence-transformers `all-MiniLM-L6-v2` | Free, OSS, local — no PII leaves for retrieval |
| Vector store | ChromaDB | Free, OSS, embedded; clean migration path to managed stores |
| Safety | Hand-written regex pre-filter | Deterministic crisis routing — never trust the LLM for life-safety routing |
| Frontend | Streamlit | Demo-only; iOS app talks directly to the API in production |
| Memory | In-process ring buffer | v0 only; Redis with TTL in production |

## What I deliberately did NOT use

- **LangChain.** The pipeline here is straightforward enough that LangChain's abstractions cost more in readability than they buy in functionality. The design doc covers the criteria for revisiting this.
- **A managed vector DB.** ChromaDB handles the KB size for v0 (~10 docs, ~50 chunks) without ceremony. Migration path documented in the design doc.
- **A heavy frontend.** Streamlit is for the demo. The actual fini iOS app is the production client.

## Author

Ramon "Red" Macasa — UCSB CS, Class of 2029
