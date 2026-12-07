# Chapter 42: Route between models and track cache hits in the app

**What it tests:** Week 6 in the app: every agent calls models through LiteLLM with a fallback list (`gpt-4.1`, then Groq), loads a prompt per model from YAML, and logs cached tokens to LangSmith.

## Inputs

- Docker; chapter 00's databases running
- Qdrant running (chapter 00) with chapter 12's hybrid collection. Skipped chapter 12? `uv run python catch_up.py` (no OpenAI).
- Chapter 24's reviews collection. Skipped it? `uv run python catch_up_reviews.py` (calls OpenAI, about $0.15).
- The conversation tables. Skipped chapter 23? `uv run python catch_up_memory.py`.
- In the course `.env`: `OPENAI_API_KEY`, `GROQ_API_KEY`, `LANGSMITH_API_KEY`
- Ports 8000 and 8501 free (stop chapter 35 first)

## Outputs

- The chat page at http://localhost:8501 working as in chapter 35, now with model fallback
- In LangSmith: each agent span's model and `cached_tokens`

## How to run

```
uv sync
docker compose up --build -d
start http://localhost:8501
docker compose down
```

## Files

| File | What it does |
|---|---|
| `apps/api/src/api/agents/agents.py` | The four agents, with LiteLLM routing and cached-token logging |
| `apps/api/src/api/agents/prompts/*.yaml` | One prompt per model per agent |
| `apps/api/src/api/agents/graph.py`, `tools.py` | As in chapter 35 |
| `docker-compose.yml` | Starts the API and the page on chapter 00's network |

## Changes from the original

- Groq's `llama-3.3-70b-versatile` was shut down (Aug 2026): the code uses `groq/openai/gpt-oss-120b`, Groq's replacement.
- Product IDs changed to products in the course's 1,000-product sample.
- `google-adk` 1.25.1 and `a2a-sdk` 0.3 pinned (the bootcamp's versions); keys loaded from the course `.env`.
- Week 6's backend files were combined with Week 5's API (the bootcamp shipped only the changed files).
- `trace_id` is set to "" first: without LangSmith tracing it was never set and the coordinator crashed.
