# Chapter 15: Show the products the answer used, with pictures and prices, next to the chat

**What it tests:** Week 2 put together in the app. The API now uses hybrid search (chapter 12), a prompt loaded from a YAML file (chapter 14) and a structured answer with references (chapter 11). For each referenced product it looks up the image and price in Qdrant, and the chat page shows them in a "Suggestions" sidebar.

## Inputs

- Docker Desktop, running; chapter 00's databases running (this chapter uses their Qdrant)
- Chapter 12's hybrid collection `Amazon-items-collection-01-hybrid-search`. Skipped it? `uv sync` then `uv run python catch_up.py` (no OpenAI).
- In the course `.env`: `OPENAI_API_KEY`, `LANGSMITH_API_KEY` (traces); the API also reads `GROQ_API_KEY`, `GOOGLE_API_KEY`
- Ports 8000 and 8501 free (stop chapter 07's services: `docker compose down` in its folder)

## Outputs

- `POST /rag` now returns `{"answer": ..., "used_context": [{"image_url", "price", "description"}, ...]}`
- The chat page at http://localhost:8501 with a sidebar listing the products the answer used: picture, short description, price
- In LangSmith, each trace's `generate_answer` step shows the structured answer with its references

## How to run (PowerShell)

```
uv sync
uv run python catch_up.py            # only if you skipped chapter 12
docker compose up --build -d
Invoke-RestMethod -Method Post -Uri http://localhost:8000/rag/ -ContentType 'application/json' -Body '{"query":"Can I get a tablet for my kid?"}' | ConvertTo-Json -Depth 4
start http://localhost:8501
docker compose down                  # when you are done
```

## Files

| File | What it does |
|---|---|
| `apps/api/src/api/agents/retrieval_generation.py` | Hybrid retrieval, YAML prompt, Instructor answer with references, and `rag_pipeline_wrapper` that adds image and price |
| `apps/api/src/api/agents/prompts/retrieval_generation.yaml` | The RAG prompt |
| `apps/api/src/api/agents/utils/prompt_management.py` | Loads a prompt from YAML or from LangSmith |
| `apps/api/src/api/api/models.py`, `endpoints.py` | `/rag` request and response, with `used_context` |
| `apps/chatbot_ui/src/chatbot_ui/app.py` | The chat page with the Suggestions sidebar |
| `docker-compose.yml` | Starts the API and the page on chapter 00's network |
| `hybrid_search.py`, `catch_up.py` | Chapter 12's code, for the catch-up |

## Changes from the original (Week 2, `002. JAN 16 Office Hours`)

- `docker-compose.yml` reads keys from the course `.env` and uses chapter 00's Qdrant.
- `QDRANT_URL` can override the Qdrant address (default `http://qdrant:6333`, as in the original).
- `config.py` also reads `../.env` and ignores extra keys.
- The retriever eval in the original is the same as Week 1's: it's in chapter 09.
