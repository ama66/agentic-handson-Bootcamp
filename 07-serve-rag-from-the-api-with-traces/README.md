# Chapter 07: Serve the RAG pipeline from an API, and watch every step in LangSmith

**What it tests:** putting chapter 06's RAG pipeline behind a FastAPI endpoint (`POST /rag`), with the chat page as its client, and tracing each step (embed, retrieve, format, prompt, answer) in LangSmith.

## Inputs (what you need before you run it)

- Docker Desktop, running
- Chapter 00's databases running (`docker compose up -d` in `00-start-the-databases`). This chapter joins their network and uses their Qdrant.
- Chapter 05's 50 products in Qdrant. Skipped chapter 05? Run `uv sync` then `uv run python catch_up.py` here (no OpenAI calls).
- In the course `.env`: `OPENAI_API_KEY`, and for the traces `LANGSMITH_API_KEY` with `LANGSMITH_TRACING=true` (the API also reads `GROQ_API_KEY` and `GOOGLE_API_KEY`)
- Port 8000 and 8501 free: stop chapter 02's or 03's services first (`docker compose down` in their folders)

## Outputs (what you get when you run it)

- The API at http://localhost:8000 with `POST /rag` (docs at http://localhost:8000/docs)
- The chat page at http://localhost:8501, now a shopping assistant that answers from the products in Qdrant
- An answer when you call `/rag` yourself
- In LangSmith (project from `LANGSMITH_PROJECT`, `agentic-bootcamp-coding-gym` by default): one `rag_pipeline` trace per question, with its five steps inside: `retrieve_data` → `embed_query`, `format_retrieved_context`, `build_prompt`, `generate_answer`, plus the token counts

## How to run (PowerShell)

```
uv sync                                   # first time only
uv run python catch_up.py                 # only if you skipped chapter 05
docker compose up --build -d
Invoke-RestMethod -Method Post -Uri http://localhost:8000/rag/ -ContentType 'application/json' -Body '{"query":"What kind of earphones can I get?"}'
start http://localhost:8501
start https://smith.langchain.com          # Tracing → your project → the newest rag_pipeline run
docker compose down                       # when you are done
```

## Files

| File | What it does |
|---|---|
| `apps/api/src/api/agents/retrieval_generation.py` | The RAG pipeline, each step marked with `@traceable` so LangSmith records it |
| `apps/api/src/api/api/endpoints.py` | `POST /rag`: takes `{"query": ...}`, runs the pipeline, returns `{"answer": ...}` |
| `apps/api/src/api/api/models.py` | The request and response shapes |
| `apps/api/src/api/app.py` | The FastAPI app |
| `apps/chatbot_ui/src/chatbot_ui/app.py` | The chat page, which sends each question to `/rag` |
| `docker-compose.yml` | Starts the API and the page on chapter 00's network |
| `catch_up.py` | Loads chapter 05's 50 products into Qdrant from ready-made embeddings |
| `apps/api/src/api/agents/agents.py` | Left from the bootcamp's earlier `/chat` step. Not used in this chapter. |

## Changes from the original (Week 1, `001. JAN 12 End-to-end AI Engineering bootcamp Prep`)

- `docker-compose.yml` reads keys from the course `.env` and uses chapter 00's Qdrant (network `course_default`) instead of starting its own.
- `endpoints.py` can be pointed at another Qdrant with `QDRANT_URL` (default `http://qdrant:6333`, as in the original).
- `config.py` also reads `../.env` and ignores extra keys.
- The retriever eval (`apps/api/evals/eval_retriever.py`) moved to chapter 09, where it is used.
- The original code writes token counts under the key `usage_metdata` (a typo). It is left as is, so it matches the bootcamp's traces.
