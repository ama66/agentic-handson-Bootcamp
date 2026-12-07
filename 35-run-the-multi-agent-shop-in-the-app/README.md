# Chapter 35: Run the multi-agent shop in the app: answers, cart and stock

**What it tests:** Week 5 in the app: the API runs the coordinator with the product QA, shopping cart and warehouse manager agents; the chat page streams the answer and gets a Shopping Cart tab next to Suggestions.

## Inputs

- Docker Desktop; chapter 00's databases running (Qdrant, and Postgres with the cart and stock tables)
- Qdrant running (chapter 00) with chapter 12's hybrid collection. Skipped chapter 12? `uv run python catch_up.py` (no OpenAI).
- Chapter 24's reviews collection. Skipped it? `uv run python catch_up_reviews.py` (calls OpenAI: about 7 million tokens, roughly $0.15).
- The conversation tables in `langgraph_db`. Skipped chapter 23? `uv run python catch_up_memory.py`.
- In the course `.env`: `OPENAI_API_KEY`, `LANGSMITH_API_KEY`
- Ports 8000 and 8501 free

## Outputs

- The chat page at http://localhost:8501: ask, add to cart, reserve; the sidebar's Shopping Cart tab shows the cart
- `POST /agent` streams the final result with the answer, the products used and the shopping cart

## How to run

```
uv sync
uv run python catch_up.py
uv run python catch_up_reviews.py
uv run python catch_up_memory.py
docker compose up --build -d
start http://localhost:8501
docker compose down
```

## Files

| File | What it does |
|---|---|
| `apps/api/src/api/agents/graph.py` | The coordinator graph and the streaming wrapper |
| `apps/api/src/api/agents/agents.py` | The four agents |
| `apps/api/src/api/agents/tools.py` | All the tools |
| `apps/api/src/api/agents/prompts/*.yaml` | The four agents' prompts |
| `apps/chatbot_ui/src/chatbot_ui/app.py` | The chat page with Suggestions and Shopping Cart tabs |
| `docker-compose.yml` | Starts the API and the page on chapter 00's network |

## Changes from the original

- `docker-compose.yml` reads keys from the course `.env` and uses chapter 00's Qdrant and Postgres.
- `QDRANT_URL`, `POSTGRES_URL`, `POSTGRES_HOST`, `POSTGRES_PORT` can override the addresses.
- The root `pyproject.toml` is a workspace with the two apps (as in earlier weeks), so the Dockerfiles' `uv sync --package` works.
