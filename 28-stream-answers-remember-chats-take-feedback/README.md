# Chapter 28: Stream answers, remember each chat, and take thumbs up/down in the app

**What it tests:** Week 4 in the app: `POST /agent` streams progress and the final answer as server-sent events, keeps each browser session's conversation in Postgres (`thread_id`), searches items and reviews; `POST /submit_feedback` sends the chat page's thumbs and comments to LangSmith. The two MCP servers run alongside.

## Inputs

- Docker Desktop; chapter 00's databases running (this chapter uses their Qdrant and Postgres)
- Qdrant running (chapter 00) with chapter 12's hybrid collection. Skipped chapter 12? `uv run python catch_up.py` (no OpenAI).
- The reviews collection `Amazon-reviews-collection-01` from chapter 24. Skipped it? `uv run python catch_up_reviews.py` (this one calls OpenAI: about 7 million tokens, roughly $0.15, 5-10 minutes).
- The conversation tables in Postgres from chapter 23. Skipped it? `uv run python catch_up_memory.py`.
- In the course `.env`: `OPENAI_API_KEY`, `LANGSMITH_API_KEY`
- Ports 8000, 8001, 8002, 8501 free (stop chapters 22 and 26's services)

## Outputs

- The chat page at http://localhost:8501: progress messages while the agent works, then the answer; follow-ups that remember the conversation; 👍/👎 and a comment box
- In LangSmith: thumbs and comments attached to the answer's trace

## How to run

```
uv sync
uv run python catch_up.py            # only if you skipped chapter 12
uv run python catch_up_reviews.py    # only if you skipped chapter 24
uv run python catch_up_memory.py     # only if you skipped chapter 23
docker compose up --build -d
start http://localhost:8501
docker compose down
```

## Files

| File | What it does |
|---|---|
| `apps/api/src/api/agents/graph.py` | The graph and `agent_stream_wrapper` (PostgresSaver + streaming as SSE) |
| `apps/api/src/api/agents/tools.py` | Items and reviews search tools |
| `apps/api/src/api/api/endpoints.py` | `POST /agent` (streaming) and `POST /submit_feedback` |
| `apps/api/src/api/api/processors/submit_feedback.py` | Sends feedback to LangSmith |
| `apps/chatbot_ui/src/chatbot_ui/app.py` | The chat page: streaming, session thread ID, feedback buttons |
| `apps/*_mcp_server/` | The two MCP servers from chapter 26 |
| `docker-compose.yml` | Starts all four services on chapter 00's network |

## Changes from the original

- `docker-compose.yml` reads keys from the course `.env` and uses chapter 00's Qdrant and Postgres.
- `QDRANT_URL` and `POSTGRES_URL` can override the addresses.
- `instructor`, `mcp`, `fastmcp`, `langchain-mcp-adapters` pinned to the bootcamp's versions.
