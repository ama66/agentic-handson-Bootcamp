# Chapter 39: Call the warehouse agent over A2A from the multi-agent LangGraph app

**What it tests:** Agents across services: the LangGraph coordinator keeps its product QA and cart agents local, and its warehouse manager node forwards the task to the remote A2A agent.

## Inputs

- `OPENAI_API_KEY` in the course `.env`
- Chapter 00's Postgres running (localhost:5433) with the stock table.
- Qdrant running (chapter 00) with chapter 12's hybrid collection. Skipped chapter 12? `uv run python catch_up.py` (no OpenAI).
- Chapter 24's reviews collection. Skipped it? `uv run python catch_up_reviews.py` (calls OpenAI, about $0.15).
- The conversation tables. Skipped chapter 23? `uv run python catch_up_memory.py`.
- The A2A server from chapter 38 running (port 10001)

## Outputs

- "What is the weather today?" turned away
- Availability of a product, answered by the remote warehouse agent
- "Reserve 5 units ... in the Berlin Distribution Center", reserved through A2A

## How to run

```
uv sync
uv run python catch_up.py; uv run python catch_up_reviews.py; uv run python catch_up_memory.py   # only what you skipped
cd apps/a2a_warehouse_manager_agent/warehouse_manager_agent && uv run python app.py   # second terminal
uv run python a2a_langgraph.py
```

## Files

| File | What it does |
|---|---|
| `a2a_langgraph.py` | The bootcamp notebook as a script |
| `a2a_langgraph.ipynb` | The bootcamp's notebook (Week 6, `04-Warehouse-Agent-A2A-LangGraph`) |
| `apps/a2a_warehouse_manager_agent/` | The A2A server from chapter 38 |

## Changes from the original

- Groq's `llama-3.3-70b-versatile` was shut down (Aug 2026): the code uses `groq/openai/gpt-oss-120b`, Groq's replacement.
- Product IDs changed to products in the course's 1,000-product sample.
- `google-adk` 1.25.1 and `a2a-sdk` 0.3 pinned (the bootcamp's versions); keys loaded from the course `.env`.
- When the remote agent answers, its reply is in the last message, not in `answer`; the script prints whichever is there.
