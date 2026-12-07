# Chapter 34: Add a warehouse manager agent that the coordinator plans with

**What it tests:** A third worker agent with the warehouse tools; the coordinator now plans across three agents: find products and reviews, add to the cart, check and reserve stock.

## Inputs

- `OPENAI_API_KEY` in the course `.env`
- Chapter 00's Postgres running (localhost:5433).
- Qdrant running (chapter 00) with chapter 12's hybrid collection. Skipped chapter 12? `uv run python catch_up.py` (no OpenAI).
- Chapter 24's reviews collection. Skipped it? `uv run python catch_up_reviews.py` (calls OpenAI: about 7 million tokens, roughly $0.15).
- The conversation tables in `langgraph_db`. Skipped chapter 23? `uv run python catch_up_memory.py`.

## Outputs

- An answer to a request that needs all three agents: earphones, a laptop bag and waterproof speakers, the best reviewed added to the cart and reserved in a warehouse
- The coordinator's plan

## How to run

```
uv sync
uv run python catch_up.py
uv run python catch_up_reviews.py
uv run python catch_up_memory.py
uv run python warehouse_manager_agent.py
```

## Files

| File | What it does |
|---|---|
| `warehouse_manager_agent.py` | The bootcamp notebook as a script |
| `warehouse_manager_agent.ipynb` | The bootcamp's notebook (Week 5, `06-Warehouse-Manager-Agent`) |
| `utils/tools.py` | The bootcamp's tools for Week 5: items, reviews, shopping cart and warehouse tools |
| `utils/utils.py` | The bootcamp's helpers |

## Changes from the original

- Product IDs in the examples changed to products in the course's 1,000-product sample (the originals are not in it).
- `instructor` pinned to 1.14.5; keys loaded from the course `.env`.
