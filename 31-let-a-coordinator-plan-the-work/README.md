# Chapter 31: Let a coordinator agent plan the work and hand tasks to the worker agents

**What it tests:** A coordinator (supervisor) agent replaces the router: it writes a plan, a list of steps each naming a worker agent and its task, and hands them out in order until the request is done.

## Inputs

- `OPENAI_API_KEY` in the course `.env`
- Chapter 00's Postgres running (localhost:5433).
- Qdrant running (chapter 00) with chapter 12's hybrid collection. Skipped chapter 12? `uv run python catch_up.py` (no OpenAI).
- Chapter 24's reviews collection. Skipped it? `uv run python catch_up_reviews.py` (calls OpenAI: about 7 million tokens, roughly $0.15).
- The conversation tables in `langgraph_db`. Skipped chapter 23? `uv run python catch_up_memory.py`.

## Outputs

- The answer to "Can I get some earphones and a laptop bag? Could you get user reviews for these and add the best reviewed ones to my cart?"
- The coordinator's plan, e.g. `product_qa_agent -> Fetch ... reviews`, `shopping_cart_agent -> Add the best reviewed ...`

## How to run

```
uv sync
uv run python catch_up.py
uv run python catch_up_reviews.py
uv run python catch_up_memory.py
uv run python coordinator_agent.py
```

## Files

| File | What it does |
|---|---|
| `coordinator_agent.py` | The bootcamp notebook as a script |
| `coordinator_agent.ipynb` | The bootcamp's notebook (Week 5, `03-Coordinator-Agent`) |
| `utils/tools.py` | The bootcamp's tools for Week 5: items, reviews, shopping cart and warehouse tools |
| `utils/utils.py` | The bootcamp's helpers |

## Changes from the original

- Printing the plan works whether the state comes back as objects or as plain dicts (with a checkpointer it's dicts, and the original line failed).
- Keys loaded from the course `.env`.
