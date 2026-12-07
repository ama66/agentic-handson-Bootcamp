# Chapter 43: Pause the agent before it changes the cart, and wait for a person's OK

**What it tests:** Human in the loop: when the cart agent wants to call `add_to_shopping_cart`, the graph goes to a `hitl_add_to_cart` node that calls `interrupt()`. The run stops and is saved; resuming with `Command(resume={"confirmed": True/False})` adds the items or cancels.

## Inputs

- `OPENAI_API_KEY` in the course `.env`
- Chapter 00's Postgres running (localhost:5433) with the cart and stock tables.
- Qdrant running (chapter 00) with chapter 12's hybrid collection. Skipped chapter 12? `uv run python catch_up.py` (no OpenAI).
- Chapter 24's reviews collection. Skipped it? `uv run python catch_up_reviews.py` (calls OpenAI, about $0.15).
- The conversation tables. Skipped chapter 23? `uv run python catch_up_memory.py`.

## Outputs

- A run that stops at the interrupt, with the items it wants to add
- Resumed with `confirmed: True`: the items are added
- A second thread resumed with `confirmed: False`: "You have rejected the addition of items to the cart."

## How to run

```
uv sync
uv run python catch_up.py; uv run python catch_up_reviews.py; uv run python catch_up_memory.py   # only what you skipped
uv run python human_in_the_loop.py
```

## Files

| File | What it does |
|---|---|
| `human_in_the_loop.py` | The bootcamp notebook as a script |
| `human_in_the_loop.ipynb` | The bootcamp's notebook (Week 7, `01-Human-In-The-Loop`) |
| `utils/` | The bootcamp's tools and helpers |

## Changes from the original

- Groq's `llama-3.3-70b-versatile` was shut down (Aug 2026): the code uses `groq/openai/gpt-oss-120b`.
- Product IDs changed to products in the course's 1,000-product sample.
- Keys loaded from the course `.env`.
