# Chapter 30: Send each question to the right agent: product questions or the shopping cart

**What it tests:** Two worker agents behind an intent router: a product QA agent (items and reviews tools) and a shopping cart agent (cart tools), each with its own tool node, in one LangGraph graph with Postgres memory.

## Inputs

- `OPENAI_API_KEY` in the course `.env`
- Chapter 00's Postgres running (localhost:5433).
- Qdrant running (chapter 00) with chapter 12's hybrid collection. Skipped chapter 12? `uv run python catch_up.py` (no OpenAI).
- Chapter 24's reviews collection. Skipped it? `uv run python catch_up_reviews.py` (calls OpenAI: about 7 million tokens, roughly $0.15).
- The conversation tables in `langgraph_db`. Skipped chapter 23? `uv run python catch_up_memory.py`.

## Outputs

- "Can I get some earphones and a laptop? ... positive and negative reviews" answered by the product QA agent
- A follow-up on the same thread, "Add the best reviewed earphones from your suggestions to my cart", handled by the cart agent

## How to run

```
uv sync
uv run python catch_up.py            # only if you skipped chapter 12
uv run python catch_up_reviews.py    # only if you skipped chapter 24
uv run python catch_up_memory.py     # only if you skipped chapter 23
uv run python shopping_cart_agent.py
```

## Files

| File | What it does |
|---|---|
| `shopping_cart_agent.py` | The bootcamp notebook as a script |
| `shopping_cart_agent.ipynb` | The bootcamp's notebook (Week 5, `02-Shopping-Cart-Agent`) |
| `utils/tools.py` | The bootcamp's tools for Week 5: items, reviews, shopping cart and warehouse tools |
| `utils/utils.py` | The bootcamp's helpers |

## Changes from the original

- Product IDs in the examples changed to products in the course's 1,000-product sample (the originals are not in it).
- `instructor` pinned to 1.14.5; keys loaded from the course `.env`.
