# Chapter 24: Put the product reviews in Qdrant, and give the agent a tool that searches them

**What it tests:** A second collection and a second tool: the reviews of the 1,000 products are embedded into `Amazon-reviews-collection-01` (with a `parent_asin` index), and `get_formatted_reviews_context` searches reviews of chosen products only (a prefiltered search).

## Inputs

- `OPENAI_API_KEY` in the course `.env` (embedding all 122,840 reviews: about 7 million tokens, roughly $0.15)
- The reviews file in the course `data` folder (chapter 04)
- Qdrant running (chapter 00) with chapter 12's hybrid collection. Skipped chapter 12? `uv run python catch_up.py` (no OpenAI).

## Outputs

- `Amazon-reviews-collection-01` with one point per review (skipping the few longer than 8,192 tokens)
- Reviews matching "bad quality" for one product, then for two products, then 20 of them

## How to run

```
uv sync
uv run python catch_up.py            # only if you skipped chapter 12
uv run python multiple_tools.py
```

## Files

| File | What it does |
|---|---|
| `multiple_tools.py` | The bootcamp notebook as a script: creates and fills the reviews collection, then the reviews search tool |
| `multiple_tools.ipynb` | The bootcamp's notebook (Week 4, `02-Multiple-Tools`), data path changed to `../data/` |
| `catch_up_reviews.py` | The same loading in one short script, for later chapters' catch-up |
| `catch_up.py`, `hybrid_search.py` | Build chapter 12's hybrid collection |

## Changes from the original

- Data path changed to the course `data` folder.
- The script loads the keys from the course `.env`.
