# Chapter 13: Put the search results in a better order with a reranker

**What it tests:** reranking. Hybrid search finds 20 candidate products fast; then a reranker (Cohere `rerank-v4.0-pro`) reads the question together with each product's text and scores how well they match, which usually gives a better order than the search scores.

## Inputs

- Qdrant running (chapter 00) with chapter 12's hybrid collection `Amazon-items-collection-01-hybrid-search`. Skipped chapter 12? `uv run python catch_up.py` (no OpenAI).
- In the course `.env`: `OPENAI_API_KEY` and `CO_API_KEY` (a Cohere key; free trial keys at https://dashboard.cohere.com/api-keys)

## Outputs

For the question (default "Can I get a tablet?"):
1. The first 10 of the 20 products in hybrid search order
2. The first 10 after reranking, each with its old position and Cohere's relevance score (0 to 1)

## How to run

```
uv sync
uv run python catch_up.py        # only if you skipped chapter 12
uv run python rerank.py
uv run python rerank.py "a mouse for gaming?"
```

## Files

| File | What it does |
|---|---|
| `rerank.py` | Hybrid search for 20 products, then Cohere rerank |
| `reranking.ipynb` | The bootcamp's notebook (Week 2, `04-Reranking`) |
| `hybrid_search.py`, `catch_up.py` | Chapter 12's code, for the catch-up |
