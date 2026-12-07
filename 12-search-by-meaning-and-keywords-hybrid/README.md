# Chapter 12: Search the products by meaning and by keywords at once (hybrid search)

**What it tests:** hybrid retrieval. Each product gets two vectors in one Qdrant collection: a dense OpenAI embedding (meaning) and a sparse BM25 vector (keywords, computed by Qdrant). A search takes the top 20 from each and merges them with RRF (reciprocal rank fusion), plain or weighted 3:1 toward meaning.

## Inputs

- Qdrant running (chapter 00). It must be a recent Qdrant (the course's compose uses `qdrant/qdrant:latest`), because Qdrant itself makes the BM25 vectors (`Document(model="qdrant/bm25")`).
- The product file in the course `data` folder (chapter 04)
- `OPENAI_API_KEY` in the course `.env` (to embed the 1,000 products, about $0.01; or `--ready` to use the ready-made embeddings)

## Outputs

- A Qdrant collection `Amazon-items-collection-01-hybrid-search` with all 1,000 products, each with a `text-embedding-3-small` vector and a `bm25` sparse vector, and a keyword index on `parent_asin`. Later chapters (13, 15 and on) use it.
- For "Can I get a tablet?": the top 8 products three ways, meaning only, hybrid RRF and weighted hybrid, so you can compare.

## How to run

```
uv sync
uv run python hybrid_search.py                       # or: --ready
uv run python hybrid_search.py --search "wireless mouse for gaming"
```

## Files

| File | What it does |
|---|---|
| `hybrid_search.py` | Creates the hybrid collection, loads the 1,000 products, compares three searches |
| `hybrid_search.ipynb` | The bootcamp's notebook (Week 2, `03-Hybrid-Search`), data path changed to `../data/` |
| `catch_up.py` | Builds the hybrid collection from ready-made embeddings (used by later chapters' catch-up) |
