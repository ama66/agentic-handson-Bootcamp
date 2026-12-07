# Chapter 46: Load the items and reviews collections into a Qdrant Cloud cluster

**What it tests:** Moving to a managed vector database: the same ingestion as chapters 12 and 24, pointed at a Qdrant Cloud cluster with an API key.

## Inputs

- A Qdrant Cloud cluster (free tier at https://cloud.qdrant.io) and its URL and API key, in the course `.env` as `QDRANT_CLOUD_URL` and `QDRANT_CLOUD_API_KEY`
- `OPENAI_API_KEY` (embeds the 1,000 products and the reviews again: roughly $0.15)
- The two data files in the course `data` folder

## Outputs

- In your cluster: `Amazon-items-collection-01-hybrid-search` (dense + BM25) and `Amazon-reviews-collection-01`
- Hybrid search and prefiltered review search working against the cloud

## How to run

```
uv sync
uv run python qdrant_cloud.py
```

## Files

| File | What it does |
|---|---|
| `qdrant_cloud.py` | The bootcamp notebook as a script |
| `qdrant_cloud.ipynb` | The bootcamp's notebook (Week 7, `04-Qdrant-Cloud`) |

## Changes from the original

- The settings are named `QDRANT_CLOUD_URL` / `QDRANT_CLOUD_API_KEY` instead of `QDRANT_URL` / `QDRANT_API_KEY`: the course apps read `QDRANT_URL` from the same `.env`, and would otherwise all switch to the cloud.
- Data paths point at the course `data` folder.
