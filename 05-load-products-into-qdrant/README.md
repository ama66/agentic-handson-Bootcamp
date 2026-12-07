# Chapter 05: Load 50 Amazon products into Qdrant and find them by meaning

**What it tests:** embeddings and a vector database: the retrieval half of RAG.

## Inputs (what you need before you run it)

- Qdrant running: chapter 00 (`docker compose up -d` in its folder)
- The product file in the course `data` folder (chapter 04)
- `OPENAI_API_KEY` in the course `.env`, or use `--ready` to load ready-made embeddings with no OpenAI calls

## Outputs (what you get when you run it)

- A Qdrant collection `Amazon-items-collection-01` with 50 products, each with its embedding (1,536 numbers) and its description, image, price, rating and ID. See it at http://localhost:6333/dashboard
- The 5 closest products for the question "Do you have anything that can play vinyls?":

```
5. Search: Do you have anything that can play vinyls?
   0.535  B0C4NJPN4Q  LP&No.1 Record Player with External Speakers, 3 Speed Vintage Belt-Drive Vinyl T
   0.282  B0B5CYWHWV  Skovlys Avocado Stickers for Water Bottles,Vinyl Waterproof Stickers for Water B
   ...
```

## How to run

```
uv sync
uv run python load_products.py            # embeds with OpenAI (50 small calls)
uv run python load_products.py --ready    # or: ready-made embeddings, no OpenAI
```

## Files

| File | What it does |
|---|---|
| `load_products.py` | Prepares 50 products, embeds them, saves them in Qdrant, and searches |
| `load_products.ipynb` | The bootcamp's notebook: the same steps, cell by cell |
| `pyproject.toml`, `uv.lock` | This chapter's Python packages |

## Changes from the original (`001. JAN 12 .../notebooks/week_1/02-RAG-preprocessing-Amazon.ipynb`)

- `load_products.py` is new: the notebook's steps in one script. It starts the collection fresh each run, and has a `--ready` option that reads embeddings from `data/item_embeddings.jsonl` (made once with `text-embedding-3-small`).
- The notebook loads the course `.env` in a new first cell, and reads the data from the course `data` folder.
