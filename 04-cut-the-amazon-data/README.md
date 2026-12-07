# Chapter 04: Cut the Amazon Electronics data down to the bootcamp's 1,000 products and their reviews

**What it tests:** data preparation for RAG: filtering a huge dataset and taking a fixed random sample.

## Inputs (what you need before you run it)

- The two Amazon Reviews 2023 Electronics files from https://amazon-reviews-2023.github.io, left zipped:
  - `meta_Electronics.jsonl.gz` (1.3 GB, product info)
  - `Electronics.jsonl.gz` (6.5 GB, reviews)
- Both in your Downloads folder (or pass another folder)
- No API keys, no databases

## Outputs (what you get when you run it)

Two files in the course `data` folder (one folder up):

- `meta_Electronics_2022_2023_with_category_ratings_100_sample_1000.jsonl`: 1,000 products (5.6 MB)
- `Electornics_2022_2023_with_category_ratings_100_sample_1000.jsonl`: 122,840 reviews of those products (63 MB)

Every later chapter that uses product data reads these two files.

## How to run (PowerShell)

```
uv sync
uv run python cut_data.py "$HOME\Downloads"
```

It takes about 10 minutes. You should see:

```
1. Read 1,610,012 products. 17,290 are from 2022-2023, with a category and 100+ ratings.
2. Picked 1,000 products -> meta_Electronics_2022_2023_with_category_ratings_100_sample_1000.jsonl
3. Read ... reviews. Kept 122,840 for the 1,000 products -> Electornics_2022_2023_with_category_ratings_100_sample_1000.jsonl
```

## Files

| File | What it does |
|---|---|
| `cut_data.py` | Makes the two data files: the notebook's rules, reading the big files line by line |
| `explore_amazon_dataset.ipynb` | The bootcamp's notebook: the same cut, with charts. It loads everything into memory, so it needs a lot of RAM. |
| `pyproject.toml`, `uv.lock` | This chapter's Python packages |

## Changes from the original (`001. JAN 12 .../notebooks/week_1/01-explore-amazon-dataset.ipynb`)

- `cut_data.py` is new. It keeps the notebook's rules (first sold 2022 or later, has a category, 100+ ratings, `sample(n=1000, random_state=42)`, then the reviews of those products) but reads the files line by line and writes only the two final files, instead of the notebook's in-between files. It gives the same 1,000 products as the notebook.
- The notebook is copied with its outputs cleared, and its paths point to the course `data` folder (`../data`). It expects the two `.gz` files there.
