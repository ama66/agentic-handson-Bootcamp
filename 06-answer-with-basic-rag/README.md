# Chapter 06: Answer a shopping question using only the products in Qdrant (a basic RAG pipeline)

**What it tests:** RAG: retrieve the closest products, augment the prompt with them, generate the answer.

## Inputs (what you need before you run it)

- Qdrant running (chapter 00) with chapter 05's 50 products in `Amazon-items-collection-01`
- `OPENAI_API_KEY` in the course `.env`
- A question (optional): the default asks about earphones

Skipped chapter 05? Run `uv run python catch_up.py`. It loads the same 50 products from the ready-made embeddings, with no OpenAI calls.

## Outputs (what you get when you run it)

- The 10 products closest to your question, with their match scores
- An answer written by `gpt-5.4-nano` using only those products

```
Products found in Qdrant (closest first):
   0.521  B0BBF2VC6X  Volkano Ninja Kids Earphones for Boys with Carry Case and Keyring - 3.
   0.520  B0CH8DRD6K  2 Pack iPhone Wired Headphones with 3.5mm Jack,[Apple MFi Certified]Wi
   ...
Answer:
We have several kinds of earphones available:
1) Wired 3.5mm kids earphones (with safe volume limit) in a carry case (Volkano Ninja Kids Earphones, Red/Blue)
...
```

## How to run

```
uv sync
uv run python catch_up.py                                  # only if you skipped chapter 05
uv run python rag_pipeline.py
uv run python rag_pipeline.py "do you have a turntable?"
```

## Files

| File | What it does |
|---|---|
| `rag_pipeline.py` | The pipeline: retrieve, format, build the prompt, generate the answer |
| `catch_up.py` | Loads chapter 05's 50 products into Qdrant from the ready-made embeddings |
| `rag_pipeline.ipynb` | The bootcamp's notebook: the same pipeline, step by step |
| `pyproject.toml`, `uv.lock` | This chapter's Python packages |

## Changes from the original (`001. JAN 12 .../notebooks/week_1/03-RAG-pipeline.ipynb`)

- `rag_pipeline.py` holds the notebook's functions unchanged, in one script. `rag_pipeline` also returns what it retrieved, so the script can print the products found.
- `catch_up.py` is new.
- The notebook loads the course `.env` in a new first cell.
