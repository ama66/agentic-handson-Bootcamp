# Chapter 18: Check whether a question is about our products, and turn away the rest

**What it tests:** An intent router: the first node decides if the question is relevant; relevant ones go to query expansion and search, the rest get a polite answer and the graph ends.

## Inputs

- `OPENAI_API_KEY` in the course `.env`
- Qdrant running (chapter 00) with chapter 12's hybrid collection `Amazon-items-collection-01-hybrid-search`. Skipped chapter 12? `uv run python catch_up.py` (no OpenAI).

## Outputs

- A 4-product question answered (tablet, watch, laptop, waterproof speaker)
- "What is the weather today?" answered with `question_relevant: False` and no search

## How to run

```
uv sync
uv run python catch_up.py              # only if you skipped chapter 12
uv run python router.py
```

Or open `router.ipynb` (`uv run jupyter lab`) and run it cell by cell.

## Files

| File | What it does |
|---|---|
| `router.py` | The bootcamp notebook as a script: the same cells in the same order, each section title printed as it runs |
| `router.ipynb` | The bootcamp's notebook (Week 3, `03-Router`) |
| `utils/utils.py` | The bootcamp's helpers: `get_tool_descriptions` (reads a function's docstring into a tool description) and `format_ai_message` |
| `catch_up.py`, `hybrid_search.py` | Build chapter 12's hybrid collection from ready-made embeddings |

## Changes from the original

- `instructor` is pinned to 1.14.5, the bootcamp's version: newer versions reject the `arguments: dict` field of tool calls ("additionalProperties is required to be supplied and to be false").
- The script loads the keys from the course `.env`.
