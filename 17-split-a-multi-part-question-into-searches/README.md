# Chapter 17: Split a question that asks for several products into separate searches

**What it tests:** Query rewriting / expansion: a model turns "a tablet for my kid, a watch for me and a laptop for my wife" into separate search statements; LangGraph runs a search for each, first in sequence, then in parallel with `Send`, and an aggregator answers from all the results.

## Inputs

- `OPENAI_API_KEY` in the course `.env`
- Qdrant running (chapter 00) with chapter 12's hybrid collection `Amazon-items-collection-01-hybrid-search`. Skipped chapter 12? `uv run python catch_up.py` (no OpenAI).

## Outputs

- The search results for the whole question at once (mostly tablets)
- The expanded statements, e.g. `['Tablet for kids', 'Wristwatch for adults', 'Laptop for women']`
- An answer with a section per product, from the sequential graph and the parallel graph

## How to run

```
uv sync
uv run python catch_up.py              # only if you skipped chapter 12
uv run python query_rewriting.py
```

Or open `query_rewriting.ipynb` (`uv run jupyter lab`) and run it cell by cell.

## Files

| File | What it does |
|---|---|
| `query_rewriting.py` | The bootcamp notebook as a script: the same cells in the same order, each section title printed as it runs |
| `query_rewriting.ipynb` | The bootcamp's notebook (Week 3, `02-Query-Rewriting`) |
| `utils/utils.py` | The bootcamp's helpers: `get_tool_descriptions` (reads a function's docstring into a tool description) and `format_ai_message` |
| `catch_up.py`, `hybrid_search.py` | Build chapter 12's hybrid collection from ready-made embeddings |

## Changes from the original

- `instructor` is pinned to 1.14.5, the bootcamp's version: newer versions reject the `arguments: dict` field of tool calls ("additionalProperties is required to be supplied and to be false").
- The script loads the keys from the course `.env`.
