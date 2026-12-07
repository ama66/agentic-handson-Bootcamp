# Chapter 21: Call the same search tool three ways, and compare

**What it tests:** Tool calling side by side: structured outputs (the tool call is a field in the answer), OpenAI native tool calling, and LangChain `bind_tools`, all with the same retrieval tool and prompt.

## Inputs

- `OPENAI_API_KEY` in the course `.env`
- Qdrant running (chapter 00) with chapter 12's hybrid collection `Amazon-items-collection-01-hybrid-search`. Skipped chapter 12? `uv run python catch_up.py` (no OpenAI).

## Outputs

- The full agent prompt with the tool description filled in
- The tool calls each way, e.g. `{"query": "tablet for kids", "top_k": 3}`, `{"query": "smartwatch", "top_k": 3}`

## How to run

```
uv sync
uv run python catch_up.py              # only if you skipped chapter 12
uv run python tool_calling.py
```

Or open `tool_calling.ipynb` (`uv run jupyter lab`) and run it cell by cell.

## Files

| File | What it does |
|---|---|
| `tool_calling.py` | The bootcamp notebook as a script: the same cells in the same order, each section title printed as it runs |
| `tool_calling.ipynb` | The bootcamp's notebook (Week 3, `06-Tool-Calling`) |
| `utils/utils.py` | The bootcamp's helpers: `get_tool_descriptions` (reads a function's docstring into a tool description) and `format_ai_message` |
| `catch_up.py`, `hybrid_search.py` | Build chapter 12's hybrid collection from ready-made embeddings |

## Changes from the original

- `instructor` is pinned to 1.14.5, the bootcamp's version: newer versions reject the `arguments: dict` field of tool calls ("additionalProperties is required to be supplied and to be false").
- The script loads the keys from the course `.env`.
