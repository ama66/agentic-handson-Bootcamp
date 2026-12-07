# Chapter 20: Let the model call tools itself (OpenAI and LangChain tool calling)

**What it tests:** Native tool calling: instead of asking for tool calls inside a structured answer, give the model the tools and let it return tool calls itself; first with the OpenAI API, then with LangChain's `bind_tools`, then inside the LangGraph agent.

## Inputs

- `OPENAI_API_KEY` in the course `.env`
- Qdrant running (chapter 00) with chapter 12's hybrid collection `Amazon-items-collection-01-hybrid-search`. Skipped chapter 12? `uv run python catch_up.py` (no OpenAI).

## Outputs

- OpenAI's reply with `tool_calls`, e.g. `get_formatted_item_context({"query": "tablet for kids", "top_k": 5})`, one per product
- LangChain's `AIMessage.tool_calls` for a dummy tool and for the search tool
- The agent's final answer, built from the tools it called

## How to run

```
uv sync
uv run python catch_up.py              # only if you skipped chapter 12
uv run python langgraph_langchain.py
```

Or open `langgraph_langchain.ipynb` (`uv run jupyter lab`) and run it cell by cell.

## Files

| File | What it does |
|---|---|
| `langgraph_langchain.py` | The bootcamp notebook as a script: the same cells in the same order, each section title printed as it runs |
| `langgraph_langchain.ipynb` | The bootcamp's notebook (Week 3, `05-LangGraph-LangChain`) |
| `utils/utils.py` | The bootcamp's helpers: `get_tool_descriptions` (reads a function's docstring into a tool description) and `format_ai_message` |
| `catch_up.py`, `hybrid_search.py` | Build chapter 12's hybrid collection from ready-made embeddings |

## Changes from the original

- `instructor` is pinned to 1.14.5, the bootcamp's version: newer versions reject the `arguments: dict` field of tool calls ("additionalProperties is required to be supplied and to be false").
- The script loads the keys from the course `.env`.
