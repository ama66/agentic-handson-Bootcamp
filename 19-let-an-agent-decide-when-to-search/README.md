# Chapter 19: Let an agent decide when to search the products, then answer with the products it used

**What it tests:** A single-turn ReAct agent: the agent node decides which searches to run (tool calls written into a structured answer), the tool node runs them, and the loop ends when the agent gives a final answer with references. The intent router from chapter 18 sits in front.

## Inputs

- `OPENAI_API_KEY` in the course `.env`
- Qdrant running (chapter 00) with chapter 12's hybrid collection `Amazon-items-collection-01-hybrid-search`. Skipped chapter 12? `uv run python catch_up.py` (no OpenAI).

## Outputs

- For the 4-product question: the agent's tool calls (one search per product), the tool results, and the final answer with references
- For the weather question: turned away by the router

## How to run

```
uv sync
uv run python catch_up.py              # only if you skipped chapter 12
uv run python agent_single_turn.py
```

Or open `agent_single_turn.ipynb` (`uv run jupyter lab`) and run it cell by cell.

## Files

| File | What it does |
|---|---|
| `agent_single_turn.py` | The bootcamp notebook as a script: the same cells in the same order, each section title printed as it runs |
| `agent_single_turn.ipynb` | The bootcamp's notebook (Week 3, `04-Agent-Single-Turn`) |
| `utils/utils.py` | The bootcamp's helpers: `get_tool_descriptions` (reads a function's docstring into a tool description) and `format_ai_message` |
| `catch_up.py`, `hybrid_search.py` | Build chapter 12's hybrid collection from ready-made embeddings |

## Changes from the original

- `instructor` is pinned to 1.14.5, the bootcamp's version: newer versions reject the `arguments: dict` field of tool calls ("additionalProperties is required to be supplied and to be false").
- The script loads the keys from the course `.env`.
