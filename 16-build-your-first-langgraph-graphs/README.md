# Chapter 16: Build LangGraph graphs, from one node to an agent that loops through a tool

**What it tests:** LangGraph basics: state, nodes, edges, conditional edges, a tool node, and a loop back from the tool to the agent (a ReAct agent).

## Inputs

- `OPENAI_API_KEY` in the course `.env` (the agent parts use `gpt-4.1-mini` through Instructor)
- Nothing else: no databases

## Outputs

Four graphs, each run and its final state printed:
1. One node: the state's `answer` is the message plus a vibe
2. A conditional edge: a router picks one of three vibe nodes at random
3. An agent node that writes a tool call (`append_vibes`), and a tool node that runs it
4. The same, with the tool looping back to the agent (ReAct), up to 3 rounds

## How to run

```
uv sync
uv run python langgraph_intro.py
```

Or open `langgraph_intro.ipynb` (`uv run jupyter lab`) and run it cell by cell.

## Files

| File | What it does |
|---|---|
| `langgraph_intro.py` | The bootcamp notebook as a script: the same cells in the same order, each section title printed as it runs |
| `langgraph_intro.ipynb` | The bootcamp's notebook (Week 3, `01-LangGraph-Intro`) |
| `utils/utils.py` | The bootcamp's helpers: `get_tool_descriptions` (reads a function's docstring into a tool description) and `format_ai_message` |

## Changes from the original

- `instructor` is pinned to 1.14.5, the bootcamp's version: newer versions reject the `arguments: dict` field of tool calls ("additionalProperties is required to be supplied and to be false").
- The script loads the keys from the course `.env`.
