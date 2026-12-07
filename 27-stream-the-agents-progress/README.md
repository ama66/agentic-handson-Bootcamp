# Chapter 27: Show the agent's progress step by step while it works (streaming)

**What it tests:** Streaming state: `graph.stream(..., stream_mode=["updates"] / ["debug", "values"])` yields an event as each node starts and ends; a small function turns them into progress messages like "Looking for items: tablet for kids."

## Inputs

- `OPENAI_API_KEY` in the course `.env`
- Qdrant running (chapter 00) with chapter 12's hybrid collection. Skipped chapter 12? `uv run python catch_up.py` (no OpenAI).
- The reviews collection `Amazon-reviews-collection-01` from chapter 24. Skipped it? `uv run python catch_up_reviews.py` (this one calls OpenAI: about 7 million tokens, roughly $0.15, 5-10 minutes).
- The conversation tables in Postgres from chapter 23. Skipped it? `uv run python catch_up_memory.py`.
- Chapter 00's Postgres running (localhost:5433, database `langgraph_db`): the conversations are saved there.

## Outputs

- The raw stream of updates, one per node
- The debug stream: tasks, results, checkpoints
- Human-readable progress: "Analysing the question...", "Planning...", "Looking for items: ...", "Fetching user reviews..."

## How to run

```
uv sync
uv run python catch_up.py            # only if you skipped chapter 12
uv run python catch_up_reviews.py    # only if you skipped chapter 24
uv run python catch_up_memory.py     # only if you skipped chapter 23
uv run python streaming_state.py
```

## Files

| File | What it does |
|---|---|
| `streaming_state.py` | The bootcamp notebook as a script: the two-tool agent, then three ways to stream it |
| `streaming_state.ipynb` | The bootcamp's notebook (Week 4, `05-Streaming-State`) |
| `catch_up_reviews.py` | Builds chapter 24's reviews collection |
| `catch_up_memory.py` | Creates the conversation tables |
| `catch_up.py`, `hybrid_search.py` | Build chapter 12's hybrid collection |

## Changes from the original

- `instructor` is pinned to 1.14.5, the bootcamp's version (newer versions reject `arguments: dict` in tool calls).
- The script loads the keys from the course `.env`.
