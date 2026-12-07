# Chapter 23: Keep each conversation in Postgres, so the agent remembers earlier turns

**What it tests:** Multi-turn memory with a LangGraph checkpointer: `PostgresSaver` saves the graph's state after every step under a `thread_id`; the next question with the same `thread_id` continues from it.

## Inputs

- `OPENAI_API_KEY` in the course `.env`
- Qdrant running (chapter 00) with chapter 12's hybrid collection. Skipped chapter 12? `uv run python catch_up.py` (no OpenAI).
- Chapter 00's Postgres running (localhost:5433, database `langgraph_db`): the conversations are saved there.

## Outputs

- The first question answered (tablet, watch, laptop, speaker)
- A follow-up on the same thread, "I like the second suggestion in your watches list...", answered about that exact watch
- In Postgres: the checkpoint tables (`checkpoints`, `checkpoint_writes`, ...) created by `checkpointer.setup()`

## How to run

```
uv sync
uv run python catch_up.py            # only if you skipped chapter 12
uv run python multi_turn_agent.py
```

## Files

| File | What it does |
|---|---|
| `multi_turn_agent.py` | The bootcamp notebook as a script: the agent, then the Postgres checkpointer and a two-turn conversation |
| `multi_turn_agent.ipynb` | The bootcamp's notebook (Week 4, `01-Multi-Turn-Agent`) |
| `utils/utils.py` | The bootcamp's helpers |
| `catch_up.py`, `hybrid_search.py` | Build chapter 12's hybrid collection |

## Changes from the original

- `instructor` is pinned to 1.14.5, the bootcamp's version (newer versions reject `arguments: dict` in tool calls).
- The script loads the keys from the course `.env`.
