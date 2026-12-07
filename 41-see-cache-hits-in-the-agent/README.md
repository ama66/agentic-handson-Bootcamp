# Chapter 41: Log how many prompt tokens were cached in every agent call

**What it tests:** Prompt caching in the multi-agent graph: each agent's LangSmith span gets `cached_tokens` in its usage metadata, so you can see which calls hit the cache.

## Inputs

- `OPENAI_API_KEY`, `LANGSMITH_API_KEY` in the course `.env`
- Chapter 00's Postgres running (localhost:5433) with the stock table.
- Qdrant running (chapter 00) with chapter 12's hybrid collection. Skipped chapter 12? `uv run python catch_up.py` (no OpenAI).
- Chapter 24's reviews collection. Skipped it? `uv run python catch_up_reviews.py` (calls OpenAI, about $0.15).
- The conversation tables. Skipped chapter 23? `uv run python catch_up_memory.py`.

## Outputs

- The three-agent answer (find, add to cart, reserve)
- In LangSmith: each `*_agent` span → Metadata → `usage_metadata.cached_tokens`

## How to run

```
uv sync
uv run python prompt_caching_agent.py
```

## Files

| File | What it does |
|---|---|
| `prompt_caching_agent.py` | The bootcamp notebook as a script |
| `prompt_caching_agent.ipynb` | The bootcamp's notebook (Week 6, `06-Prompt-Caching-Agent`) |
| `utils/` | The bootcamp's tools and helpers |

## Changes from the original

- Groq's `llama-3.3-70b-versatile` was shut down (Aug 2026): the code uses `groq/openai/gpt-oss-120b`, Groq's replacement.
- Product IDs changed to products in the course's 1,000-product sample.
- `google-adk` 1.25.1 and `a2a-sdk` 0.3 pinned (the bootcamp's versions); keys loaded from the course `.env`.
