# Chapter 36: Call several model providers through one interface, and fall back when one fails (LiteLLM)

**What it tests:** LiteLLM: one `completion()` call for OpenAI and Groq models; the coordinator tries a list of models in order and falls back to the next when one errors.

## Inputs

- `OPENAI_API_KEY` and `GROQ_API_KEY` in the course `.env`
- Chapter 00's Postgres running (localhost:5433) with the stock table.

## Outputs

- The same question answered by `gpt-4.1` and by `groq/openai/gpt-oss-120b`
- The coordinator with models `[gpt-4.1, groq]` and `[groq, gpt-4.1]`; if a model fails, `Error with model ...` and the next one answers

## How to run

```
uv sync
uv run python litellm_router.py
```

## Files

| File | What it does |
|---|---|
| `litellm_router.py` | The bootcamp notebook as a script |
| `litellm_router.ipynb` | The bootcamp's notebook (Week 6, `01-litellm-router`) |
| `utils/` | The bootcamp's tools and helpers |

## Changes from the original

- Groq's `llama-3.3-70b-versatile` was shut down (Aug 2026): the code uses `groq/openai/gpt-oss-120b`, Groq's replacement.
- Product IDs changed to products in the course's 1,000-product sample.
- `google-adk` 1.25.1 and `a2a-sdk` 0.3 pinned (the bootcamp's versions); keys loaded from the course `.env`.
