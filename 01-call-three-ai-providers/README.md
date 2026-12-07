# Chapter 01: Get an answer from three AI providers (OpenAI, Google, Groq) with one script

**What it tests:** calling AI models through their APIs: OpenAI, Google Gemini and Groq.

## Inputs (what you need before you run it)

- An API key for each provider in the course `.env` file (one folder up): `OPENAI_API_KEY`, `GOOGLE_API_KEY`, `GROQ_API_KEY`
- `uv` installed
- No databases and no earlier chapters needed

## Outputs (what you get when you run it)

- Three answers printed in the terminal, one per provider:
  - OpenAI `gpt-5-nano`: 10 random words, plus the tokens it used
  - Google `gemini-3.5-flash-lite`: 15 random words
  - Groq `openai/gpt-oss-120b`: 20 random words
- If a key is missing, that provider prints `skipped: ... is empty in the course .env file` instead.
- The notebook `llm_apis.ipynb` shows the same calls cell by cell, and compares OpenAI's token use at 3 reasoning levels.

## How to run

```
uv sync
uv run python call_llms.py
uv run jupyter lab llm_apis.ipynb     # optional: the notebook, then Run All
```

## Files

| File | What it does |
|---|---|
| `call_llms.py` | Asks the three providers and prints their answers |
| `llm_apis.ipynb` | The bootcamp's notebook: the same calls, cell by cell |
| `pyproject.toml`, `uv.lock` | This chapter's Python packages |

## Changes from the original (`Setting up your development environment/02-streamlit-chatbot/notebooks/prerequisites/01-llm-apis.ipynb`)

- The notebook loads the course `.env` (`../.env`) instead of `../../.env`. Its outputs were cleared.
- `call_llms.py` is new: the same calls in one script, so you can see all three answers in the terminal. It skips a provider whose key is missing.
- Google model: `gemini-2.5-flash` is no longer available to new Google accounts (Google returns 404), so the code uses `gemini-3.5-flash-lite`, the model Google recommends instead.
- Groq model: Groq shut down `llama-3.3-70b-versatile` on August 16, 2026, so the code uses `openai/gpt-oss-120b`, the replacement Groq recommends. It is a reasoning model, so the Groq call sets `reasoning_effort="low"` where an answer-length limit is used.
