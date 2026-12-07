# Chapter 02: Chat with OpenAI, Google or Groq in a web page you run with Docker

**What it tests:** a Streamlit chat page that calls the AI providers, packaged and run with Docker.

## Inputs (what you need before you run it)

- Docker Desktop, running
- All three keys in the course `.env` (one folder up): `OPENAI_API_KEY`, `GOOGLE_API_KEY`, `GROQ_API_KEY`. The page won't start if one is missing.
- No databases and no earlier chapters needed

## Outputs (what you get when you run it)

- A chat web page at http://localhost:8501, running in Docker
  - sidebar: pick the provider (OpenAI, Groq, Google), then the model
  - type a question and get an answer; the chat keeps its history

## How to run

```
docker compose up --build -d      # the first build takes a few minutes
start http://localhost:8501       # opens the page (Windows)
docker compose down               # stop it when you are done
```

Without Docker: `uv sync`, then `uv run streamlit run src/app.py`.

## Files

| File | What it does |
|---|---|
| `src/app.py` | The chat page: the sidebar, the chat, and `run_llm` that calls the provider |
| `src/core/config.py` | Loads the three API keys |
| `Dockerfile` | How the page's Docker image is built |
| `docker-compose.yml` | Starts the page on port 8501 with your keys |
| `pyproject.toml`, `uv.lock` | This chapter's Python packages |

## Changes from the original (`Setting up your development environment/02-streamlit-chatbot`)

- `docker-compose.yml` reads the keys from the course `.env` (`../.env`).
- `src/core/config.py` also reads `../.env`, so the page runs with `uv run` too, and ignores the other keys in `.env`.
- The project is renamed for this chapter, so `uv.lock` was rebuilt to match.
- Google model: `gemini-2.5-flash` is no longer available to new Google accounts (Google returns 404), so the code uses `gemini-3.5-flash-lite`, the model Google recommends instead.
- Groq model: Groq shut down `llama-3.3-70b-versatile` on August 16, 2026, so the code uses `openai/gpt-oss-120b`, the replacement Groq recommends. It is a reasoning model, so the Groq call sets `reasoning_effort="low"` where an answer-length limit is used.
