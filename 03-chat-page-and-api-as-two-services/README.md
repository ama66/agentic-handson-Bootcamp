# Chapter 03: Run the chat page and an API as two Docker services, and call the API yourself

**What it tests:** moving the model calls into a FastAPI back end, with the chat page as its client: two services in Docker Compose.

## Inputs (what you need before you run it)

- Docker Desktop, running
- All three keys in the course `.env` (one folder up): `OPENAI_API_KEY`, `GOOGLE_API_KEY`, `GROQ_API_KEY`
- Port 8501 free: if chapter 02's page is running, stop it (`docker compose down` in its folder)

## Outputs (what you get when you run it)

- Two services running in Docker:
  - the API at http://localhost:8000 with a `POST /chat` endpoint, and interactive docs at http://localhost:8000/docs
  - the chat page at http://localhost:8501, which now asks the API instead of the providers
- A reply when you call `/chat` yourself:

```
message
-------
Hello there, I'm glad you're here.
```

## How to run (PowerShell)

```
docker compose up --build -d
Invoke-RestMethod -Method Post -Uri http://localhost:8000/chat -ContentType 'application/json' -Body '{"provider":"OpenAI","models_name":"gpt-5-nano","messages":[{"role":"user","content":"Say hello in five words."}]}'
start http://localhost:8501
docker compose down      # when you are done
```

## Files

| File | What it does |
|---|---|
| `apps/api/src/api/app.py` | The API: `run_llm` and the `POST /chat` endpoint |
| `apps/api/src/api/core/config.py` | The API's three keys |
| `apps/api/Dockerfile` | How the API's image is built (port 8000) |
| `apps/chatbot_ui/src/chatbot_ui/app.py` | The chat page, which sends each question to the API |
| `apps/chatbot_ui/src/chatbot_ui/core/config.py` | Where the page finds the API (`http://api:8000`) |
| `docker-compose.yml` | Starts both services |
| `pyproject.toml`, `uv.lock` | The workspace that holds the two apps, and the exact package versions |

## Changes from the original (`Setting up your development environment/03-04-fastapi-streamlit-services`)

- `docker-compose.yml` reads the keys from the course `.env` (`../.env`).
- The root project is renamed for this chapter, so `uv.lock` was rebuilt to match.
- Google model: `gemini-2.5-flash` is no longer available to new Google accounts (Google returns 404), so the code uses `gemini-3.5-flash-lite`, the model Google recommends instead.
- Groq model: Groq shut down `llama-3.3-70b-versatile` on August 16, 2026, so the code uses `openai/gpt-oss-120b`, the replacement Groq recommends. It is a reasoning model, so the Groq call sets `reasoning_effort="low"` where an answer-length limit is used.
