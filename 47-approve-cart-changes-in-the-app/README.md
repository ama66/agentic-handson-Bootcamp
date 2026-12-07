# Chapter 47: Approve or reject the agent's cart changes in the app, and gate merges on evals

**What it tests:** Week 7 in the app: when the agent wants to add to the cart, the stream sends a `hitl_interrupt` event; the chat page shows a "Human Review Required" dialog, and `POST /hitl` resumes the graph with your decision. The app also carries the CI eval (`apps/api/evals/eval_coordinator_agent.py`, `Makefile`, `.github/workflows/ci.yaml`).

## Inputs

- Docker; chapter 00's databases running
- Qdrant running (chapter 00) with chapter 12's hybrid collection. Skipped chapter 12? `uv run python catch_up.py` (no OpenAI).
- Chapter 24's reviews collection. Skipped it? `uv run python catch_up_reviews.py` (calls OpenAI, about $0.15).
- The conversation tables. Skipped chapter 23? `uv run python catch_up_memory.py`.
- In the course `.env`: `OPENAI_API_KEY`, `GROQ_API_KEY`, `LANGSMITH_API_KEY`
- Ports 8000 and 8501 free (stop chapter 42 first)

## Outputs

- The chat page at http://localhost:8501: "Add ... to my cart" opens an approve / reject dialog; approving adds the item
- `make run-evals-coordinator-agent`: `✅ Success: <score>` or a failure

## How to run

```
uv sync
docker compose up --build -d
start http://localhost:8501
make run-evals-coordinator-agent      # optional: the CI gate, locally (needs the chapter 44 dataset)
docker compose down
```

## Files

| File | What it does |
|---|---|
| `apps/api/src/api/agents/graph.py` | The graph with the `hitl_add_to_cart` node and the `hitl_interrupt` event |
| `apps/api/src/api/api/endpoints.py` | `POST /agent`, `POST /hitl`, `POST /submit_feedback` |
| `apps/chatbot_ui/src/chatbot_ui/app.py` | The chat page with the review dialog |
| `apps/api/evals/eval_coordinator_agent.py` | The CI eval script |
| `.github/workflows/ci.yaml` | Runs it on pull requests |
| `Makefile` | `make run-evals-coordinator-agent` |
| `docker-compose.yml` | Starts the API and the page on chapter 00's network |

## Changes from the original

- Groq's `llama-3.3-70b-versatile` was shut down (Aug 2026): the code uses `groq/openai/gpt-oss-120b`.
- Product IDs changed to products in the course's 1,000-product sample.
- Keys loaded from the course `.env`.
- `trace_id` is set to "" first (it crashed without LangSmith tracing).
- `QDRANT_URL`, `POSTGRES_URL`, `POSTGRES_HOST`, `POSTGRES_PORT` can override the addresses.
