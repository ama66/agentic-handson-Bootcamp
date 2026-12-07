# Chapter 22: Run the shopping agent behind the chat page

**What it tests:** Week 3 in the app. The API's endpoint is now `POST /agent`: a LangGraph graph with an intent router, an agent node (LangChain tool calling, `gpt-4.1-mini`) and a tool node that runs hybrid search. The chat page and the Suggestions sidebar work as in chapter 15.

## Inputs

- Docker Desktop, running; chapter 00's databases running (this chapter uses their Qdrant)
- Chapter 12's hybrid collection. Skipped it? `uv sync` then `uv run python catch_up.py` (no OpenAI)
- In the course `.env`: `OPENAI_API_KEY`, `LANGSMITH_API_KEY` (traces); the API also reads `GROQ_API_KEY`, `GOOGLE_API_KEY`
- Ports 8000 and 8501 free (stop chapter 15's services: `docker compose down` in its folder)

## Outputs

- `POST /agent` returning `answer` and `used_context` (image, price, description of each product used)
- The chat page at http://localhost:8501 answering multi-product questions, and turning away off-topic ones
- In LangSmith: each question's trace shows `route_intent`, then `agent_node` → tool calls → `agent_node` ...

## How to run (PowerShell)

```
uv sync
uv run python catch_up.py            # only if you skipped chapter 12
docker compose up --build -d
Invoke-RestMethod -Method Post -Uri http://localhost:8000/agent/ -ContentType 'application/json' -Body '{"query":"Can I get a tablet for my kid and a waterproof speaker?"}' | ConvertTo-Json -Depth 4
start http://localhost:8501
docker compose down                  # when you are done
```

## Files

| File | What it does |
|---|---|
| `apps/api/src/api/agents/graph.py` | The LangGraph graph, `run_agent`, and `agent_wrapper` (adds image and price) |
| `apps/api/src/api/agents/agents.py` | `agent_node` (LangChain tool calling) and `intent_router_node` (Instructor) |
| `apps/api/src/api/agents/tools.py` | The search tool `get_formatted_item_context` (hybrid search) |
| `apps/api/src/api/agents/prompts/*.yaml` | The agent's and the router's prompts |
| `apps/api/src/api/api/endpoints.py` | `POST /agent` |
| `apps/chatbot_ui/src/chatbot_ui/app.py` | The chat page, now posting to `/agent` |
| `docker-compose.yml` | Starts the API and the page on chapter 00's network |
| `catch_up.py`, `hybrid_search.py` | Build chapter 12's hybrid collection |

## Changes from the original (Week 3, `003. JAN 20 Sprint Review ...`)

- `docker-compose.yml` reads keys from the course `.env` and uses chapter 00's Qdrant; `QDRANT_URL` can override the address.
- `config.py` also reads `../.env`; `instructor` pinned to 1.14.5 (the bootcamp's version).
- `retrieval_generation.py` (the Week 2 RAG pipeline) is still in the API but `/agent` doesn't use it.
