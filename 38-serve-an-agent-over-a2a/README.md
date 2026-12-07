# Chapter 38: Run the warehouse agent as an A2A server, and talk to it from a client

**What it tests:** A2A (Agent2Agent): the ADK warehouse agent is served on port 10001 with an agent card at `/.well-known/agent.json`; a client reads the card and sends messages.

## Inputs

- `OPENAI_API_KEY` in the course `.env`
- Chapter 00's Postgres running (localhost:5433) with the stock table.
- Port 10001 free

## Outputs

- The A2A server running, its agent card served
- The client's messages and the agent's replies (availability of a product)

## How to run

```
uv sync
cd apps/a2a_warehouse_manager_agent/warehouse_manager_agent
uv run python app.py                  # leave it running (second terminal)
uv run python a2a_client.py           # from the chapter folder
```

## Files

| File | What it does |
|---|---|
| `apps/a2a_warehouse_manager_agent/warehouse_manager_agent/app.py` | The A2A server (agent card + request handler) |
| `.../agent.py`, `agent_executor.py`, `tools.py` | The ADK agent, its A2A executor, its tools |
| `a2a_client.py` | The bootcamp notebook as a script: the client |
| `a2a_client.ipynb` | The bootcamp's notebook (Week 6, `03-Warehouse-Agent-A2A`) |

## Changes from the original

- Groq's `llama-3.3-70b-versatile` was shut down (Aug 2026): the code uses `groq/openai/gpt-oss-120b`, Groq's replacement.
- Product IDs changed to products in the course's 1,000-product sample.
- `google-adk` 1.25.1 and `a2a-sdk` 0.3 pinned (the bootcamp's versions); keys loaded from the course `.env`.
