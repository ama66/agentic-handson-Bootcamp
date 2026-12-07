# Chapter 37: Rebuild the warehouse agent with Google's Agent Development Kit (ADK)

**What it tests:** Google ADK: an `Agent` with the two warehouse tools, a model through LiteLLM (`openai/gpt-4.1-mini`), a `Runner` and an `InMemorySessionService` that remembers the conversation; plus ADK's dev web UI.

## Inputs

- `OPENAI_API_KEY` in the course `.env`
- Chapter 00's Postgres running (localhost:5433) with the stock table.

## Outputs

- "What is the availability of B0C4NJPN4Q in all of the warehouses?" answered from Postgres
- A follow-up in the same session, "Can you reserve 6 in Lyon", answered knowing which product
- Optional: the ADK dev UI at http://localhost:8010

## How to run

```
uv sync
uv run python warehouse_agent_adk.py
cd apps/adk_warehouse_manager_agent
uv run adk web --port 8010            # optional: chat with the agent in ADK's dev UI
```

## Files

| File | What it does |
|---|---|
| `warehouse_agent_adk.py` | The bootcamp notebook as a script |
| `warehouse_agent_adk.ipynb` | The bootcamp's notebook (Week 6, `02-Warehouse-Agent-ADK`) |
| `apps/adk_warehouse_manager_agent/` | The same agent laid out for `adk web` |
| `utils/tools.py` | The warehouse tools |

## Changes from the original

- Groq's `llama-3.3-70b-versatile` was shut down (Aug 2026): the code uses `groq/openai/gpt-oss-120b`, Groq's replacement.
- Product IDs changed to products in the course's 1,000-product sample.
- `google-adk` 1.25.1 and `a2a-sdk` 0.3 pinned (the bootcamp's versions); keys loaded from the course `.env`.
