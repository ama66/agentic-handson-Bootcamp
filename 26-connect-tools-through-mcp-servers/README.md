# Chapter 26: Serve the search tools from MCP servers, and let the agent use them

**What it tests:** MCP (Model Context Protocol): the items search and the reviews search run as two FastMCP servers; a client lists their tools, calls one directly, then LangChain's `MultiServerMCPClient` turns them into tools for the LangGraph agent.

## Inputs

- Docker Desktop; chapter 00's databases running (the servers use its Qdrant)
- Qdrant running (chapter 00) with chapter 12's hybrid collection. Skipped chapter 12? `uv run python catch_up.py` (no OpenAI).
- The reviews collection `Amazon-reviews-collection-01` from chapter 24. Skipped it? `uv run python catch_up_reviews.py` (this one calls OpenAI: about 7 million tokens, roughly $0.15, 5-10 minutes).
- Chapter 00's Postgres running (localhost:5433, database `langgraph_db`): the conversations are saved there.
- `OPENAI_API_KEY` in the course `.env`
- Ports 8001 and 8002 free

## Outputs

- Two MCP servers: reviews at http://localhost:8001/mcp, items at http://localhost:8002/mcp
- Each server's tool: name, description, input schema
- A direct tool call's result (earphones)
- The agent's answer, using the tools through MCP

## How to run

```
uv sync
uv run python catch_up.py            # only if you skipped chapter 12
uv run python catch_up_reviews.py    # only if you skipped chapter 24
docker compose up --build -d         # the two MCP servers
uv run python mcp_client.py
docker compose down
```

## Files

| File | What it does |
|---|---|
| `apps/items_mcp_server/src/items_mcp_server/main.py` | MCP server with `get_formatted_item_context` |
| `apps/reviews_mcp_server/src/reviews_mcp_server/main.py` | MCP server with `get_formatted_reviews_context` |
| `mcp_client.py` | The bootcamp notebook as a script: list tools, call one, then the agent over MCP |
| `mcp_client.ipynb` | The bootcamp's notebook (Week 4, `04-MCP`) |
| `docker-compose.yml` | Starts the two servers on chapter 00's network |

## Changes from the original

- Cells with `await` run through `asyncio.run` in the script (Jupyter allows `await` at the top level, Python scripts don't).
- A last line prints the agent's answer.
- `mcp` 1.27.0, `fastmcp` 3.2.3, `langchain-mcp-adapters` 0.2.2 pinned (the bootcamp's versions; newer `mcp` breaks the adapters).
- `QDRANT_URL` can override the servers' Qdrant address.
