# Agentic Bootcamp Coding Gym

Hands-on practice for the End-to-End AI Engineering Bootcamp. One goal per chapter.

Each chapter folder has:

- **The goal** (the chapter title): what you will have when the code finishes
- **Inputs**: what you need before you run it
- **Outputs**: what you get after you run it
- **The code**, and its own Python environment (`uv sync` in the folder)
- **A short video**, plus the slides (`slides.pdf`) and the narration as text (`transcript.txt`)
- **A catch-up step**: if you skipped earlier chapters, one command loads everything they would have produced. You don't have to run the earlier code.

No theory. You run the code and see the result.

## Chapters

| # | Goal |
|---|---|
| 00 | [Start the two databases: Postgres with fake warehouse stock, and an empty Qdrant](00-start-the-databases/) |
| 01 | [Get an answer from three AI providers (OpenAI, Google, Groq) with one script](01-call-three-ai-providers/) |
| 02 | [Chat with OpenAI, Google or Groq in a web page you run with Docker](02-chat-page-with-model-picker/) |
| 03 | [Run the chat page and an API as two Docker services, and call the API yourself](03-chat-page-and-api-as-two-services/) |
| 04 | [Cut the Amazon Electronics data down to the bootcamp's 1,000 products and their reviews](04-cut-the-amazon-data/) |
| 05 | [Load 50 Amazon products into Qdrant and find them by meaning](05-load-products-into-qdrant/) |
| 06 | [Answer a shopping question using only the products in Qdrant (a basic RAG pipeline)](06-answer-with-basic-rag/) |
| 07 | [Serve the RAG pipeline from an API, and watch every step in LangSmith](07-serve-rag-from-the-api-with-traces/) |
| 08 | [Turn the products into a set of test questions, and save it in LangSmith](08-build-an-eval-question-set-in-langsmith/) |
| 09 | [Score the RAG pipeline on the test questions with RAGAS](09-score-rag-with-ragas/) |
| 10 | [Get answers back as Python objects with the fields you choose (Instructor)](10-get-structured-answers-with-instructor/) |
| 11 | [Answer a question and list the products the answer used](11-answer-with-the-products-it-used/) |
| 12 | [Search the products by meaning and by keywords at once (hybrid search)](12-search-by-meaning-and-keywords-hybrid/) |
| 13 | [Put the search results in a better order with a reranker](13-reorder-results-with-a-reranker/) |
| 14 | [Move the RAG prompt out of the code, into a file and into LangSmith](14-keep-prompts-in-files-and-langsmith/) |
| 15 | [Show the products the answer used, with pictures and prices, next to the chat](15-show-the-products-next-to-the-answer/) |
| 16 | [Build LangGraph graphs, from one node to an agent that loops through a tool](16-build-your-first-langgraph-graphs/) |
| 17 | [Split a question that asks for several products into separate searches](17-split-a-multi-part-question-into-searches/) |
| 18 | [Check whether a question is about our products, and turn away the rest](18-turn-away-off-topic-questions/) |
| 19 | [Let an agent decide when to search the products, then answer with the products it used](19-let-an-agent-decide-when-to-search/) |
| 20 | [Let the model call tools itself (OpenAI and LangChain tool calling)](20-use-the-models-own-tool-calling/) |
| 21 | [Call the same search tool three ways, and compare](21-compare-three-ways-to-call-tools/) |
| 22 | [Run the shopping agent behind the chat page](22-run-the-agent-behind-the-chat-page/) |
| 23 | [Keep each conversation in Postgres, so the agent remembers earlier turns](23-remember-the-conversation/) |
| 24 | [Put the product reviews in Qdrant, and give the agent a tool that searches them](24-search-the-reviews-too/) |
| 25 | [Attach a thumbs up or down, and a comment, to a trace in LangSmith](25-send-feedback-to-langsmith/) |
| 26 | [Serve the search tools from MCP servers, and let the agent use them](26-connect-tools-through-mcp-servers/) |
| 27 | [Show the agent's progress step by step while it works (streaming)](27-stream-the-agents-progress/) |
| 28 | [Stream answers, remember each chat, and take thumbs up/down in the app](28-stream-answers-remember-chats-take-feedback/) |
| 29 | [Build three shopping-cart tools on Postgres: add, list, remove](29-give-the-agent-a-shopping-cart/) |
| 30 | [Send each question to the right agent: product questions or the shopping cart](30-route-questions-to-two-agents/) |
| 31 | [Let a coordinator agent plan the work and hand tasks to the worker agents](31-let-a-coordinator-plan-the-work/) |
| 32 | [Make stock for every product in six warehouses, and write it to Postgres](32-fill-the-warehouse-stock-table/) |
| 33 | [Check stock across warehouses, and reserve items in one transaction](33-check-and-reserve-warehouse-stock/) |
| 34 | [Add a warehouse manager agent that the coordinator plans with](34-add-a-warehouse-manager-agent/) |
| 35 | [Run the multi-agent shop in the app: answers, cart and stock](35-run-the-multi-agent-shop-in-the-app/) |
| 36 | [Call several model providers through one interface, and fall back when one fails (LiteLLM)](36-fall-back-between-models-with-litellm/) |
| 37 | [Rebuild the warehouse agent with Google's Agent Development Kit (ADK)](37-build-the-warehouse-agent-with-google-adk/) |
| 38 | [Run the warehouse agent as an A2A server, and talk to it from a client](38-serve-an-agent-over-a2a/) |
| 39 | [Call the warehouse agent over A2A from the multi-agent LangGraph app](39-call-a-remote-agent-from-langgraph/) |
| 40 | [Order prompts so OpenAI caches their shared start, and see the savings](40-cut-cost-with-prompt-caching/) |
| 41 | [Log how many prompt tokens were cached in every agent call](41-see-cache-hits-in-the-agent/) |
| 42 | [Route between models and track cache hits in the app](42-route-models-and-cache-prompts-in-the-app/) |
| 43 | [Pause the agent before it changes the cart, and wait for a person's OK](43-ask-a-human-before-changing-the-cart/) |
| 44 | [Score the coordinator's routing decisions on a test set in LangSmith](44-score-the-coordinators-routing/) |
| 45 | [Fail a check when the agent's eval score drops below a threshold (CI quality gate)](45-block-a-merge-when-scores-drop/) |
| 46 | [Load the items and reviews collections into a Qdrant Cloud cluster](46-move-the-collections-to-qdrant-cloud/) |
| 47 | [Approve or reject the agent's cart changes in the app, and gate merges on evals](47-approve-cart-changes-in-the-app/) |

## Coverage: every part of the bootcamp code

| Bootcamp week | Notebooks and app | Chapters |
|---|---|---|
| Week 1 | infra (Docker, Postgres, Qdrant), LLM API calls, Streamlit chat + FastAPI, data prep, embeddings/Qdrant, RAG pipeline, LangSmith tracing, eval dataset, RAGAS | 00-09 |
| Week 2 | structured outputs (instructor), references, hybrid search, reranking, prompt management, app update | 10-15 |
| Week 3 | LangGraph intro, query rewriting, router, single-turn agent, LangGraph + LangChain, tool calling, app update | 16-22 |
| Week 4 | multi-turn agent (Postgres memory), multiple tools (reviews), human feedback, MCP servers, streaming state, app update | 23-28 |
| Week 5 | shopping cart tools and agent, coordinator agent, warehouse database, tools and agent, app update | 29-35 |
| Week 6 | LiteLLM router, Google ADK agent, A2A server and client, A2A from LangGraph, prompt caching, app update | 36-42 |
| Week 7 | human in the loop, coordinator evaluation, CI quality gate, Qdrant Cloud, app update | 43-47 |

## Set up once

1. Docker Desktop, running.
2. uv: https://docs.astral.sh/uv/ (it installs Python 3.12 for you if needed).
3. A `.env` file in this folder. Copy `.env.example` to `.env` and fill in your keys. `.gitignore` keeps `.env` out of git.

## Terminal on the course page

Double-click **`Start Terminal.bat`** in this folder. It opens the course in your browser at http://127.0.0.1:8765, and every chapter page gets a live terminal on the right, already open in that chapter's folder. Each command on the page has a **▶ Run** button that types it into the terminal for you. Keep the black helper window open while you work; close it to stop.

Prefer your own terminal? `cd` into the chapter folder, run `uv sync` once, then follow the chapter's "Run it" steps.
