"""Chapter 26: serve the two search tools from MCP servers, and let the agent use them through LangChain's MCP client.

The bootcamp notebook (mcp_client.ipynb) as a script: the same cells, in the same order.
Run:  uv run python mcp_client.py
"""
import asyncio
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent.parent / ".env")


# ======================================================================
# Import Dependencies
# ======================================================================
print("\n=== Import Dependencies ===")

from fastmcp import Client

from pydantic import BaseModel, Field

from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode

from langchain_core.messages import AIMessage, ToolMessage, SystemMessage
from langchain_core.messages import convert_to_openai_messages, convert_to_messages

from jinja2 import Template
from typing import Literal, Dict, Any, Annotated, List
from operator import add
from openai import OpenAI
import openai

import random
import ast
import inspect
import instructor
import json

from utils.utils import get_tool_descriptions, format_ai_message

from langsmith import traceable

from langchain_openai import ChatOpenAI
from langchain_core.tools import tool

from qdrant_client import QdrantClient
from qdrant_client import models
from qdrant_client.models import Filter, FieldCondition, MatchValue, VectorParams, Distance, SparseVectorParams, Modifier, PayloadSchemaType, PointStruct, Document, Prefetch, FusionQuery

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

# ======================================================================
# List available tools in MCP servers running on http://localhost:8001/mcp and http://localhost:8002/mcp
# ======================================================================
print("\n=== List available tools in MCP servers running on http://localhost:8001/mcp and http://localhost:8002/mcp ===")

async def _cell():
    client = Client("http://localhost:8001/mcp")

    async with client:

        tools = await client.list_tools()
    return locals()
globals().update(asyncio.run(_cell()))

print(tools)

print("======NAME=======")
print(tools[0].name)
print("======DESCRIPTION=======")
print(tools[0].description)
print("======INPUT SCHEMA=======")
print(tools[0].inputSchema)

async def _cell():
    client = Client("http://localhost:8002/mcp")

    async with client:

        tools = await client.list_tools()
    return locals()
globals().update(asyncio.run(_cell()))

print("======NAME=======")
print(tools[0].name)
print("======DESCRIPTION=======")
print(tools[0].description)
print("======INPUT SCHEMA=======")
print(tools[0].inputSchema)

# ======================================================================
# Execute a tool on one of the running MCP Servers
# ======================================================================
print("\n=== Execute a tool on one of the running MCP Servers ===")

async def _cell():
    client = Client("http://localhost:8002/mcp")

    async with client:

        result = await client.call_tool("get_formatted_item_context", {"query": "What kind of earphones can I get?", "top_k": 5})
    return locals()
globals().update(asyncio.run(_cell()))

print(result)

print(result.content[0].text)

# ======================================================================
# MCP Tool Calling via LangChain
# ======================================================================
print("\n=== MCP Tool Calling via LangChain ===")

from langchain_mcp_adapters.client import MultiServerMCPClient

client = MultiServerMCPClient({
    "items_mcp_server": {
        "url": "http://localhost:8002/mcp",
        "transport": "http"
    },
    "reviews_mcp_server": {
        "url": "http://localhost:8001/mcp",
        "transport": "http"
    }
})

async def _cell():
    mcp_tools = await client.get_tools()
    return locals()
globals().update(asyncio.run(_cell()))

print(mcp_tools)

async def _cell():
    result = await mcp_tools[0].ainvoke({"query": "What kind of earphones can I get?", "top_k": 5})
    return locals()
globals().update(asyncio.run(_cell()))

print(result)

print(result[0]["text"])

# ======================================================================
# State and Pydantic Models for Structured Outputs
# ======================================================================
print("\n=== State and Pydantic Models for Structured Outputs ===")

class RAGUsedContext(BaseModel):
    id: str = Field(description="ID of the item used to answer the question")
    description: str = Field(description="Short description of the item used to answer the question")

class FinalResponse(BaseModel):
    answer: str = Field(description="Answer to the question.")
    references: list[RAGUsedContext] = Field(description="List of items used to answer the question")

class State(BaseModel):
    messages: Annotated[List[Any], add] = []
    question_relevant: bool = False
    iteration: int = 0
    answer: str = ""
    final_answer: bool = False
    references: Annotated[List[RAGUsedContext], add] = []

@traceable(
    name="agent_node",
    run_type="llm",
    metadata={"ls_provider": "openai", "ls_model_name": "gpt-4.1-mini"}
)
def agent_node(state: State) -> dict:

    prompt_template = """You are a shopping assistant that answers customer questions about products currently in stock.

## Instructions

- Use the available tools to answer product questions. Do not fabricate product details.
- When a question involves multiple products or sub-questions, issue all tool calls at once. Never repeat a tool call you already made.
- When describing products, include detailed specifications in bullet points.
- If tools return no relevant results, tell the customer and ask them to refine their query.
- Only answer questions about products in stock. If a question is unrelated, ask the customer to clarify what product they're interested in.
- In references, include every chunk that contributed to your answer with the chunk id and product name.
- Refer to retrieved data as "available products", never as "context".
- Try answering queries that are not precise, if specific names or brands are missing apply broad searches.
"""

    template = Template(prompt_template)

    prompt = template.render()

    messages = state.messages

    llm = ChatOpenAI(model="gpt-4.1-mini")
    llm_with_tools = llm.bind_tools(
        [*mcp_tools, FinalResponse],
        tool_choice="auto"
    )

    response = llm_with_tools.invoke(
        [
            SystemMessage(content=prompt),
            *messages
        ]
    )

    final_answer = False
    answer = ""
    references = []

    def sanitise_response(response):

        for tool_call in response.tool_calls:
            if tool_call.get("name") == "FinalResponse":
                answer = tool_call.get("args").get("answer")

        return AIMessage(content=answer)

    if len(response.tool_calls) > 0:
        for tool_call in response.tool_calls:
            if tool_call.get("name") == "FinalResponse":
                final_answer = True
                answer = tool_call.get("args").get("answer")
                references.extend(tool_call.get("args").get("references"))

                response = sanitise_response(response)

    return {
        "messages": [response],
        "iteration": state.iteration + 1,
        "answer": answer,
        "final_answer": final_answer,
        "references": references
    }

def tool_router(state: State) -> dict:

    if state.final_answer:
        return "end"
    elif state.iteration > 2:
        return "end"
    elif len(state.messages[-1].tool_calls) > 0:
        return "tools"
    else:
        return "end"

# ======================================================================
# User Intent Router Node
# ======================================================================
print("\n=== User Intent Router Node ===")

class IntentRouterResponse(BaseModel):
    question_relevant: bool
    answer: str

@traceable(
    name="route_intent",
    run_type="llm",
    metadata={"ls_provider": "openai", "ls_model_name": "gpt-4.1-mini"}
)
def intent_router_node(state: State) -> dict:

    prompt_template = """You are a relevance router for a shopping assistant that answers questions about products in stock.

## Instructions

- Determine whether the question is about products, inventory, or purchasing.
- Questions about product features, availability, pricing, comparisons, and recommendations are relevant.
- Questions about store policies, personal advice, or unrelated topics are not relevant.

## Examples

Question: "Do you have running shoes under $100?"
Relevant: yes

Question: "What's the weather like today?"
Relevant: no - not related to products

Question: "Can you help me write an essay?"
Relevant: no - not related to products

Question: "Which laptop has the best battery life?"
Relevant: yes

Question: "What's your return policy?"
Relevant: no - about store policy, not product information
"""

    template = Template(prompt_template)

    prompt = template.render()
    messages = state.messages

    conversation = []

    for message in messages:
        conversation.append(convert_to_openai_messages(message))

    client = instructor.from_provider(
        "openai/gpt-4.1-mini"
    )

    response, raw_response = client.create_with_completion(
        messages=[
            {"role": "system", "content": prompt},
            *conversation
        ],
        response_model=IntentRouterResponse
    )
 
    return {
        "question_relevant": response.question_relevant,
        "answer": response.answer
    }

def intent_router_conditional_edges(state: State) -> str:

    if state.question_relevant:
        return "agent_node"
    else:
        return "end"

workflow = StateGraph(State)

tools = mcp_tools
tool_node = ToolNode(tools)

workflow.add_node("tool_node", tool_node)
workflow.add_node("agent_node", agent_node)
workflow.add_node("intent_router_node", intent_router_node)

workflow.add_edge(START, "intent_router_node")

workflow.add_conditional_edges(
    "intent_router_node",
    intent_router_conditional_edges,
    {
        "agent_node": "agent_node",
        "end": END
    }
)

workflow.add_conditional_edges(
    "agent_node",
    tool_router,
    {
        "tools": "tool_node",
        "end": END
    }
)

workflow.add_edge("tool_node", "agent_node")

graph = workflow.compile()

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

async def _cell():
    initial_state = {
        "messages": [{"role": "user", "content": "Can I get a tablet for my kid, a watch for me a laptop for my wife and a waterproof speaker for our party next week?"}]
    }
    config = {
        "configurable": {
            "thread_id": "test0000000000000020"
        }
    }

    async with AsyncPostgresSaver.from_conn_string(
        "postgresql://langgraph_user:langgraph_password@localhost:5433/langgraph_db"
    ) as checkpointer:

        graph = workflow.compile(checkpointer=checkpointer)

        answer_1 = await graph.ainvoke(initial_state, config=config)
    return locals()
globals().update(asyncio.run(_cell()))

# Added for the course: show what the agent answered (the notebook leaves answer_1 to inspect)
print("\n=== The agent's answer, using the MCP tools ===")
print(answer_1["answer"])
