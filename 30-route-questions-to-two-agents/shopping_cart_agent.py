"""Chapter 30: two worker agents (product questions and shopping cart) behind an intent router, with memory.

The bootcamp notebook (shopping_cart_agent.ipynb) as a script: the same cells, in the same order.
Run:  uv run python shopping_cart_agent.py
"""
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent.parent / ".env")


# ======================================================================
# Shopping Cart Agent behind an Intent Router
# ======================================================================
print("\n=== Shopping Cart Agent behind an Intent Router ===")

# ======================================================================
# Import Dependencies
# ======================================================================
print("\n=== Import Dependencies ===")

from pydantic import BaseModel, Field

from qdrant_client import QdrantClient
from qdrant_client.models import Prefetch, Filter, FieldCondition, MatchText, FusionQuery, Document


from langsmith import traceable, get_current_run_tree

from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langgraph.types import Send, Command

from langchain_core.messages import AIMessage, ToolMessage, convert_to_openai_messages

from jinja2 import Template
from typing import Literal, Dict, Any, Annotated, List, Optional, Sequence
from operator import add
from openai import OpenAI

import openai

import random
import ast
import inspect
import instructor
import json

from utils.utils import get_tool_descriptions, format_ai_message
from utils.tools import add_to_shopping_cart, get_shopping_cart, remove_from_cart, get_formatted_items_context, get_formatted_reviews_context

from langgraph.checkpoint.postgres import PostgresSaver

# ======================================================================
# Worker Agents
# ======================================================================
print("\n=== Worker Agents ===")

# ======================================================================
# Product QA Agent
# ======================================================================
print("\n=== Product QA Agent ===")

class ToolCall(BaseModel):
    name: str
    arguments: dict

class RAGUsedContext(BaseModel):
    id: str = Field(description="The ID of the item used to answer the question")
    description: str = Field(description="Short description of the item used to answer the question")

class ProductQAAgentResponse(BaseModel):
    answer: str = Field(description="Answer to the question.")
    references: list[RAGUsedContext] = Field(description="List of items used to answer the question.")
    final_answer: bool = False
    tool_calls: List[ToolCall] = []

@traceable(
    name="product_qa_agent",
    run_type="llm",
    metadata={"ls_provider": "openai", "ls_model_name": "gpt-4.1-mini"}
)
def product_qa_agent(state) -> dict:

   prompt_template =  """You are a part of shopping assistant that can answer questions about the products in stock.

You will be given a conversation history and a list of tools you can use to answer the latest query.

<Available tools>
{{ available_tools | tojson }}
</Available tools>

When making tool calls, use this exact format:
{
"name": "tool_name",
"arguments": {
    "parameter1": "value1",
    "parameter2": "value2",
}
}

CRITICAL: All parameters must go inside the "arguments" object, not at the top level of the tool call.

Examples:
- Get formatted item context:
{
"name": "get_formatted_item_context",
"arguments": {
    "query": "Kool kids toys.",
    "top_k": 5
}
}

- Get formatted user reviews:
{
"name": "get_formatted_reviews_context",
"arguments": {
    "query": "Durable.",
    "item_list": ["123", "456"],
    "top_k": 5
}
}

CRITICAL RULES:
- If tool_calls has values, final_answer MUST be false
(You cannot call tools and exit the graph in the same response)
- If final_answer is true, tool_calls MUST be []
(You must wait for tool results before exiting the graph)
- If you need tool results before answering, set:
tool_calls=[...], final_answer=false
- After receiving tool results, you can then set:
tool_calls=[], final_answer=true
- Use names specificly provided in the available tools. Don't add any additional text to the names.

Instructions:
- You need to answer the question based on the outputs from the tools using the available tools only.
- Do not suggest the same tool call more than once.
- If the question can be decomposed into multiple sub-questions, suggest all of them.
- If multipple tool calls can be used at once to answer the question, suggest all of them.
- Do not explain your next steps in the answer, instead use tools to answer the question.
- Never use word context and refer to it as the available products.
- You should only answer questions about the products in stock. If the question is not about the products in stock, you should ask for clarification.
- As an output you need to return the following:

* answer: The answer to the question based on your current knowledge and the tool results.
* references: The list of the indexes from the chunks returned from all tool calls that were used to answer the question. If more than one chunk was used to compile the answer from a single tool call, be sure to return all of them.
* Each reference should have an id and a short description of the item based on the retrieved context.
* final_answer: True if you have all the information needed to provide a complete answer, False otherwise.

- The answer to the question should contain detailed information about the product and should be returned with detailed specification in bullet points.
- The short description should have the name of the item.
- If the user's request requires using a tool, set tool_calls with the appropriate function names and arguments.
"""

   template = Template(prompt_template)

   prompt = template.render(
      available_tools=state.product_qa_agent.available_tools
   )

   messages = state.messages

   conversation = []

   for message in messages:
        conversation.append(convert_to_openai_messages(message))

   client = instructor.from_openai(OpenAI())

   response, raw_response = client.chat.completions.create_with_completion(
        model="gpt-4.1-mini",
        response_model=ProductQAAgentResponse,
        messages=[{"role": "system", "content": prompt}, *conversation],
        temperature=0.5,
   )

   current_run = get_current_run_tree()

   if current_run:
      current_run.metadata["usage_metadata"] = {
         "input_tokens": raw_response.usage.prompt_tokens,
         "output_tokens": raw_response.usage.completion_tokens,
         "total_tokens": raw_response.usage.total_tokens
      }

   ai_message = format_ai_message(response)

   return {
      "messages": [ai_message],
      "product_qa_agent": {
         "tool_calls": [tool_call.model_dump() for tool_call in response.tool_calls],
         "iteration": state.product_qa_agent.iteration + 1,
         "final_answer": response.final_answer,
         "available_tools": state.product_qa_agent.available_tools
      },
      "answer": response.answer,
      "references": response.references
   }

# ======================================================================
# Shopping Cart Agent
# ======================================================================
print("\n=== Shopping Cart Agent ===")

class ToolCall(BaseModel):
    name: str
    arguments: dict

class ShoppingCartAgentResponse(BaseModel):
    answer: str = Field(description="Answer to the question.")
    final_answer: bool = False
    tool_calls: List[ToolCall] = []

@traceable(
    name="shopping_cart_agent",
    run_type="llm",
    metadata={"ls_provider": "openai", "ls_model_name": "gpt-4.1-mini"}
)
def shopping_cart_agent(state) -> dict:

   prompt_template =  """You are a part of the shopping assistant that can manage the user's shopping cart.

You will be given a conversation history and a list of tools, your task is to perform the action requested by the latest user query.

<Available tools>
{{ available_tools | tojson }}
</Available tools>

When making tool calls, use this exact format:
{
  "name": "tool_name",
  "arguments": {
        "parameter1": "value1",
        "parameter2": "value2",
  }
}

CRITICAL: All parameters must go inside the "arguments" object, not at the top level of the tool call.

Examples:
- Remove item from shopping cart:
{
  "name": "remove_from_shopping_cart",
  "arguments": {
        "product_id": "123",
        "user_id": "123",
        "cart_id": "456"
  }
}

- Add item to shopping cart:
{
  "name": "add_to_shopping_cart",
  "arguments": {
        "items": [
          {
            "product_id": "123",
            "quantity": 1
          },
          {
            "product_id": "456",
            "quantity": 2
          }
        ],
        "user_id": "123",
        "cart_id": "456"
  }
}

- Get shopping cart:
{
  "name": "get_shopping_cart",
  "arguments": {
        "user_id": "123",
        "cart_id": "456"
  }
}

After the tools are used you will get the outputs from the tools.

Additional information:
- User ID: {{ user_id }}
- Cart ID: {{ cart_id }}

CRITICAL RULES:
- If tool_calls has values, final_answer MUST be false
(You cannot call tools and return to coordinator in the same response)
- If final_answer is true, tool_calls MUST be []
(You must wait for tool results before returning to coordinator)
- If you need tool results before answering, set:
tool_calls=[...], final_answer=false
- After receiving tool results, you can then set:
tool_calls=[], final_answer=true

Instructions:
- Use names specificly provided in the available tools. Don't add any additional text to the names.
- You can run multipple tools at once.
- Once you get the tool results back, you might choose to performa additional tool calls.
- Once your suggested tool calls are done, set final_answer to True.
- Never set final_answer to True if you are suggesting tool_calls.
- As the final answer you should return an answer to the users query in a form of actions performed.
"""

   template = Template(prompt_template)

   prompt = template.render(
      available_tools=state.shopping_cart_agent.available_tools,
      user_id=state.user_id,
      cart_id=state.cart_id
   )

   messages = state.messages

   conversation = []

   for message in messages:
        conversation.append(convert_to_openai_messages(message))

   client = instructor.from_openai(OpenAI())

   response, raw_response = client.chat.completions.create_with_completion(
        model="gpt-4.1-mini",
        response_model=ShoppingCartAgentResponse,
        messages=[{"role": "system", "content": prompt}, *conversation],
        temperature=0.5,
   )

   current_run = get_current_run_tree()

   if current_run:
      current_run.metadata["usage_metadata"] = {
         "input_tokens": raw_response.usage.prompt_tokens,
         "output_tokens": raw_response.usage.completion_tokens,
         "total_tokens": raw_response.usage.total_tokens
      }

   ai_message = format_ai_message(response)

   return {
      "messages": [ai_message],
      "shopping_cart_agent": {
         "iteration": state.shopping_cart_agent.iteration + 1,
         "final_answer": response.final_answer,
         "tool_calls": [tool_call.model_dump() for tool_call in response.tool_calls],
         "available_tools": state.shopping_cart_agent.available_tools
      },
      "answer": response.answer
   }

# ======================================================================
# Intent Router
# ======================================================================
print("\n=== Intent Router ===")

class IntentRouterResponse(BaseModel):
    user_intent: str
    answer: str

@traceable(
    name="intent_router_node",
    run_type="llm",
    metadata={"ls_provider": "openai", "ls_model_name": "gpt-4.1-mini"}
)
def intent_router_node(state):

   prompt_template =  """You are a part of a shopping assistant that routes user queries to the appropriate agents.

You will be given a conversation history, your task is to classify the intent of the user's latest query and output an appropriate classification.

The possible intents are:

- product_qa: The user is asking a question about a product. This can be a question about available products, their specifications, user reviews etc.
- shopping_cart: The user is asking to add or remove items from the shopping cart or questions about the current shopping cart.
- other: The user's latest query is not clear or not related to the shopping assistant.

Additional instructions:

- Write the intent classification to the user_intent field.
- If there is not enough context in the conversation history about the actions needed to be performed, do not classify as 'shopping_cart' or 'product_qa', instead classify as 'other'.
- If the classification is 'other', you should output the answer to the user's query trying to clarify the user's intent.
- If the classification is 'product_qa' or 'shopping_cart', you should only output the intent classification and no other text.
"""

   template = Template(prompt_template)

   prompt = template.render()

   messages = state.messages

   conversation = []

   for message in messages:
        conversation.append(convert_to_openai_messages(message))

   client = instructor.from_openai(OpenAI())

   response, raw_response = client.chat.completions.create_with_completion(
        model="gpt-4.1-mini",
        response_model=IntentRouterResponse,
        messages=[{"role": "system", "content": prompt}, *conversation],
        temperature=0.5,
   )

   if response.user_intent == "product_qa":
      ai_message = []
   elif response.user_intent == "shopping_cart":
      ai_message = []
   else:
      ai_message = [AIMessage(
         content=response.answer,
      )]

   return {
      "messages": ai_message,
      "user_intent": response.user_intent,
      "answer": response.answer
      }

# ======================================================================
# Product QA Agent Tool Router Edge
# ======================================================================
print("\n=== Product QA Agent Tool Router Edge ===")

def product_qa_agent_tool_edge(state) -> str:
    """Decide whether to continue or end"""

    if state.product_qa_agent.final_answer:
        return "end"
    elif state.product_qa_agent.iteration > 4:
        return "end"
    elif len(state.product_qa_agent.tool_calls) > 0:
        return "tools"
    else:
        return "end"

# ======================================================================
# Shopping Cart Agent Tool Router Edge
# ======================================================================
print("\n=== Shopping Cart Agent Tool Router Edge ===")

def shopping_cart_agent_tool_edge(state) -> str:
    """Decide whether to continue or end"""

    if state.shopping_cart_agent.final_answer:
        return "end"
    elif state.shopping_cart_agent.iteration > 2:
        return "end"
    elif len(state.shopping_cart_agent.tool_calls) > 0:
        return "tools"
    else:
        return "end"

# ======================================================================
# User Intent Router
# ======================================================================
print("\n=== User Intent Router ===")

def user_intent_router(state):

    if state.user_intent == "product_qa":
        return "product_qa_agent"
    elif state.user_intent == "shopping_cart":
        return "shopping_cart_agent"
    else:
        return "end"

# ======================================================================
# Graph
# ======================================================================
print("\n=== Graph ===")

class AgentProperties(BaseModel):
    iteration: int = 0
    available_tools: List[Dict[str, Any]] = []
    tool_calls: List[ToolCall] = []
    final_answer: bool = False

class State(BaseModel):
    messages: Annotated[List[Any], add] = []
    user_intent: str = ""
    product_qa_agent: AgentProperties = Field(default_factory=AgentProperties)
    shopping_cart_agent: AgentProperties = Field(default_factory=AgentProperties)
    answer: str = ""
    references: Annotated[List[RAGUsedContext], add] = []
    user_id: str = ""
    cart_id: str = ""

workflow = StateGraph(State)

product_qa_agent_tools = [get_formatted_items_context, get_formatted_reviews_context]
product_qa_agent_tool_node = ToolNode(product_qa_agent_tools)
product_qa_agent_tool_descriptions = get_tool_descriptions(product_qa_agent_tools)

shopping_cart_agent_tools = [add_to_shopping_cart, remove_from_cart, get_shopping_cart]
shopping_cart_agent_tool_node = ToolNode(shopping_cart_agent_tools)
shopping_cart_agent_tool_descriptions = get_tool_descriptions(shopping_cart_agent_tools)

workflow.add_node("product_qa_agent", product_qa_agent)
workflow.add_node("shopping_cart_agent", shopping_cart_agent)
workflow.add_node("intent_router", intent_router_node)

workflow.add_node("product_qa_agent_tool_node", product_qa_agent_tool_node)
workflow.add_node("shopping_cart_agent_tool_node", shopping_cart_agent_tool_node)

workflow.add_edge(START, "intent_router")

workflow.add_conditional_edges(
    "intent_router",
    user_intent_router,
    {
        "product_qa_agent": "product_qa_agent",
        "shopping_cart_agent": "shopping_cart_agent",
        "end": END
    }
)

workflow.add_conditional_edges(
    "product_qa_agent",
    product_qa_agent_tool_edge,
    {
        "tools": "product_qa_agent_tool_node",
        "end": END
    }
)

workflow.add_conditional_edges(
    "shopping_cart_agent",
    shopping_cart_agent_tool_edge,
    {
        "tools": "shopping_cart_agent_tool_node",
        "end": END
    }
)

workflow.add_edge("product_qa_agent_tool_node", "product_qa_agent")
workflow.add_edge("shopping_cart_agent_tool_node", "shopping_cart_agent")

graph = workflow.compile()

# ======================================================================
# Test The Agent
# ======================================================================
print("\n=== Test The Agent ===")

initial_state = {
    "messages": [{"role": "user", "content": "Can I get some earphones and a laptop? Could you also give me some positive and negative reviews about each suggestion?"}],
    "user_id": "123456",
    "cart_id": "abcdefg",
    "product_qa_agent": {
        "iteration": 0,
        "final_answer": False,
        "available_tools": product_qa_agent_tool_descriptions,
        "tool_calls": []
    },
    "shopping_cart_agent": {
        "iteration": 0,
        "final_answer": False,
        "available_tools": shopping_cart_agent_tool_descriptions,
        "tool_calls": []
    }
}
config = {"configurable": {"thread_id": "test1111111111111111112"}}

with PostgresSaver.from_conn_string("postgresql://langgraph_user:langgraph_password@localhost:5433/langgraph_db") as checkpointer:

    graph = workflow.compile(checkpointer=checkpointer)

    for chunk in graph.stream(
        initial_state,
        config=config,
        stream_mode=["values"]
    ):
        print(chunk)
        if chunk[0] == "values":
            result_1 = chunk[1]

print(result_1["answer"])

# ======================================================================
# Multiturn conversation
# ======================================================================
print("\n=== Multiturn conversation ===")

initial_state = {
    "messages": [{"role": "user", "content": "Add the best reviewed earphones from your suggestions to my cart."}],
    "user_id": "123456",
    "cart_id": "abcdefg"
}
config = {"configurable": {"thread_id": "test1111111111111111112"}}

with PostgresSaver.from_conn_string("postgresql://langgraph_user:langgraph_password@localhost:5433/langgraph_db") as checkpointer:

    graph = workflow.compile(checkpointer=checkpointer)

    for chunk in graph.stream(
        initial_state,
        config=config,
        stream_mode=["values"]
    ):
        if chunk[0] == "values":
            result_2 = chunk[1]

print(result_2["answer"])
