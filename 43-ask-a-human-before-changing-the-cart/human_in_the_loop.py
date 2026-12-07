"""Chapter 43: pause the agent before it adds to the cart, and wait for a person to approve or reject.

The bootcamp notebook (human_in_the_loop.ipynb) as a script: the same cells, in the same order.
Run:  uv run python human_in_the_loop.py
"""
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent.parent / ".env")


# ======================================================================
# Human in the Loop
# ======================================================================
print("\n=== Human in the Loop ===")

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
from langgraph.types import Send, Command, interrupt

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
from utils.tools import add_to_shopping_cart, get_shopping_cart, remove_from_cart, get_formatted_items_context, get_formatted_reviews_context, check_warehouse_availability, reserve_warehouse_items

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
    metadata={"ls_provider": "openai", "ls_model_name": "gpt-4.1"}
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
        model="gpt-4.1",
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
    metadata={"ls_provider": "openai", "ls_model_name": "gpt-4.1"}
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
        model="gpt-4.1",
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
# Shopping Cart Agent Human In The Loop Node
# ======================================================================
print("\n=== Shopping Cart Agent Human In The Loop Node ===")

@traceable(
    name="hitl_add_to_cart"
)
def hitl_add_to_cart(state) -> Command[Literal["shopping_cart_agent_tool_node", END]]:

    for tool_call in state.shopping_cart_agent.tool_calls:
        if tool_call.name == "add_to_shopping_cart":
            items_to_add =  tool_call.arguments["items"]
            break

    human_input = interrupt({
        "items_to_add": items_to_add
    })

    if human_input.get("confirmed"):
        return Command(
            update = {},
            goto = "shopping_cart_agent_tool_node"
        )
    else:

        last_msg = state.messages[-1]
        sanitized = AIMessage(
            content=last_msg.content,
            id=last_msg.id,  # same id = replace instead of append
        )

        return Command(
            update = {
                "messages": [sanitized],
                "answer": "You have rejected the addition of items to the cart."
            },
            goto = END
        )

# ======================================================================
# Warehouse Manager Agent
# ======================================================================
print("\n=== Warehouse Manager Agent ===")

class WarehouseManagerAgentResponse(BaseModel):
    answer: str = Field(description="Answer to the question.")
    final_answer: bool = False
    tool_calls: List[ToolCall] = []

@traceable(
    name="warehouse_manager_agent",
    run_type="llm",
    metadata={"ls_provider": "openai", "ls_model_name": "gpt-4.1"}
)
def warehouse_manager_agent(state) -> dict:

   prompt_template =  """You are a part of the shopping assistant that can manage available inventory in the warehouses.

You will be given a conversation history and a list of tools, your task is to perform actions requested by the latest user query. Answer part of the query that you can answer with the available tools.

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
- Check warehouse availability:
{
  "name": "check_warehouse_availability",
  "arguments": {
        "items": [
            {
                "product_id": "123",
                "quantity": 5
            },
            {
                "product_id": "456",
                "quantity": 10
            },
            {
                "product_id": "789",
                "quantity": 20
            }
        ]
  }
}

- Reserve warehouse items:
{
  "name": "reserve_warehouse_items",
  "arguments": {
        "reservations": [
            {
                "warehouse_id": "abc",
                "product_id": "123",
                "quantity": 10
            },
            {
                "warehouse_id": "def",
                "product_id": "456",
                "quantity": 10
            }
        ]
  }
}

After the tools are used you will get the outputs from the tools.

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
- You must always check the availability of the items in the warehouses before reserving them.
- Only reserve items in warehouses if entire order can be reserved or the user has confirmed that they want a partial reservation.
- If you cannot reserve any items, return an answer that the order cannot be reserved.
- If you can reserve some items, return an answer that the order can be partially reserved and include the details.
- If only partial quantity can be reserved in some warehouses, try to combine the required quantity from different warehouses.
- Try to reserve items from the closest warehouse to the user first if users location is provided.
"""

   template = Template(prompt_template)

   prompt = template.render(
      available_tools=state.warehouse_manager_agent.available_tools
   )

   messages = state.messages

   conversation = []

   for message in messages:
        conversation.append(convert_to_openai_messages(message))

   client = instructor.from_openai(OpenAI())

   response, raw_response = client.chat.completions.create_with_completion(
        model="gpt-4.1",
        response_model=WarehouseManagerAgentResponse,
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
      "warehouse_manager_agent": {
         "iteration": state.warehouse_manager_agent.iteration + 1,
         "final_answer": response.final_answer,
         "tool_calls": [tool_call.model_dump() for tool_call in response.tool_calls],
         "available_tools": state.warehouse_manager_agent.available_tools
      },
      "answer": response.answer
   }

# ======================================================================
# Coordinator Agent
# ======================================================================
print("\n=== Coordinator Agent ===")

class Delegation(BaseModel):
    agent: str
    task: str

class CoordinatorAgentResponse(BaseModel):
    next_agent: str
    plan: List[Delegation]
    final_answer: bool = False
    answer: str = ""

@traceable(
    name="coordinator_agent",
    run_type="llm",
    metadata={"ls_provider": "openai", "ls_model_name": "gpt-4.1"}
)
def coordinator_agent(state):

   prompt_template =  """You are a Coordinator Agent as part of a shopping assistant.

Your role is to create plans for solving user queries and delegate the tasks accordingly.
You will be given a conversation history, your task is to create a plan for solving the user's query.
After the plan is created, you should output the next agent to invoke and the task to be performed by that agent.
Once an agent finishes its task, you will be handed the control back, you should then review the conversation history and revise the plan.
If there is a sequence of tasks to be performed by a single agent, you should combine them into a single task.

The possible agents are:

- product_qa_agent: The user is asking a question about a product. This can be a question about available products, their specifications, user reviews etc.
- shopping_cart_agent: The user is asking to add or remove items from the shopping cart or questions about the current shopping cart.
- warehouse_manager_agent: The user is asking to reserve items from the warehouses or about availability of the items in warehouses.

CRITICAL RULES:
- If next_agent is "", final_answer MUST be false
(You cannot delegate the task to an agent and return to the user in the same response)
- If final_answer is true, next_agent MUST be ""
(You must wait for agent results before returning to user)
- If you need to call other agents before answering, set:
next_agent="...", final_answer=false
- After receiving agent results, you can then set:
next_agent="", final_answer=true
- One of the following has to be true:
next_agent is "" and final_answer is true
next_agent is not "" and final_answer is false

Additional instructions:

- Do not route to any agent if the user's query needs clarification. Do it yourself.
- Write the plan to the plan field.
- Write the next agent to invoke to the next_agent field.
- Once you have all the information needed to answer the user's query, you should set the final_answer field to True and output the answer to the user's query.
- The final answer to the user query should be a comprehensive answer that explains the actions that were performed to answer the query.
- Never set final_answer to true if the plan is not complete.
- You should output the next_agent field as well as the plan field.
"""

   template = Template(prompt_template)

   prompt = template.render()

   messages = state.messages

   conversation = []

   for message in messages:
        conversation.append(convert_to_openai_messages(message))

   client = instructor.from_openai(OpenAI())

   response, raw_response = client.chat.completions.create_with_completion(
        model="gpt-4.1",
        response_model=CoordinatorAgentResponse,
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

   if response.final_answer:
      ai_message = [AIMessage(
         content=response.answer,
      )]
   else:
      ai_message = []

   return {
      "messages": ai_message,
      "answer": response.answer,
      "coordinator_agent": {
         "iteration": state.coordinator_agent.iteration + 1,
         "final_answer": response.final_answer,
         "next_agent": response.next_agent,
         "plan": [data.model_dump() for data in response.plan]
      }
   }

# ======================================================================
# Product QA Agent Tool Use Edge
# ======================================================================
print("\n=== Product QA Agent Tool Use Edge ===")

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
# Shopping Cart Agent Tool Use Edge
# ======================================================================
print("\n=== Shopping Cart Agent Tool Use Edge ===")

def shopping_cart_agent_tool_edge(state) -> str:
    """Decide whether to continue or end"""

    add_to_cart_tool_call = False
    for tool_call in state.shopping_cart_agent.tool_calls:
        if tool_call.name == "add_to_shopping_cart":
            add_to_cart_tool_call = True
            break

    if state.shopping_cart_agent.final_answer:
        return "end"
    elif state.shopping_cart_agent.iteration > 2:
        return "end"
    elif len(state.shopping_cart_agent.tool_calls) > 0:
        if add_to_cart_tool_call:
            return "hitl_add_to_cart"
        else:
            return "tools"
    else:
        return "end"

# ======================================================================
# Warehouse Manager Agent Tool Use Edge
# ======================================================================
print("\n=== Warehouse Manager Agent Tool Use Edge ===")

def warehouse_manager_agent_tool_edge(state) -> str:
    """Decide whether to continue or end"""

    if state.warehouse_manager_agent.final_answer:
        return "end"
    elif state.warehouse_manager_agent.iteration > 2:
        return "end"
    elif len(state.warehouse_manager_agent.tool_calls) > 0:
        return "tools"
    else:
        return "end"

# ======================================================================
# Coordinator Agent Edge
# ======================================================================
print("\n=== Coordinator Agent Edge ===")

def coordinator_agent_edge(state):

    if state.coordinator_agent.iteration > 3:
        return "end"
    elif state.coordinator_agent.final_answer and len(state.coordinator_agent.plan) == 0:
        return "end"
    elif state.coordinator_agent.next_agent == "product_qa_agent":
        return "product_qa_agent"
    elif state.coordinator_agent.next_agent == "shopping_cart_agent":
        return "shopping_cart_agent"
    elif state.coordinator_agent.next_agent == "warehouse_manager_agent":
        return "warehouse_manager_agent"
    else:
        return "end"

# ======================================================================
# Graph
# ======================================================================
print("\n=== Graph ===")

class AgentProperties(BaseModel):
    iteration: int = 0
    final_answer: bool = False
    available_tools: List[Dict[str, Any]] = []
    tool_calls: List[ToolCall] = []


class CoordinatorAgentProperties(BaseModel):
    iteration: int = 0
    final_answer: bool = False
    plan: List[Delegation] = []
    next_agent: str = ""


class State(BaseModel):
    messages: Annotated[List[Any], add] = []
    user_intent: str = ""
    product_qa_agent: AgentProperties = Field(default_factory=AgentProperties)
    shopping_cart_agent: AgentProperties = Field(default_factory=AgentProperties)
    warehouse_manager_agent: AgentProperties = Field(default_factory=AgentProperties)
    coordinator_agent: CoordinatorAgentProperties = Field(default_factory=CoordinatorAgentProperties)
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

warehouse_manager_agent_tools = [check_warehouse_availability, reserve_warehouse_items]
warehouse_manager_agent_tool_node = ToolNode(warehouse_manager_agent_tools)
warehouse_manager_agent_tool_descriptions = get_tool_descriptions(warehouse_manager_agent_tools)

workflow.add_node("product_qa_agent", product_qa_agent)
workflow.add_node("shopping_cart_agent", shopping_cart_agent)
workflow.add_node("warehouse_manager_agent", warehouse_manager_agent)
workflow.add_node("coordinator_agent", coordinator_agent)
workflow.add_node("hitl_add_to_cart", hitl_add_to_cart)

workflow.add_node("product_qa_agent_tool_node", product_qa_agent_tool_node)
workflow.add_node("shopping_cart_agent_tool_node", shopping_cart_agent_tool_node)
workflow.add_node("warehouse_manager_agent_tool_node", warehouse_manager_agent_tool_node)
workflow.add_edge(START, "coordinator_agent")

workflow.add_conditional_edges(
    "coordinator_agent",
    coordinator_agent_edge,
    {
        "product_qa_agent": "product_qa_agent",
        "shopping_cart_agent": "shopping_cart_agent",
        "warehouse_manager_agent": "warehouse_manager_agent",
        "end": END
    }
)

workflow.add_conditional_edges(
    "product_qa_agent",
    product_qa_agent_tool_edge,
    {
        "tools": "product_qa_agent_tool_node",
        "end": "coordinator_agent"
    }
)

workflow.add_conditional_edges(
    "shopping_cart_agent",
    shopping_cart_agent_tool_edge,
    {
        "tools": "shopping_cart_agent_tool_node",
        "hitl_add_to_cart": "hitl_add_to_cart",
        "end": "coordinator_agent"
    }
)

workflow.add_conditional_edges(
    "warehouse_manager_agent",
    warehouse_manager_agent_tool_edge,
    {
        "tools": "warehouse_manager_agent_tool_node",
        "end": "coordinator_agent"
    }
)

workflow.add_edge("product_qa_agent_tool_node", "product_qa_agent")
workflow.add_edge("shopping_cart_agent_tool_node", "shopping_cart_agent")
workflow.add_edge("warehouse_manager_agent_tool_node", "warehouse_manager_agent")

graph = workflow.compile()

# ======================================================================
# Test The Agent
# ======================================================================
print("\n=== Test The Agent ===")

initial_state = {
    "messages": [{"role": "user", "content": "Can you find me some earphones and add the best reviewed ones to my cart?"}],
    "user_id": "123",
    "cart_id": "456",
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
    },
    "warehouse_manager_agent": {
        "iteration": 0,
        "final_answer": False,
        "available_tools": warehouse_manager_agent_tool_descriptions,
        "tool_calls": []
    },
    "coordinator_agent": {
        "iteration": 0,
        "final_answer": False,
        "plan": [],
        "next_agent": ""
    }
}
config = {"configurable": {"thread_id": "test11111111111111111111"}}

with PostgresSaver.from_conn_string("postgresql://langgraph_user:langgraph_password@localhost:5433/langgraph_db") as checkpointer:

    graph = workflow.compile(checkpointer=checkpointer)

    for chunk in graph.stream(
        initial_state,
        config=config,
        stream_mode=["values", "debug"]
    ):
        print(chunk)
        if chunk[0] == "values":
            result_1 = chunk[1]

print(result_1["answer"])

initial_state = Command(
    resume = {
        "confirmed": True
    }
)
config = {"configurable": {"thread_id": "test11111111111111111111"}}

with PostgresSaver.from_conn_string("postgresql://langgraph_user:langgraph_password@localhost:5433/langgraph_db") as checkpointer:

    graph = workflow.compile(checkpointer=checkpointer)

    for chunk in graph.stream(
        initial_state,
        config=config,
        stream_mode=["values", "debug"]
    ):
        print(chunk)
        if chunk[0] == "values":
            result_1 = chunk[1]

print(result_1["answer"])

# ======================================================================
# Disaprove Action
# ======================================================================
print("\n=== Disaprove Action ===")

initial_state = {
    "messages": [{"role": "user", "content": "Can you find me some earphones and add the best reviewed ones to my cart?"}],
    "user_id": "123",
    "cart_id": "456",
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
    },
    "warehouse_manager_agent": {
        "iteration": 0,
        "final_answer": False,
        "available_tools": warehouse_manager_agent_tool_descriptions,
        "tool_calls": []
    },
    "coordinator_agent": {
        "iteration": 0,
        "final_answer": False,
        "plan": [],
        "next_agent": ""
    }
}
config = {"configurable": {"thread_id": "test11111111111111111112"}}

with PostgresSaver.from_conn_string("postgresql://langgraph_user:langgraph_password@localhost:5433/langgraph_db") as checkpointer:

    graph = workflow.compile(checkpointer=checkpointer)

    for chunk in graph.stream(
        initial_state,
        config=config,
        stream_mode=["values", "debug"]
    ):
        print(chunk)
        if chunk[0] == "values":
            result_1 = chunk[1]
        if chunk[0] == "debug" and len(chunk[1].get('payload', {}).get('interrupts', [])) > 0:
            hitl_event = chunk

print(hitl_event[1])

print(len(hitl_event[1].get('payload', {}).get('interrupts', [])) > 0)

print(hitl_event[1].get('payload', {}).get('interrupts', [])[0].get('value'))

initial_state = Command(
    resume = {
        "confirmed": False
    }
)
config = {"configurable": {"thread_id": "test11111111111111111112"}}

with PostgresSaver.from_conn_string("postgresql://langgraph_user:langgraph_password@localhost:5433/langgraph_db") as checkpointer:

    graph = workflow.compile(checkpointer=checkpointer)

    for chunk in graph.stream(
        initial_state,
        config=config,
        stream_mode=["values", "debug"]
    ):
        print(chunk)
        if chunk[0] == "values":
            result_1 = chunk[1]

print(result_1["answer"])
