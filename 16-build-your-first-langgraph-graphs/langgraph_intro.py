"""Chapter 16: build LangGraph graphs, from one node to an agent that loops through a tool.

The bootcamp notebook (langgraph_intro.ipynb) as a script: the same cells, in the same order.
Run:  uv run python langgraph_intro.py
"""
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent.parent / ".env")


# ======================================================================
# Import Dependencies
# ======================================================================
print("\n=== Import Dependencies ===")

from pydantic import BaseModel, Field

from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.messages import convert_to_openai_messages, convert_to_messages

from jinja2 import Template
from typing import Literal, Dict, Any, Annotated, List
from operator import add
from openai import OpenAI

import random
import ast
import inspect
import instructor
import json

from utils.utils import get_tool_descriptions, format_ai_message

# ======================================================================
# Single Node Graph
# ======================================================================
print("\n=== Single Node Graph ===")

class State(BaseModel):
    message: str
    answer: str = ""
    vibe: str

def append_vibes_to_query(state: State) -> dict:

    return {
        "answer": f"{state.message} {state.vibe}"
    }

workflow = StateGraph(State)

workflow.add_node("append_vibes_to_query", append_vibes_to_query)

workflow.add_edge(START, "append_vibes_to_query")
workflow.add_edge("append_vibes_to_query", END)

graph = workflow.compile()

initial_state = {
    "message": "Give me some vibes!",
    "vibe": "I'm feeling like a badass today!"
}

result = graph.invoke(initial_state)

print(result)

initial_state = {
    "message": "Give me some vibes!",
    "answer": "abc",
    "vibe": "I'm feeling like a badass today!"
}

result = graph.invoke(initial_state)

print(result)

# ======================================================================
# Conditional Graph
# ======================================================================
print("\n=== Conditional Graph ===")

class State(BaseModel):
    message: str
    answer: str = ""

def append_vibes_to_query(state: State) -> dict:

    return {
        "answer": state.message
    }

def append_vibe_1(state: State) -> dict:

    vibe = "I'm feeling like a badass today!"

    return {
        "answer": f"{state.message} {vibe}"
    }

def append_vibe_2(state: State) -> dict:

    vibe = "I'm feeling like a boss today!"

    return {
        "answer": f"{state.message} {vibe}"
    }

def append_vibe_3(state: State) -> dict:

    vibe = "I'm feeling like a legend today!"

    return {
        "answer": f"{state.message} {vibe}"
    }

def router(state: State) -> Literal["append_vibe_1", "append_vibe_2", "append_vibe_3"]:

    vibes = ["append_vibe_1", "append_vibe_2", "append_vibe_3"]

    vibe_path = random.choice(vibes)

    return vibe_path

workflow = StateGraph(State)

workflow.add_node("append_vibes_to_query", append_vibes_to_query)
workflow.add_node("append_vibe_1", append_vibe_1)
workflow.add_node("append_vibe_2", append_vibe_2)
workflow.add_node("append_vibe_3", append_vibe_3)

workflow.add_conditional_edges(
    "append_vibes_to_query",
    router,
    {
        "append_vibe_1": "append_vibe_1",
        "append_vibe_2": "append_vibe_2",
        "append_vibe_3": "append_vibe_3"
    }
)

workflow.add_edge(START, "append_vibes_to_query")

workflow.add_edge("append_vibe_1", END)
workflow.add_edge("append_vibe_2", END)
workflow.add_edge("append_vibe_3", END)

graph = workflow.compile()

initial_state = {
    "message": "I am here to add some vibes:",
}

result = graph.invoke(initial_state)

print(result)

result = graph.invoke(initial_state)

print(result)

# ======================================================================
# Agent Graph
# ======================================================================
print("\n=== Agent Graph ===")

def append_vibes(query: str, vibe: str) -> str:
    """Takes in a query and a vibe and returns a string with the query and vibe appended.

    Args:
        query: The query to append the vibe to.
        vibe: The vibe to append to the query.

    Returns:
        A string with the query and vibe appended.
    """
    
    return f"{query} {vibe}"

print(get_tool_descriptions([append_vibes]))

class ToolCall(BaseModel):
    name: str
    arguments: dict

class AgentResponse(BaseModel):
    answer: str
    tool_calls: List[ToolCall] = []

class State(BaseModel):
    messages: Annotated[List[Any], add] = []
    message: str = ""
    iteration: int = 0
    answer: str = ""
    available_tools: List[Dict[str, Any]] = []
    tool_calls: List[ToolCall] = []

def agent_node(state: State) -> dict:

    prompt_template = """You are an assistant that is generating vibes for a user.

## Tools

<Available tools>
{{ available_tools | tojson }}
</Available tools>

Use only the tool names listed above, exactly as written. Place all parameters inside the "arguments" object.

## Tool Call Examples

- Append vibes to the user's query:
{
   "name": "append_vibes",
   "arguments": {"query": "Give me some vibes!", "vibe": "I am feeling like a badass today!"}
}

## Instructions

- You need to use the tools to add vibes to the user's query.
- Add a random vibe to the user's query.
"""

    template = Template(prompt_template)

    prompt = template.render(
        available_tools=state.available_tools
    )

    client = instructor.from_provider(
        "openai/gpt-4.1-mini",
        mode=instructor.Mode.RESPONSES_TOOLS
    )

    response, raw_response = client.create_with_completion(
        messages=[
                {"role": "system", "content": prompt}
            ],
            response_model=AgentResponse
    )

    ai_message = format_ai_message(response)

    
    return {
        "messages": [ai_message],
        "tool_calls": response.tool_calls
    }

# ======================================================================
# Short explainer on message types and formatting
# ======================================================================
print("\n=== Short explainer on message types and formatting ===")

conversation  = [
    {'role': 'user', 'content': 'Give me some vibes!'},
    {'role': 'assistant', 'content': 'I am here to add some vibes:'},
    {'role': 'user', 'content': 'I am feeling like a badass today!'}
]

print(convert_to_messages(conversation))

print(convert_to_openai_messages(convert_to_messages(conversation)))

dummy_response = AgentResponse(answer="I am here to add some vibes:", tool_calls=[ToolCall(name="append_vibes", arguments={"query": "Give me some vibes!", "vibe": "I am feeling like a badass today!"})])

print(format_ai_message(dummy_response))

# ======================================================================
# End of Short explainer on message types and formatting
# ======================================================================
print("\n=== End of Short explainer on message types and formatting ===")

def tool_router(state: State) -> dict:

    if len(state.tool_calls) > 0:
        return "tools"
    else:
        return "end"

workflow = StateGraph(State)

tools = [append_vibes]
tool_node = ToolNode(tools)
tool_descriptions = get_tool_descriptions(tools)

workflow.add_node("tool_node", tool_node)
workflow.add_node("agent_node", agent_node)

workflow.add_edge(START, "agent_node")

workflow.add_conditional_edges(
    "agent_node",
    tool_router,
    {
        "tools": "tool_node",
        "end": END
    }
)

workflow.add_edge("tool_node", END)

graph = workflow.compile()

initial_state = {
    "message": "Give me some vibes!",
    "available_tools": tool_descriptions
}

result = graph.invoke(initial_state)

print(result)

# ======================================================================
# Agent Graph with Loopback from Tools (ReAct Agent)
# ======================================================================
print("\n=== Agent Graph with Loopback from Tools (ReAct Agent) ===")

def append_vibes(query: str, vibe: str) -> str:
    """Takes in a query and a vibe and returns a string with the query and vibe appended.

    Args:
        query: The query to append the vibe to.
        vibe: The vibe to append to the query.

    Returns:
        A string with the query and vibe appended.
    """
    
    return f"{query} {vibe}"

class ToolCall(BaseModel):
    name: str
    arguments: dict

class AgentResponse(BaseModel):
    answer: str
    tool_calls: List[ToolCall] = []

class State(BaseModel):
    messages: Annotated[List[Any], add] = []
    message: str = ""
    iteration: int = 0
    answer: str = ""
    available_tools: List[Dict[str, Any]] = []
    tool_calls: List[ToolCall] = []

def agent_node(state: State) -> dict:

    prompt_template = """You are an assistant that is generating vibes for a user.

## Tools

<Available tools>
{{ available_tools | tojson }}
</Available tools>

Use only the tool names listed above, exactly as written. Place all parameters inside the "arguments" object.

## Tool Call Examples

- Append vibes to the user's query:
{
   "name": "append_vibes",
   "arguments": {"query": "Give me some vibes!", "vibe": "I am feeling like a badass today!"}
}

## Instructions

- You need to use the tools to add vibes to the user's query.
- Add a random vibe to the user's query.
- You must return a tool call in the first interaction.
"""

    template = Template(prompt_template)

    prompt = template.render(
        available_tools=state.available_tools
    )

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
        response_model=AgentResponse
    )

    ai_message = format_ai_message(response)

    
    return {
        "messages": [ai_message],
        "tool_calls": response.tool_calls,
        "iteration": state.iteration + 1,
        "answer": response.answer
    }

def tool_router(state: State) -> dict:

    if state.iteration > 2:
        return "end"
    elif len(state.tool_calls) > 0:
        return "tools"
    else:
        return "end"

workflow = StateGraph(State)

tools = [append_vibes]
tool_node = ToolNode(tools)
tool_descriptions = get_tool_descriptions(tools)

workflow.add_node("tool_node", tool_node)
workflow.add_node("agent_node", agent_node)

workflow.add_edge(START, "agent_node")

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

initial_state = {
    "message": "Give me some vibes!",
    "available_tools": tool_descriptions
}

result = graph.invoke(initial_state)

print(result)
