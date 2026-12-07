"""Chapter 38: run the ADK warehouse agent as an A2A server, and talk to it from a client.

The bootcamp notebook (a2a_client.ipynb) as a script: the same cells, in the same order.
Run:  uv run python a2a_client.py
"""
import asyncio
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent.parent / ".env")


# ======================================================================
# Warehouse Agent over A2A – client
# ======================================================================
print("\n=== Warehouse Agent over A2A – client ===")

# ======================================================================
# Import Dependencies
# ======================================================================
print("\n=== Import Dependencies ===")

import uuid

import httpx
from a2a.client import A2ACardResolver, ClientFactory
from a2a.types import (
    AgentCard,
    Message,
    MessageSendParams,
    Part,
    Role,
    SendMessageRequest,
    TextPart,
)

BASE_URL = "http://localhost:10001"
PUBLIC_AGENT_CARD_PATH = "/.well-known/agent.json"

async def _cell():
    async with httpx.AsyncClient() as httpx_client:
        # Initialize A2ACardResolver
        resolver = A2ACardResolver(
            httpx_client=httpx_client,
            base_url=BASE_URL,
        )

        try:
            print(
                f"Fetching public agent card from: {BASE_URL}{PUBLIC_AGENT_CARD_PATH}"
            )
            _public_card = await resolver.get_agent_card()
            print("Fetched public agent card")
            print(_public_card.model_dump_json(indent=2))

            final_agent_card_to_use = _public_card

        except Exception as e:
            print(f"Error fetching public agent card: {e}")
            raise RuntimeError("Failed to fetch public agent card")
    return locals()
globals().update(asyncio.run(_cell()))

async def _cell():
    timeout_config = httpx.Timeout(
        connect=10.0,   # Connection timeout
        read=100.0,     # Read timeout (important for long-running operations)
        write=10.0,     # Write timeout
        pool=10.0       # Pool timeout
    )

    client = await ClientFactory.connect(
        agent=BASE_URL,
        resolver_http_kwargs={"timeout": timeout_config}
    )

    print("A2AClient initialized")

    message_id = str(uuid.uuid4())
    message_payload = Message(
        role=Role.user,
        messageId=message_id,
        parts=[Part(root=TextPart(text="Hello, how are you?"))],
    )

    async for response in client.send_message(message_payload):
        print(response)
    return locals()
globals().update(asyncio.run(_cell()))

async def _cell():
    timeout_config = httpx.Timeout(
        connect=10.0,   # Connection timeout
        read=100.0,     # Read timeout (important for long-running operations)
        write=10.0,     # Write timeout
        pool=10.0       # Pool timeout
    )

    client = await ClientFactory.connect(
        agent=BASE_URL,
        resolver_http_kwargs={"timeout": timeout_config}
    )

    print("A2AClient initialized")

    message_id = str(uuid.uuid4())
    message_payload = Message(
        role=Role.user,
        messageId=message_id,
        parts=[Part(root=TextPart(text="What is the availability of B0C4NJPN4Q in all of the warehouses?"))],
    )

    print("Sending message")
    final_response = None
    async for response in client.send_message(message_payload):
        final_response = response

    print("Response:")
    for artifact in final_response[0].artifacts:
        for part in artifact.parts:
            print(part.root.text)
    return locals()
globals().update(asyncio.run(_cell()))
