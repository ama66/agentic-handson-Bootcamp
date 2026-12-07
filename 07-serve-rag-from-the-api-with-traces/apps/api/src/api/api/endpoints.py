from fastapi import APIRouter, Request
from qdrant_client import QdrantClient
from api.api.models import RAGRequest, RAGResponse

from api.agents.retrieval_generation import rag_pipeline

import logging
import os


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Inside Docker the API finds chapter 00's Qdrant by the name "qdrant".
qdrant_client = QdrantClient(url=os.getenv("QDRANT_URL", "http://qdrant:6333"))

rag_router = APIRouter()

@rag_router.post("/")
def chat(
    request: Request,
    payload: RAGRequest
) -> RAGResponse:

    result = rag_pipeline(payload.query, qdrant_client)

    return RAGResponse(answer=result["answer"])


api_router = APIRouter()
api_router.include_router(rag_router, prefix="/rag", tags=["rag"])