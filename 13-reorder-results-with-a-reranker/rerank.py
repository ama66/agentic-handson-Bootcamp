"""Chapter 13: take the 20 products hybrid search finds, and let a reranker (Cohere) put them in a better order.

  uv run python rerank.py
  uv run python rerank.py "a mouse for gaming?"

The steps are the bootcamp notebook's (reranking.ipynb), in one script.
Needs CO_API_KEY (Cohere) in the course .env.
"""
import os, sys
from pathlib import Path

import cohere
import openai
from dotenv import load_dotenv
from qdrant_client import QdrantClient, models
from qdrant_client.models import Document, Prefetch

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

qdrant_client = QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))


def get_embedding(text, model="text-embedding-3-small"):
    return openai.embeddings.create(input=text, model=model).data[0].embedding


# 1. Retrieve: weighted hybrid search from chapter 12 (meaning counts 3x keywords)
def retrieve_data(query, qdrant_client, k=5):
    results = qdrant_client.query_points(
        collection_name="Amazon-items-collection-01-hybrid-search",
        prefetch=[
            Prefetch(query=get_embedding(query), using="text-embedding-3-small", limit=20),
            Prefetch(query=Document(text=query, model="qdrant/bm25"), using="bm25", limit=20),
        ],
        query=models.RrfQuery(rrf=models.Rrf(weights=[3, 1])),
        limit=k,
    )
    return {
        "retrieved_context_ids": [r.payload["parent_asin"] for r in results.points],
        "retrieved_context": [r.payload["description"] for r in results.points],
        "similarity_scores": [r.score for r in results.points],
        "retrieved_context_ratings": [r.payload["average_rating"] for r in results.points],
    }


# 2. Rerank: Cohere's model reads the question and each product's text, and scores how well they match
def rerank(query, documents, top_n=20):
    cohere_client = cohere.ClientV2()  # reads CO_API_KEY
    response = cohere_client.rerank(model="rerank-v4.0-pro", query=query, documents=documents, top_n=top_n)
    return response.results  # each has .index (position in documents) and .relevance_score


if __name__ == "__main__":
    query = sys.argv[1] if len(sys.argv) > 1 else "Can I get a tablet?"
    results = retrieve_data(query, qdrant_client, k=20)
    print(f"Question: {query}\n\n1. Hybrid search order (top 10 of 20):")
    for pos, (asin, text) in enumerate(zip(results["retrieved_context_ids"][:10], results["retrieved_context"]), 1):
        print(f"   {pos:2d}. {asin}  {text[:60]}")
    reranked = rerank(query, results["retrieved_context"])
    print("\n2. After Cohere rerank (top 10), with the old position:")
    for pos, r in enumerate(reranked[:10], 1):
        print(f"   {pos:2d}. (was {r.index + 1:2d})  {r.relevance_score:.3f}  {results['retrieved_context_ids'][r.index]}  {results['retrieved_context'][r.index][:45]}")
