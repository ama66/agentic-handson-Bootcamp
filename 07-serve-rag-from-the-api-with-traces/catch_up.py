"""Catch-up: puts chapter 05's 50 products into Qdrant, from the ready-made embeddings. No OpenAI calls.

Run it if you skipped chapter 05:  uv run python catch_up.py
"""
import json, os
from pathlib import Path
import pandas as pd
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

DATA = Path(__file__).resolve().parent.parent / "data"
COLLECTION = "Amazon-items-collection-01"


def load(qdrant_client):
    df = pd.read_json(DATA / "meta_Electronics_2022_2023_with_category_ratings_100_sample_1000.jsonl", lines=True)
    df["description"] = df.apply(lambda r: f"{r['title']} {' '.join(r['features'])}", axis=1)
    df["image"] = df.apply(lambda r: r["images"][0].get("large", ""), axis=1)
    rows = df.sample(50, random_state=42)[["description", "image", "rating_number", "price", "average_rating", "parent_asin"]].to_dict(orient="records")
    ready = {}
    for line in open(DATA / "item_embeddings.jsonl"):
        r = json.loads(line); ready[r["parent_asin"]] = r["text-embedding-3-small"]
    if qdrant_client.collection_exists(COLLECTION):
        qdrant_client.delete_collection(COLLECTION)
    qdrant_client.create_collection(COLLECTION, vectors_config=VectorParams(size=1536, distance=Distance.COSINE))
    qdrant_client.upsert(COLLECTION, points=[PointStruct(id=i, vector=ready[r["parent_asin"]], payload=r) for i, r in enumerate(rows)])
    return qdrant_client.count(COLLECTION).count


if __name__ == "__main__":
    n = load(QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333")))
    print(f"Caught up: {n} products in Qdrant collection {COLLECTION}")
