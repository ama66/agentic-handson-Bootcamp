"""Catch-up: builds chapter 24's reviews collection (Amazon-reviews-collection-01) from the reviews file.

This one DOES call OpenAI: there are no ready-made review embeddings (122,840 reviews would be a ~380 MB file).
It embeds every review of the 1,000 products: about 7 million tokens, roughly $0.15 with text-embedding-3-small,
and 5-10 minutes. It skips reviews longer than the model's 8,192-token limit, as chapter 24 does.

Run it if you skipped chapter 24:  uv run python catch_up_reviews.py
"""
import json
from pathlib import Path

import openai
import pandas as pd
import tiktoken
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PayloadSchemaType, PointStruct, VectorParams

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
load_dotenv(HERE.parent / ".env")
COLLECTION = "Amazon-reviews-collection-01"

if __name__ == "__main__":
    qdrant_client = QdrantClient(url="http://localhost:6333")
    if qdrant_client.collection_exists(COLLECTION):
        qdrant_client.delete_collection(COLLECTION)
    qdrant_client.create_collection(COLLECTION, vectors_config={"text-embedding-3-small": VectorParams(size=1536, distance=Distance.COSINE)})
    qdrant_client.create_payload_index(COLLECTION, field_name="parent_asin", field_schema=PayloadSchemaType.KEYWORD)

    products = {json.loads(l)["parent_asin"] for l in open(DATA / "meta_Electronics_2022_2023_with_category_ratings_100_sample_1000.jsonl")}
    df = pd.read_json(DATA / "Electornics_2022_2023_with_category_ratings_100_sample_1000.jsonl", lines=True)
    df = df[df["parent_asin"].isin(products)].copy()
    df["preprocessed_data"] = df.apply(lambda r: f"{r['title']} {r['text']}", axis=1)
    enc = tiktoken.encoding_for_model("text-embedding-3-small")
    df = df[df["preprocessed_data"].map(lambda t: len(enc.encode(t))) < 8192]
    rows = df[["preprocessed_data", "parent_asin"]].to_dict(orient="records")
    print(f"Embedding {len(rows)} reviews in batches of 500 ...")

    for start in range(0, len(rows), 500):
        batch = rows[start:start + 500]
        vectors = [e.embedding for e in openai.embeddings.create(input=[r["preprocessed_data"] for r in batch], model="text-embedding-3-small").data]
        qdrant_client.upsert(COLLECTION, points=[PointStruct(id=start + i + 1, vector={"text-embedding-3-small": v}, payload=r)
                                                 for i, (v, r) in enumerate(zip(vectors, batch))], wait=True)
        print(f"   {min(start + 500, len(rows))} of {len(rows)}")
    print(f"Caught up: {qdrant_client.count(COLLECTION).count} reviews in Qdrant collection {COLLECTION}")
