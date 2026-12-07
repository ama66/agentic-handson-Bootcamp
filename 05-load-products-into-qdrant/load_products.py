"""Goal: load 50 Amazon products into Qdrant, then search them by meaning.

Same steps as the bootcamp notebook (load_products.ipynb), in one script:
  1. read the 1,000 products and build a description (title + features) and an image link for each
  2. take 50 of them at random (seed 42), like the notebook
  3. turn each description into an embedding (1,536 numbers) with OpenAI
  4. save them in a new Qdrant collection: Amazon-items-collection-01
  5. search it with a question

Run:  uv run python load_products.py
      uv run python load_products.py --ready    (uses the ready-made embeddings in ../data: no OpenAI calls)
"""
import json, os, sys
from pathlib import Path

import openai
import pandas as pd
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

load_dotenv("../.env")
DATA = Path(__file__).resolve().parent.parent / "data"
COLLECTION = "Amazon-items-collection-01"
READY = "--ready" in sys.argv


def get_embedding(text, model="text-embedding-3-small"):
    response = openai.embeddings.create(input=text, model=model)
    return response.data[0].embedding


# 1. Read the products and build a description and an image link (notebook cells 8-10)
df_items = pd.read_json(DATA / "meta_Electronics_2022_2023_with_category_ratings_100_sample_1000.jsonl", lines=True)
df_items["description"] = df_items.apply(lambda row: f"{row['title']} {' '.join(row['features'])}", axis=1)
df_items["image"] = df_items.apply(lambda row: row["images"][0].get("large", ""), axis=1)
print(f"1. Read {len(df_items)} products")

# 2. Take 50 at random, like the notebook
df_sample = df_items.sample(50, random_state=42)
data_to_embed = df_sample[["description", "image", "rating_number", "price", "average_rating", "parent_asin"]].to_dict(orient="records")
print(f"2. Took {len(data_to_embed)} products at random (seed 42)")

# 3. Embeddings: one call per product, or the ready-made file
if READY:
    ready = {}
    for line in open(DATA / "item_embeddings.jsonl"):
        r = json.loads(line); ready[r["parent_asin"]] = r["text-embedding-3-small"]
    vectors = [ready[d["parent_asin"]] for d in data_to_embed]
    print(f"3. Loaded {len(vectors)} ready-made embeddings ({len(vectors[0])} numbers each)")
else:
    vectors = [get_embedding(d["description"]) for d in data_to_embed]
    print(f"3. Made {len(vectors)} embeddings with OpenAI ({len(vectors[0])} numbers each)")

# 4. A fresh collection in Qdrant, then save the 50 products in it
url = os.getenv("QDRANT_URL", "http://localhost:6333")
qdrant_client = QdrantClient(":memory:") if url == ":memory:" else QdrantClient(url=url)
if qdrant_client.collection_exists(COLLECTION):
    qdrant_client.delete_collection(COLLECTION)
qdrant_client.create_collection(
    collection_name=COLLECTION,
    vectors_config=VectorParams(size=1536, distance=Distance.COSINE)
)
pointstructs = [PointStruct(id=i, vector=v, payload=d) for i, (v, d) in enumerate(zip(vectors, data_to_embed))]
qdrant_client.upsert(collection_name=COLLECTION, points=pointstructs)
print(f"4. Saved {qdrant_client.count(COLLECTION).count} products in Qdrant collection {COLLECTION}")

# 5. Search by meaning (needs one OpenAI call for the question)
question = "Do you have anything that can play vinyls?"
if os.getenv("OPENAI_API_KEY"):
    results = qdrant_client.query_points(collection_name=COLLECTION, query=get_embedding(question), limit=5)
    print(f"5. Search: {question}")
    for p in results.points:
        print(f"   {p.score:.3f}  {p.payload['parent_asin']}  {p.payload['description'][:80]}")
else:
    print("5. Search skipped: add OPENAI_API_KEY to the course .env to search")
