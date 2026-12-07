"""Chapter 12: put all 1,000 products in a Qdrant collection that can search by meaning AND by keywords,
then compare the three ways of searching.

  uv run python hybrid_search.py                       # embed the 1,000 products with OpenAI, load, compare
  uv run python hybrid_search.py --ready               # load ready-made embeddings instead (no OpenAI for loading)
  uv run python hybrid_search.py --search "a tablet?"  # only compare searches (collection already loaded)

The steps are the bootcamp notebook's (hybrid_search.ipynb), in one script.
"""
import json, os, sys
from pathlib import Path

import openai
import pandas as pd
from dotenv import load_dotenv
from qdrant_client import QdrantClient, models
from qdrant_client.models import (Distance, Document, FusionQuery, Modifier, PayloadSchemaType, PointStruct,
                                  Prefetch, SparseVectorParams, VectorParams)

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
load_dotenv(HERE.parent / ".env")

COLLECTION = "Amazon-items-collection-01-hybrid-search"
qdrant_client = QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))


# 1. A collection with two kinds of vectors per product:
#    a dense one (OpenAI embedding: meaning) and a sparse one (BM25: keywords)
def create_collection():
    if qdrant_client.collection_exists(COLLECTION):
        qdrant_client.delete_collection(COLLECTION)
    qdrant_client.create_collection(
        collection_name=COLLECTION,
        vectors_config={"text-embedding-3-small": VectorParams(size=1536, distance=Distance.COSINE)},
        sparse_vectors_config={"bm25": SparseVectorParams(modifier=Modifier.IDF)},
    )
    # An index on parent_asin, so we can look products up by ID fast (chapter 15 does)
    qdrant_client.create_payload_index(collection_name=COLLECTION, field_name="parent_asin", field_schema=PayloadSchemaType.KEYWORD)


# 2. All 1,000 products, prepared as in chapter 05
def read_products():
    df_items = pd.read_json(DATA / "meta_Electronics_2022_2023_with_category_ratings_100_sample_1000.jsonl", lines=True)
    df_items["description"] = df_items.apply(lambda row: f"{row['title']} {' '.join(row['features'])}", axis=1)
    df_items["image"] = df_items.apply(lambda row: row["images"][0].get("large", ""), axis=1)
    return df_items[["description", "image", "rating_number", "price", "average_rating", "parent_asin"]].to_dict(orient="records")


def get_embeddings_batch(text_list, model="text-embedding-3-small", batch_size=100):
    all_embeddings = []
    for i in range(0, len(text_list), batch_size):
        response = openai.embeddings.create(input=text_list[i:i + batch_size], model=model)
        all_embeddings.extend([e.embedding for e in response.data])
        print(f"   embedded {min(i + batch_size, len(text_list))} of {len(text_list)}")
    return all_embeddings


def ready_embeddings(data):
    ready = {}
    for line in open(DATA / "item_embeddings.jsonl"):
        r = json.loads(line); ready[r["parent_asin"]] = r["text-embedding-3-small"]
    return [ready[d["parent_asin"]] for d in data]


# 3. Load: the dense vector we computed, and the text for BM25 (Qdrant turns it into keyword weights itself)
def load(data, embeddings):
    points = [
        PointStruct(
            id=i,
            vector={
                "text-embedding-3-small": embedding,
                "bm25": Document(text=d["description"], model="qdrant/bm25"),
            },
            payload=d,
        )
        for i, (embedding, d) in enumerate(zip(embeddings, data), start=1)
    ]
    qdrant_client.upsert(collection_name=COLLECTION, points=points[:500], wait=True)
    qdrant_client.upsert(collection_name=COLLECTION, points=points[500:], wait=True)
    return qdrant_client.count(COLLECTION).count


def get_embedding(text, model="text-embedding-3-small"):
    return openai.embeddings.create(input=text, model=model).data[0].embedding


def show(results):
    return [(p.payload["parent_asin"], round(p.score, 3), p.payload["description"][:55]) for p in results.points]


# 4a. Meaning only (as in chapters 05-11)
def dense_search(query, k):
    return qdrant_client.query_points(collection_name=COLLECTION, query=get_embedding(query), using="text-embedding-3-small", limit=k)


# 4b. Hybrid: top 20 by meaning + top 20 by keywords, merged with RRF (rank fusion)
def hybrid_search(query, k):
    return qdrant_client.query_points(
        collection_name=COLLECTION,
        prefetch=[
            Prefetch(query=get_embedding(query), using="text-embedding-3-small", limit=20),
            Prefetch(query=Document(text=query, model="qdrant/bm25"), using="bm25", limit=20),
        ],
        query=FusionQuery(fusion="rrf"),
        limit=k,
    )


# 4c. Weighted hybrid: the meaning list counts 3 times as much as the keyword list
def weighted_hybrid_search(query, k):
    return qdrant_client.query_points(
        collection_name=COLLECTION,
        prefetch=[
            Prefetch(query=get_embedding(query), using="text-embedding-3-small", limit=20),
            Prefetch(query=Document(text=query, model="qdrant/bm25"), using="bm25", limit=20),
        ],
        query=models.RrfQuery(rrf=models.Rrf(weights=[3, 1])),
        limit=k,
    )


def compare(query, k=8):
    print(f"\nSearch: {query}")
    for name, fn in [("Meaning only", dense_search), ("Hybrid (RRF)", hybrid_search), ("Weighted hybrid (3:1)", weighted_hybrid_search)]:
        print(f"\n  {name}:")
        for asin, score, text in show(fn(query, k)):
            print(f"   {score:6.3f}  {asin}  {text}")


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--search" not in args:
        create_collection()
        data = read_products()
        print(f"1. Created {COLLECTION} (dense + BM25) and read {len(data)} products")
        if "--ready" in args:
            embeddings = ready_embeddings(data)
            print("2. Took the ready-made embeddings (no OpenAI)")
        else:
            embeddings = get_embeddings_batch([d["description"] for d in data])
            print("2. Made the embeddings with OpenAI")
        print(f"3. Loaded {load(data, embeddings)} products")
        compare("Can I get a tablet?")
    else:
        i = args.index("--search")
        compare(args[i + 1] if len(args) > i + 1 else "Can I get a tablet?")
