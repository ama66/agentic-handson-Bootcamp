"""Chapter 46: load the items and reviews collections into a Qdrant Cloud cluster instead of the local Qdrant.

The bootcamp notebook (qdrant_cloud.ipynb) as a script: the same cells, in the same order.
Run:  uv run python qdrant_cloud.py
"""
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent.parent / ".env")


# ======================================================================
# Qdrant Cloud
# ======================================================================
print("\n=== Qdrant Cloud ===")

# ======================================================================
# Import Dependencies
# ======================================================================
print("\n=== Import Dependencies ===")

import openai
import instructor
from pydantic import BaseModel, Field
import pandas as pd
from qdrant_client import QdrantClient
from qdrant_client import models
from qdrant_client.models import Filter, FieldCondition, MatchValue, VectorParams, Distance, SparseVectorParams, Modifier, PayloadSchemaType, PointStruct, Document, Prefetch, FusionQuery, MatchAny
import numpy as np
import tiktoken
import os

qdrant_client = QdrantClient(
    url=os.getenv("QDRANT_CLOUD_URL"),   # e.g. "https://<cluster-id>.eu-central-1-0.aws.cloud.qdrant.io"
    api_key=os.getenv("QDRANT_CLOUD_API_KEY")
)

# ======================================================================
# Items Collection
# ======================================================================
print("\n=== Items Collection ===")

# ======================================================================
# Create Qdrant collection for hybrid search
# ======================================================================
print("\n=== Create Qdrant collection for hybrid search ===")

print(qdrant_client.create_collection(
    collection_name="Amazon-items-collection-01-hybrid-search",
    vectors_config={
        "text-embedding-3-small": VectorParams(size=1536, distance=Distance.COSINE)
    },
    sparse_vectors_config={
        "bm25": SparseVectorParams(modifier=Modifier.IDF)
    }
))

print(qdrant_client.create_payload_index(
    collection_name="Amazon-items-collection-01-hybrid-search",
    field_name="parent_asin",
    field_schema=PayloadSchemaType.KEYWORD
))

# ======================================================================
# Embedding Functions
# ======================================================================
print("\n=== Embedding Functions ===")

def get_embedding(text, model="text-embedding-3-small"):    
    response = openai.embeddings.create(
        input=text,
        model=model,
    )
    return response.data[0].embedding

def get_embeddings_batch(text_list, model="text-embedding-3-small", batch_size=100):
    
    if len(text_list) <= batch_size:
        response = openai.embeddings.create(input=text_list, model=model)
        return [embedding.embedding for embedding in response.data]
    
    all_embeddings = []
    counter = 1
    for i in range(0, len(text_list), batch_size):
        batch = text_list[i:i + batch_size]
        response = openai.embeddings.create(input=batch, model=model)
        all_embeddings.extend([embedding.embedding for embedding in response.data])
        print(f"Processed {counter * batch_size} of {len(text_list)}")
        counter += 1
    
    return all_embeddings

# ======================================================================
# Read the sampled dataset with Amazon inventory data
# ======================================================================
print("\n=== Read the sampled dataset with Amazon inventory data ===")

df_items = pd.read_json("../../data/meta_Electronics_2022_2023_with_category_ratings_100_sample_1000.jsonl", lines=True)

print(df_items.head())

# ======================================================================
# Preprocess title and features
# ======================================================================
print("\n=== Preprocess title and features ===")

def preprocess_description(row):
    return f"{row['title']} {' '.join(row['features'])}"

def extract_first_large_image(row):
    return row["images"][0].get("large", "")

df_items["description"] = df_items.apply(preprocess_description, axis=1)
df_items["image"] = df_items.apply(extract_first_large_image, axis=1)

print(df_items.head())

print(list(df_items["description"].items())[0])

print(list(df_items["image"].items())[0])

data_to_embed = df_items[["description", "image", "rating_number", "price", "average_rating", "parent_asin"]].to_dict(orient="records")

print(data_to_embed)

print(len(data_to_embed))

text_to_embed = [item["description"] for item in data_to_embed]

print(text_to_embed)

embeddings = get_embeddings_batch(text_to_embed)

print(len(embeddings))

pointstructs = []
i = 1
for embedding, data in zip(embeddings, data_to_embed):
    pointstructs.append(
        PointStruct(
            id=i,
            vector={
                "text-embedding-3-small": embedding,
                "bm25": Document(
                    text=data["description"],
                    model="qdrant/bm25"
                )
            },
            payload=data
        )
    )
    i += 1

print(pointstructs[0].vector)

print(qdrant_client.upsert(
    collection_name="Amazon-items-collection-01-hybrid-search",
    points=pointstructs[0:500],
    wait=True
))

print(qdrant_client.upsert(
    collection_name="Amazon-items-collection-01-hybrid-search",
    points=pointstructs[500:],
    wait=True
))

# ======================================================================
# Hybrid Retrieval
# ======================================================================
print("\n=== Hybrid Retrieval ===")

def retrieve_data(query, qdrant_client, k=5):

    query_embedding = get_embedding(query)

    results = qdrant_client.query_points(
        collection_name="Amazon-items-collection-01-hybrid-search",
        prefetch=[
            Prefetch(
                query=query_embedding,
                using="text-embedding-3-small",
                limit=20
            ),
            Prefetch(
                query=Document(
                    text=query,
                    model="qdrant/bm25"
                ),
                using="bm25",
                limit=20
            )
        ],
        query=FusionQuery(fusion="rrf"),
        limit=k
    )

    retrieved_context_ids = []
    retieved_context = []
    similarity_scores = []
    retrieved_context_ratings = []

    for result in results.points:
        retrieved_context_ids.append(result.payload["parent_asin"])
        retieved_context.append(result.payload["description"])
        similarity_scores.append(result.score)
        retrieved_context_ratings.append(result.payload["average_rating"])

    return {
        "retrieved_context_ids": retrieved_context_ids,
        "retrieved_context": retieved_context,
        "similarity_scores": similarity_scores,
        "retrieved_context_ratings": retrieved_context_ratings
    }

results = retrieve_data("Can I get a tablet?", qdrant_client, k=20)

print(results)

# ======================================================================
# Reviews Collection
# ======================================================================
print("\n=== Reviews Collection ===")

print(qdrant_client.create_collection(
    collection_name="Amazon-reviews-collection-01",
    vectors_config={
        "text-embedding-3-small": VectorParams(size=1536, distance=Distance.COSINE)
    }
))

print(qdrant_client.create_payload_index(
    collection_name="Amazon-reviews-collection-01",
    field_name="parent_asin",
    field_schema=PayloadSchemaType.KEYWORD
))

# ======================================================================
# Retrieve all item IDs from Amazon Items Qdrant Collection
# ======================================================================
print("\n=== Retrieve all item IDs from Amazon Items Qdrant Collection ===")

dummy_vector = np.zeros(1536).tolist()

payload = qdrant_client.query_points(
    collection_name="Amazon-items-collection-01-hybrid-search",
    query=dummy_vector,
    using="text-embedding-3-small",
    limit=1000,
    with_payload=["parent_asin"],
    with_vectors=False
)

print(payload.points)

print(len(payload.points))

parent_asin_list = [item.payload["parent_asin"] for item in payload.points]

print(parent_asin_list)

# ======================================================================
# Load Amazon Reviews Dataset
# ======================================================================
print("\n=== Load Amazon Reviews Dataset ===")

df_reviews = pd.read_json("../../data/Electornics_2022_2023_with_category_ratings_100_sample_1000.jsonl", lines=True)

print(df_reviews.head())

print(len(df_reviews))

df_reviews_sample = df_reviews[df_reviews["parent_asin"].isin(parent_asin_list)]

print(len(df_reviews_sample))

# ======================================================================
# Define functions to preprocess reviews data
# ======================================================================
print("\n=== Define functions to preprocess reviews data ===")

def preprocess_reviews_data(row):
    return f"{row['title']} {row['text']}"

encoding = tiktoken.encoding_for_model("text-embedding-3-small")

print(encoding.encode("Can I get some earphones?"))

def token_count(row, model="text-embedding-3-small"):

    encoding = tiktoken.encoding_for_model(model)

    return len(encoding.encode(row["preprocessed_data"]))

df_reviews_sample["preprocessed_data"] = df_reviews_sample.apply(preprocess_reviews_data, axis=1)
df_reviews_sample["token_count"] = df_reviews_sample.apply(token_count, axis=1)

print(df_reviews_sample.head())

print(len(df_reviews_sample))

df_reviews_sample = df_reviews_sample[df_reviews_sample["token_count"] < 8192]

print(len(df_reviews_sample))

total_tokens = df_reviews_sample["token_count"].sum()

print(total_tokens)

# ======================================================================
# Embed the text and add additional fields to the payload of each vector for reviews
# ======================================================================
print("\n=== Embed the text and add additional fields to the payload of each vector for reviews ===")

data_to_embed_reviews = df_reviews_sample[["preprocessed_data", "parent_asin"]].to_dict(orient="records")

print(data_to_embed_reviews)

print(len(data_to_embed_reviews))

text_to_embed_reviews = [item["preprocessed_data"] for item in data_to_embed_reviews]

print(text_to_embed_reviews)

embeddings = get_embeddings_batch(text_to_embed_reviews, batch_size=500)

print(len(embeddings))

pointstructs = []
i = 1
for embedding, data in zip(embeddings, data_to_embed_reviews):
    pointstructs.append(
        PointStruct(
            id=i,
            vector={
                "text-embedding-3-small": embedding,
            },
            payload=data
        )
    )
    i += 1

print(pointstructs[0].vector)

batch_size_qdrant = 100
counter = 1
for i in range(0, len(pointstructs), batch_size_qdrant):
    batch = pointstructs[i:i + batch_size_qdrant]
    qdrant_client.upsert(
        collection_name="Amazon-reviews-collection-01",
        points=batch,
        wait=True
    )
    print(f"Processed {counter * batch_size_qdrant} of {len(pointstructs)}")
    counter += 1

# ======================================================================
# A function to run search against reviews on a prefiltered set of product IDs
# ======================================================================
print("\n=== A function to run search against reviews on a prefiltered set of product IDs ===")

def retrieve_prefiltered_reviews_data(query, parent_asins, k=5):

    query_embedding = get_embedding(query)

    results = qdrant_client.query_points(
        collection_name="Amazon-reviews-collection-01",
        prefetch=[
            Prefetch(
                query=query_embedding,
                using="text-embedding-3-small",
                filter=Filter(
                    must=[
                        FieldCondition(
                            key="parent_asin",
                            match=MatchAny(
                                any=parent_asins
                            )
                        )
                    ]
                ),
                limit=20
            )
        ],
        query=FusionQuery(fusion="rrf"),
        limit=k
    )

    return results

reviews = retrieve_prefiltered_reviews_data("bad quality", ["B0BDWN4RHW"])

print(reviews.points)

reviews = retrieve_prefiltered_reviews_data("bad quality", ["B0BDWN4RHW", "B09QGN5YT6"])

print(reviews.points)

reviews = retrieve_prefiltered_reviews_data("bad quality", ["B0BDWN4RHW", "B09QGN5YT6"], k=20)

print(reviews.points)

for point in reviews.points:
    print(point.payload["parent_asin"])
    print(point.payload["preprocessed_data"])
    print("-"*100)
