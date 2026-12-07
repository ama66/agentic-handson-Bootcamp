"""Chapter 24: embed the product reviews into their own Qdrant collection, and give the agent a second tool that searches them.

The bootcamp notebook (multiple_tools.ipynb) as a script: the same cells, in the same order.
Run:  uv run python multiple_tools.py
"""
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent.parent / ".env")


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

# ======================================================================
# Create Qdrant colection for hybrid search
# ======================================================================
print("\n=== Create Qdrant colection for hybrid search ===")

qdrant_client = QdrantClient(url="http://localhost:6333")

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

df_reviews = pd.read_json("../data/Electornics_2022_2023_with_category_ratings_100_sample_1000.jsonl", lines=True)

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
# Embed the text and add additional filds to the payload of each vector for reviews
# ======================================================================
print("\n=== Embed the text and add additional filds to the payload of each vector for reviews ===")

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

# ======================================================================
# Define a reviews tool
# ======================================================================
print("\n=== Define a reviews tool ===")

def retrieve_prefiltered_reviews_data(query, parent_asins, k=5):

    query_embedding = get_embedding(query)

    qdrant_client = QdrantClient(url="http://localhost:6333")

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

    retrieved_context_ids = []
    retieved_context = []
    similarity_scores = []

    for result in results.points:
        retrieved_context_ids.append(result.payload["parent_asin"])
        retieved_context.append(result.payload["preprocessed_data"])
        similarity_scores.append(result.score)

    return {
        "retrieved_context_ids": retrieved_context_ids,
        "retrieved_context": retieved_context,
        "similarity_scores": similarity_scores
    }


def process_reviews_context(context):

    formatted_context = ""

    for id, chunk in zip(context["retrieved_context_ids"], context["retrieved_context"]):
        formatted_context += f"- ID: {id}, description: {chunk}\n"

    return formatted_context


def get_formatted_item_context(query: str, parent_asins: list[str], top_k: int = 5) -> str:

    """Get the top k reviews matching a query for a list of prefiltered items.
    
    Args:
        query: The query to get the top k reviews for
        item_list: The list of item IDs to prefilter for before running the query
        top_k: The number of reviews to retrieve, this should be at least 20 if multipple items are prefiltered
    
    Returns:
        A string of the top k context chunks with IDs prepending each chunk, each representing a review for a given inventory item for a given query.
    """

    context = retrieve_prefiltered_reviews_data(query, parent_asins, top_k)
    formatted_context = process_reviews_context(context)

    return formatted_context

result = get_formatted_item_context("bad quality", ["B0BDWN4RHW", "B09QGN5YT6"])

print(result)
