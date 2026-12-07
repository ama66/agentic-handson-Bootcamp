"""Goal: answer a shopping question using only the products in Qdrant (a basic RAG pipeline).

The functions are the bootcamp notebook's (rag_pipeline.ipynb), in one script:
  retrieve_data -> process_context -> build_prompt -> generate_answer

Run:  uv run python rag_pipeline.py
      uv run python rag_pipeline.py "do you have a good mouse for gaming?"
"""
import os, sys
import openai
from dotenv import load_dotenv
from qdrant_client import QdrantClient

load_dotenv("../.env")
COLLECTION = "Amazon-items-collection-01"


def get_embedding(text, model="text-embedding-3-small"):
    response = openai.embeddings.create(input=text, model=model)
    return response.data[0].embedding


# R: retrieve the k products closest in meaning to the question
def retrieve_data(query, qdrant_client, k=5):
    query_embedding = get_embedding(query)
    results = qdrant_client.query_points(collection_name=COLLECTION, query=query_embedding, limit=k)

    retrieved_context_ids, retrieved_context, similarity_scores, retrieved_context_ratings = [], [], [], []
    for result in results.points:
        retrieved_context_ids.append(result.payload["parent_asin"])
        retrieved_context.append(result.payload["description"])
        similarity_scores.append(result.score)
        retrieved_context_ratings.append(result.payload["average_rating"])

    return {
        "retrieved_context_ids": retrieved_context_ids,
        "retrieved_context": retrieved_context,
        "similarity_scores": similarity_scores,
        "retrieved_context_ratings": retrieved_context_ratings,
    }


# turn the products into one block of text
def process_context(context):
    formatted_context = ""
    for id, chunk, rating in zip(context["retrieved_context_ids"], context["retrieved_context"], context["retrieved_context_ratings"]):
        formatted_context += f"- ID: {id}, rating: {rating}, description: {chunk}\n"
    return formatted_context


# A: add the products to the instructions (augment)
def build_prompt(preprocessed_context, question):
    prompt = f"""
You are a shopping assistant that can answer questions about the products in stock.

You will be given a question and a list of context.

Instructions:
- Answer the question based on the provided context only.
- Never use word context and refer to it as the available products.
- Do not use markdown formatting.

Context:
{preprocessed_context}

Question:
{question}
"""
    return prompt


# G: the model writes the answer (generate)
def generate_answer(prompt):
    response = openai.chat.completions.create(
        model="gpt-5.4-nano",
        messages=[{"role": "system", "content": prompt}],
        reasoning_effort="none"
    )
    return response.choices[0].message.content


def rag_pipeline(question, qdrant_client, top_k=5):
    retrieved_context = retrieve_data(question, qdrant_client, top_k)
    preprocessed_context = process_context(retrieved_context)
    prompt = build_prompt(preprocessed_context, question)
    answer = generate_answer(prompt)
    return answer, retrieved_context


if __name__ == "__main__":
    question = sys.argv[1] if len(sys.argv) > 1 else "what kind of earphones can you offer?"
    qdrant_client = QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))
    answer, ctx = rag_pipeline(question, qdrant_client, top_k=10)
    print(f"Question: {question}\n")
    print("Products found in Qdrant (closest first):")
    for pid, score, d in zip(ctx["retrieved_context_ids"], ctx["similarity_scores"], ctx["retrieved_context"]):
        print(f"   {score:.3f}  {pid}  {d[:70]}")
    print("\nAnswer:\n" + answer)
