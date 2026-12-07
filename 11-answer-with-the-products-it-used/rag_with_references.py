"""Chapter 11: answer a question AND list the products the answer used (structured outputs in RAG).

  uv run python rag_with_references.py
  uv run python rag_with_references.py "do you have a turntable?"

The steps are the bootcamp notebook's (structured_outputs_rag.ipynb), in one script.
"""
import os, sys
from pathlib import Path

import instructor
import openai
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

client = instructor.from_provider("openai/gpt-5.4-nano", mode=instructor.Mode.RESPONSES_TOOLS)


# 1. The shape of the answer: the text, plus a list of the products it used
class RAGUsedContext(BaseModel):
    id: str = Field(description="ID of the item used to answer the question")
    description: str = Field(description="Short description of the item used to answer the question")


class RAGGenerationResponse(BaseModel):
    answer: str = Field(description="Answer to the question.")
    references: list[RAGUsedContext] = Field(description="List of items used to answer the question")


# 2. Retrieve and format: the same as chapter 06
def get_embedding(text, model="text-embedding-3-small"):
    return openai.embeddings.create(input=text, model=model).data[0].embedding


def retrieve_data(query, qdrant_client, k=5):
    results = qdrant_client.query_points(collection_name="Amazon-items-collection-01", query=get_embedding(query), limit=k)
    return {
        "retrieved_context_ids": [r.payload["parent_asin"] for r in results.points],
        "retrieved_context": [r.payload["description"] for r in results.points],
        "similarity_scores": [r.score for r in results.points],
        "retrieved_context_ratings": [r.payload["average_rating"] for r in results.points],
    }


def process_context(context):
    return "".join(f"- ID: {i}, rating: {r}, description: {c}\n" for i, c, r in
                   zip(context["retrieved_context_ids"], context["retrieved_context"], context["retrieved_context_ratings"]))


def build_prompt(preprocessed_context, question):
    return f"""
You are a shopping assistant that can answer questions about the products in stock.

You will be given a question and a list of context.

Instructions:
- Answer the question based on the provided context only.
- Never use word context and refer to it as the available products.

Context:
{preprocessed_context}

Question:
{question}
"""


# 3. Generate: Instructor fills both fields
def generate_answer(prompt):
    response, raw_response = client.create_with_completion(
        messages=[{"role": "system", "content": prompt}],
        reasoning={"effort": "none"},
        response_model=RAGGenerationResponse,
    )
    return response


def rag_pipeline(question, qdrant_client, top_k=5):
    retrieved_context = retrieve_data(question, qdrant_client, top_k)
    answer = generate_answer(build_prompt(process_context(retrieved_context), question))
    return {
        "data_object": answer,
        "answer": answer.answer,
        "references": answer.references,
        "question": question,
        "retrieved_context_ids": retrieved_context["retrieved_context_ids"],
        "retrieved_context": retrieved_context["retrieved_context"],
        "similarity_scores": retrieved_context["similarity_scores"],
    }


qdrant_client = QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))

if __name__ == "__main__":
    question = sys.argv[1] if len(sys.argv) > 1 else "Can you suggest me some earphones?"
    print("Question:", question)
    for k in (5, 10):
        out = rag_pipeline(question, qdrant_client, top_k=k)
        print(f"\n--- top_k={k}: {len(out['retrieved_context_ids'])} products found, the answer used {len(out['references'])} ---")
        print("Answer:", out["answer"])
        print("References:")
        for ref in out["references"]:
            print(f"   {ref.id}  {ref.description[:70]}")
