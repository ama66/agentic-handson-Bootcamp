"""Chapter 10: get answers back as Python objects with fields you choose, using Instructor.

  uv run python structured_outputs.py          # steps 1-3 (no Qdrant needed) and step 4 (RAG)
  uv run python structured_outputs.py --no-rag # steps 1-3 only

The steps are the bootcamp notebook's (structured_outputs_intro.ipynb), in one script.
"""
import os, sys
from pathlib import Path

import instructor
import openai
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

prompt = """
You are a helpful assistant.
Return an answer to the question.
Question: what is your name?"""


# 1. A plain call: the reply is free text
def plain_call():
    response = openai.chat.completions.create(
        model="gpt-5.4-mini",
        messages=[{"role": "system", "content": prompt}],
        reasoning_effort="none",
    )
    return response.choices[0].message.content


# 2. Instructor: describe the shape you want as a Pydantic class...
client = instructor.from_provider("openai/gpt-5.4-nano", mode=instructor.Mode.RESPONSES_TOOLS)


class Answer(BaseModel):
    answer: str = Field(description="Answer to the question.")


# 3. ...add a field, and the model fills that too
class AnswerWithReasoning(BaseModel):
    answer: str = Field(description="Answer to the question.")
    reasoning: str = Field(description="Reasoning for the answer.")


def structured_call(response_model):
    # create_with_completion returns the object, plus the raw reply (with the token counts)
    response, raw_response = client.create_with_completion(
        messages=[{"role": "system", "content": prompt}],
        reasoning={"effort": "none"},
        response_model=response_model,
    )
    return response, raw_response


# 4. The RAG pipeline from chapter 06, with the answer as an object
class RAGGenerationResponse(BaseModel):
    answer: str = Field(description="Answer to the question.")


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
    return {"answer": answer.answer, "question": question,
            "retrieved_context_ids": retrieved_context["retrieved_context_ids"],
            "retrieved_context": retrieved_context["retrieved_context"],
            "similarity_scores": retrieved_context["similarity_scores"]}


qdrant_client = QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))

if __name__ == "__main__":
    print("1. Plain call -> free text:")
    print("  ", plain_call())
    obj, raw = structured_call(Answer)
    print("\n2. Instructor with Answer -> an object:")
    print("  ", repr(obj))
    print(f"   tokens: {raw.usage.input_tokens} in, {raw.usage.output_tokens} out")
    obj, _ = structured_call(AnswerWithReasoning)
    print("\n3. Instructor with AnswerWithReasoning -> two fields:")
    print("   answer:   ", obj.answer)
    print("   reasoning:", obj.reasoning)
    if "--no-rag" not in sys.argv:
        out = rag_pipeline("Can you suggest me some earphones?", qdrant_client)
        print("\n4. RAG pipeline, answer as RAGGenerationResponse:")
        print("  ", out["answer"])
