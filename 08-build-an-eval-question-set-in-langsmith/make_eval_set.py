"""Chapter 08: turn the 50 products in Qdrant into 30 test questions, and save them in LangSmith.

  uv run python make_eval_set.py                   # make the questions with OpenAI, save them, upload them
  uv run python make_eval_set.py --no-langsmith    # make and save them only
  uv run python make_eval_set.py --ready           # skip OpenAI: upload ready/eval_questions.json

The steps are the bootcamp notebook's (evaluation_dataset.ipynb), in one script.
"""
import json, os, sys
from pathlib import Path

import openai
from dotenv import load_dotenv
from langsmith import Client
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue

HERE = Path(__file__).resolve().parent
load_dotenv(HERE.parent / ".env")

COLLECTION = "Amazon-items-collection-01"
DATASET = "rag-evaluation-dataset"
OUT_FILE = HERE / "eval_questions.json"
READY_FILE = HERE / "ready" / "eval_questions.json"

qdrant_client = QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))


# 1. Read every product in the collection (only its ID and its text)
def read_products():
    points = qdrant_client.scroll(collection_name=COLLECTION, limit=100, with_payload=True, with_vectors=False)[0]
    return [{"id": p.payload["parent_asin"], "text": p.payload["description"]} for p in points]


# 2. The prompt: ask for 30 questions a shopper might ask, with the product IDs that answer each one
output_schema = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "question": {"type": "string", "description": "Suggested question."},
            "chunk_ids": {"type": "array", "items": {"type": "string", "description": "ID of the chunk that could be used to answer the question."}},
            "answer_example": {"type": "string", "description": "Suggested answer grounded in the context."},
            "reasoning": {"type": "string", "description": "Reasoning why the question could be answered with the chunks."},
        },
    },
}

SYSTEM_PROMPT = f"""
I am building a RAG application. I have a collection of 50 chunks of text.
The RAG application will act as a shopping assistant that can answer questions about the stock of the products we have available.
I will provide all of the available products to you with IDs of each chunk.
Come up with 30 questions to which the answers could be grounded in the chunk context.
The questions should imitate a potential real user of this RAG system - a customer of the e-shop.
As an output I need you to provide me the list of questions and the IDs of the chunks that could be used to answer them.
Also, provide an example answer to the question given the context of the chunks.
Also, provide the reason why you chose the chunks to answer the questions.
Construct 10 questions that could use multipple chunks in the answer.
Construct 15 questions that could use single chunk in the answer.
Construct 5 questions that can't be answered with the available chunks.
Don't use word "chunks" in suggested questions, refer to the chunks as products.

<OUTPUT JSON SCHEMA>
{json.dumps(output_schema, indent=2)}
</OUTPUT JSON SCHEMA>

I need to be able to parse the json output.
"""


# 3. Ask the model for the questions
def make_questions(products):
    user_prompt = f"""
Here is the list of chunks, each list element is a dictionary with id and text:
{json.dumps(products, indent=2)}
"""
    response = openai.chat.completions.create(
        model="gpt-5.4-mini",
        messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}],
        reasoning_effort="none",
    )
    text = response.choices[0].message.content.strip()
    if text.startswith("```"):
        text = text.strip("`").removeprefix("json").strip()
    data = json.loads(text)
    return data["items"] if isinstance(data, dict) else data


# 4. Look up a product's full text by its ID
def get_description(parent_asin):
    points = qdrant_client.scroll(
        collection_name=COLLECTION,
        scroll_filter=Filter(must=[FieldCondition(key="parent_asin", match=MatchValue(value=parent_asin))]),
        limit=100, with_payload=True, with_vectors=False,
    )[0]
    return points[0].payload["description"]


# 5. Save the questions as a LangSmith dataset: one example per question
def upload(items):
    ls_client = Client(api_key=os.getenv("LANGSMITH_API_KEY"))
    if ls_client.has_dataset(dataset_name=DATASET):
        ls_client.delete_dataset(dataset_name=DATASET)
        print(f"   (replaced the old {DATASET})")
    dataset = ls_client.create_dataset(dataset_name=DATASET, description="RAG evaluation dataset")
    for item in items:
        ls_client.create_example(
            dataset_id=dataset.id,
            inputs={"question": item["question"]},
            outputs={
                "groumd_truth": item["answer_example"],  # spelled as in the bootcamp
                "reference_context_ids": item["chunk_ids"],
                "reference_descriptions": [get_description(i) for i in item["chunk_ids"]],
            },
        )
    return dataset


if __name__ == "__main__":
    args = sys.argv[1:]
    products = read_products()
    print(f"1. Read {len(products)} products from Qdrant collection {COLLECTION}")
    if "--ready" in args:
        items = json.loads(READY_FILE.read_text())
        print(f"2. Took {len(items)} ready-made questions from ready/eval_questions.json (no OpenAI)")
    else:
        items = make_questions(products)
        OUT_FILE.write_text(json.dumps(items, indent=2))
        print(f"2. gpt-5.4-mini wrote {len(items)} questions -> eval_questions.json")
    # Check: the model sometimes lists a product ID that is not in Qdrant. Drop those IDs.
    known = {p["id"] for p in products}
    made_up = [c for i in items for c in i["chunk_ids"] if c not in known]
    for i in items:
        i["chunk_ids"] = [c for c in i["chunk_ids"] if c in known]
    if made_up:
        print(f"   check: dropped {len(made_up)} product ID(s) the model made up: {sorted(set(made_up))}")
    single = sum(len(i["chunk_ids"]) == 1 for i in items)
    multi = sum(len(i["chunk_ids"]) > 1 for i in items)
    print(f"3. Questions answered by one product: {single}, by several: {multi}, by none: {len(items) - single - multi}")
    for i in items[:3]:
        print(f"   - {i['question']}  ->  {i['chunk_ids']}")
    if "--no-langsmith" in args:
        print("4. Skipped LangSmith (--no-langsmith)")
    else:
        ds = upload(items)
        print(f"4. Saved {len(items)} examples in LangSmith dataset {DATASET} (id {ds.id})")
