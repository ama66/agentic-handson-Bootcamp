"""Chapter 09: score the RAG pipeline on the test questions with four RAGAS metrics.

  uv run python score_rag.py           # every question in LangSmith's rag-evaluation-dataset; results in LangSmith
  uv run python score_rag.py --local 5 # first 5 ready-made questions, scores printed here (no LangSmith needed)

This is the bootcamp's apps/api/evals/eval_retriever.py (kept as bootcamp_eval_retriever.py),
with a local mode added.
"""
import json, logging, os, sys
from pathlib import Path

from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
load_dotenv(HERE.parent / ".env")

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langsmith import Client
from qdrant_client import QdrantClient
from ragas.dataset_schema import SingleTurnSample
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import Faithfulness, IDBasedContextPrecision, IDBasedContextRecall, ResponseRelevancy

from rag_pipeline import rag_pipeline

# Hide harmless "Event loop is closed" messages that RAGAS clients print when they are cleaned up
logging.getLogger("asyncio").setLevel(logging.CRITICAL)

qdrant_client = QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))

# The judge: RAGAS asks gpt-5.4-mini (and embeddings) to grade the answers.
# A fresh client for each score: each sync RAGAS call runs in its own event loop,
# and a client left over from a closed loop fails with "Event loop is closed".
def ragas_llm():
    return LangchainLLMWrapper(ChatOpenAI(model="gpt-5.4-mini"))


def ragas_embeddings():
    return LangchainEmbeddingsWrapper(OpenAIEmbeddings(model="text-embedding-3-small"))


# 1. Context precision: of the products we found, how many were the right ones? (IDs only, no model)
def ragas_context_precision_id_based(run, example):
    sample = SingleTurnSample(retrieved_context_ids=run.outputs["retrieved_context_ids"],
                              reference_context_ids=example.outputs["reference_context_ids"])
    return IDBasedContextPrecision().single_turn_score(sample)


# 2. Context recall: of the right products, how many did we find? (IDs only, no model)
def ragas_context_recall_id_based(run, example):
    sample = SingleTurnSample(retrieved_context_ids=run.outputs["retrieved_context_ids"],
                              reference_context_ids=example.outputs["reference_context_ids"])
    return IDBasedContextRecall().single_turn_score(sample)


# 3. Faithfulness: is every claim in the answer backed by the products found? (model judge)
def ragas_faithfulness(run, example):
    sample = SingleTurnSample(user_input=run.outputs["question"], response=run.outputs["answer"],
                              retrieved_contexts=run.outputs["retrieved_context"])
    return Faithfulness(llm=ragas_llm()).single_turn_score(sample)


# 4. Response relevancy: does the answer address the question? (model judge + embeddings)
def ragas_relevancy(run, example):
    sample = SingleTurnSample(user_input=run.outputs["question"], response=run.outputs["answer"],
                              retrieved_contexts=run.outputs["retrieved_context"])
    return ResponseRelevancy(llm=ragas_llm(), embeddings=ragas_embeddings()).single_turn_score(sample)


EVALUATORS = [ragas_context_precision_id_based, ragas_context_recall_id_based, ragas_faithfulness, ragas_relevancy]


def run_in_langsmith():
    # LangSmith runs the pipeline on every question in the dataset, then each evaluator on each result
    return Client().evaluate(
        lambda x: rag_pipeline(x["question"], qdrant_client),
        data="rag-evaluation-dataset",
        evaluators=EVALUATORS,
        experiment_prefix="retriever",
    )


def run_locally(n):
    # Same evaluators, on the ready-made questions, without LangSmith
    class Box:  # LangSmith hands evaluators objects with .outputs; this does the same
        def __init__(self, outputs): self.outputs = outputs
    items = [i for i in json.loads((HERE / "ready" / "eval_questions.json").read_text()) if i["chunk_ids"]][:n]
    totals = {f.__name__: [] for f in EVALUATORS}
    for k, item in enumerate(items, 1):
        run = Box(rag_pipeline(item["question"], qdrant_client))
        example = Box({"reference_context_ids": item["chunk_ids"]})
        scores = {f.__name__: f(run, example) for f in EVALUATORS}
        for name, v in scores.items(): totals[name].append(v)
        print(f"{k}. {item['question'][:60]}")
        print("   " + "  ".join(f"{name.replace('ragas_', '').replace('_id_based', '')}={v:.2f}" for name, v in scores.items()))
    print("\nAverage over", len(items), "questions:")
    for name, vals in totals.items():
        print(f"   {name.replace('ragas_', ''):28s} {sum(vals) / len(vals):.2f}")


if __name__ == "__main__":
    if "--local" in sys.argv:
        i = sys.argv.index("--local")
        run_locally(int(sys.argv[i + 1]) if len(sys.argv) > i + 1 else 5)
    else:
        results = run_in_langsmith()
        print("Done. Open LangSmith → Datasets & Experiments → rag-evaluation-dataset → the newest 'retriever-...' experiment")
