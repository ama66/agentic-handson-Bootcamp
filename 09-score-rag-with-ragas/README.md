# Chapter 09: Score the RAG pipeline on the test questions with RAGAS

**What it tests:** evaluating RAG with four RAGAS metrics, run by LangSmith over every question in `rag-evaluation-dataset`:

| Metric | Question it answers | Judge |
|---|---|---|
| Context precision (ID based) | Of the 5 products we found, how many were right? | IDs only |
| Context recall (ID based) | Of the right products, how many did we find? | IDs only |
| Faithfulness | Is every claim in the answer backed by the products found? | `gpt-5.4-mini` |
| Response relevancy | Does the answer address the question? | `gpt-5.4-mini` + embeddings |

## Inputs (what you need before you run it)

- Qdrant running (chapter 00) with chapter 05's 50 products. Skipped it? `uv run python catch_up.py`
- The LangSmith dataset `rag-evaluation-dataset` from chapter 08. Skipped it? `uv run python make_eval_set.py --ready` (uploads the ready-made questions, no OpenAI)
- In the course `.env`: `OPENAI_API_KEY`, `LANGSMITH_API_KEY`

## Outputs (what you get when you run it)

- In LangSmith → Datasets & Experiments → `rag-evaluation-dataset`: a new experiment `retriever-…` with the four scores for every question, their averages, and a trace of each pipeline run.
- With `--local N`: the scores printed in the terminal for the first N questions, and their averages (no LangSmith needed).

## How to run

```
uv sync
uv run python catch_up.py                 # only if you skipped chapter 05
uv run python make_eval_set.py --ready    # only if you skipped chapter 08
uv run python score_rag.py --local 5      # quick look, scores in the terminal
uv run python score_rag.py                # the full run, results in LangSmith
```

## What the numbers mean

Precision is 0.20 for single-product questions: the pipeline always returns 5 products and only 1 is the reference. Recall at 1.00 means the right product was always among the 5. That's the trade-off later chapters work on (hybrid search, reranking).

## Files

| File | What it does |
|---|---|
| `score_rag.py` | The four RAGAS evaluators and the LangSmith run (plus `--local`) |
| `rag_pipeline.py` | The pipeline being scored: chapter 07's traced RAG code |
| `rag_evals.ipynb` | The bootcamp's notebook (Week 1, `05-RAG-Evals`): each metric tried on one question |
| `bootcamp_eval_retriever.py` | The bootcamp's original script (`apps/api/evals/eval_retriever.py`), for comparison. It imports from the API package, so run `score_rag.py` instead. |
| `make_eval_set.py`, `ready/eval_questions.json` | Chapter 08's script and questions, for the catch-up |
| `catch_up.py` | Loads chapter 05's 50 products into Qdrant |

## Changes from the original

- The RAGAS judge clients are made fresh for each score. With current package versions, reusing them fails with `Event loop is closed`, because each sync RAGAS call runs in its own event loop.
- `--local N` added, to see scores without LangSmith.
