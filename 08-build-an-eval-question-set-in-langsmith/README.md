# Chapter 08: Turn the products into a set of test questions, and save it in LangSmith

**What it tests:** building an evaluation dataset. A model reads all 50 products and writes questions a shopper might ask, each with the product IDs that answer it (the "reference"). The questions go into LangSmith as the dataset `rag-evaluation-dataset`, which chapter 09 scores the RAG pipeline against.

## Inputs (what you need before you run it)

- Qdrant running (chapter 00) with chapter 05's 50 products. Skipped chapter 05? `uv run python catch_up.py` (no OpenAI).
- In the course `.env`: `OPENAI_API_KEY` and `LANGSMITH_API_KEY`
- No OpenAI key? `--ready` uploads the ready-made questions in `ready/eval_questions.json`.

## Outputs (what you get when you run it)

- `eval_questions.json`: about 30 questions (the model often writes more), each with `question`, `chunk_ids` (the products that answer it), `answer_example` and `reasoning`. Some need one product, some several, and about 5 can't be answered from the products at all.
- In LangSmith → Datasets & Experiments: `rag-evaluation-dataset`, one example per question. Input: `question`. Output: `groumd_truth` (the example answer, spelled as in the bootcamp), `reference_context_ids`, `reference_descriptions`.

## How to run

```
uv sync
uv run python catch_up.py            # only if you skipped chapter 05
uv run python make_eval_set.py
```

Then open https://smith.langchain.com → Datasets & Experiments → `rag-evaluation-dataset`.
Running it again replaces the dataset.

## Files

| File | What it does |
|---|---|
| `make_eval_set.py` | Reads the products, asks `gpt-5.4-mini` for questions, checks the IDs, uploads to LangSmith |
| `evaluation_dataset.ipynb` | The bootcamp's notebook (Week 1, `04-evaluation-dataset`), the same steps cell by cell |
| `ready/eval_questions.json` | 41 questions from a real run, for `--ready` and for chapter 09's catch-up |
| `catch_up.py` | Loads chapter 05's 50 products into Qdrant from ready-made embeddings |

## Changes from the original

- One script instead of a notebook (the notebook is kept).
- The model sometimes lists a product ID that isn't in Qdrant (in our run: `B09YHG2Z7G`). The notebook would crash on it when looking up its description; the script drops those IDs and says so.
- Accepts the model's answer as a list or as `{"items": [...]}`.
- Running it again deletes and remakes the dataset (the notebook fails if it already exists).
