# Chapter 44: Score the coordinator's routing decisions on a test set in LangSmith

**What it tests:** Evaluating an agent's decisions: 12 questions with the expected first step (which agent, or answer directly); uploaded as the LangSmith dataset `coordinator_eval_dataset`; `client.evaluate` runs the coordinator on each and scores it.

## Inputs

- `OPENAI_API_KEY`, `LANGSMITH_API_KEY` in the course `.env`

## Outputs

- The LangSmith dataset `coordinator_eval_dataset` (12 examples)
- An experiment `coordinator-eval-dataset-...` with a score per question and the average

## How to run

```
uv sync
uv run python coordinator_evaluation.py
```

## Files

| File | What it does |
|---|---|
| `coordinator_evaluation.py` | The bootcamp notebook as a script: the coordinator, the dataset, the upload and the evaluation |
| `coordinator_evaluation.ipynb` | The bootcamp's notebook (Week 7, `02-Coordinator-Evaluation`) |

## Changes from the original

- Running it twice fails at `create_dataset` (it already exists): delete the dataset in LangSmith first, or skip that cell.
- Keys loaded from the course `.env`.
