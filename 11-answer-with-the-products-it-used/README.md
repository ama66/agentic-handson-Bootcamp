# Chapter 11: Answer a question and list the products the answer used

**What it tests:** structured outputs inside RAG. The answer comes back as `answer` plus `references` (the ID and a short description of each product used), so an app can show those products next to the answer. Also: asking for 10 products instead of 5 and seeing how many the answer actually uses.

## Inputs

- Qdrant running (chapter 00) with chapter 05's 50 products. Skipped it? `uv run python catch_up.py`
- `OPENAI_API_KEY` in the course `.env`

## Outputs

For the question (default: "Can you suggest me some earphones?"), run twice, with `top_k=5` and `top_k=10`:
- the answer
- the references: product ID and a short description, for each product the answer used
- how many products were found vs how many the answer used

## How to run

```
uv sync
uv run python catch_up.py                          # only if you skipped chapter 05
uv run python rag_with_references.py
uv run python rag_with_references.py "do you have a turntable?"
```

## Files

| File | What it does |
|---|---|
| `rag_with_references.py` | The RAG pipeline, with `RAGGenerationResponse(answer, references)` |
| `structured_outputs_rag.ipynb` | The bootcamp's notebook (Week 2, `02-Structured-Outputs-RAG-Pipeline`) |
| `catch_up.py` | Loads chapter 05's 50 products into Qdrant from ready-made embeddings |
