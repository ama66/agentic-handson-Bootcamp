# Chapter 10: Get answers back as Python objects with the fields you choose (Instructor)

**What it tests:** structured outputs. Instead of free text, you describe the answer as a Pydantic class and Instructor makes the model fill it, so your code gets `answer.answer`, `answer.reasoning` and so on.

## Inputs

- `OPENAI_API_KEY` in the course `.env`
- For step 4 only: Qdrant running (chapter 00) with chapter 05's 50 products. Skipped it? `uv run python catch_up.py`. Or skip step 4 with `--no-rag`.

## Outputs

1. A plain reply: free text
2. The same question through Instructor: an `Answer` object, plus the token counts from the raw reply
3. With `AnswerWithReasoning`: two fields filled, `answer` and `reasoning`
4. The RAG pipeline with the answer as a `RAGGenerationResponse` object

## How to run

```
uv sync
uv run python catch_up.py              # only if you skipped chapter 05
uv run python structured_outputs.py
```

## Files

| File | What it does |
|---|---|
| `structured_outputs.py` | The four steps |
| `structured_outputs_intro.ipynb` | The bootcamp's notebook (Week 2, `01-Structured-Outputs-Intro`) |
| `catch_up.py` | Loads chapter 05's 50 products into Qdrant from ready-made embeddings |
