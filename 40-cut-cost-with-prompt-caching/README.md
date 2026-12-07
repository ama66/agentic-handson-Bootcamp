# Chapter 40: Order prompts so OpenAI caches their shared start, and see the savings

**What it tests:** Prompt caching: OpenAI reuses (caches) a prompt's beginning when it matches an earlier one and is over 1,024 tokens. Put shared text first and the varying part last; keep the response schema the same.

## Inputs

- `OPENAI_API_KEY` in the course `.env`

## Outputs

- Five experiments, each with input, output, cached and non-cached tokens and their cost
- Cache hits (e.g. 1,536 cached tokens) only when the shared text comes first

## How to run

```
uv sync
uv run python prompt_caching.py
```

## Files

| File | What it does |
|---|---|
| `prompt_caching.py` | The bootcamp notebook as a script |
| `prompt_caching.ipynb` | The bootcamp's notebook (Week 6, `05-Prompt-Caching`) |

## Changes from the original

- The story text is a stand-in of similar length (the instructor's ran off-screen), so cache numbers are close to, not equal to, the video's.
