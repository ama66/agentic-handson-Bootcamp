# Chapter 25: Attach a thumbs up or down, and a comment, to a trace in LangSmith

**What it tests:** Human feedback: `client.create_feedback(run_id, key, score, value)` attaches a score, a comment, or both to one run in LangSmith, where you can filter and chart runs by it.

## Inputs

- `LANGSMITH_API_KEY` in the course `.env`

## Outputs

- A small traced run `answer_question` in your LangSmith project
- Three feedback entries on it: `feedback` (score 0), `comment` (text), `comments_with_score` (score 1 + text)

## How to run

```
uv sync
uv run python human_feedback.py
uv run python human_feedback.py <a run id of yours>   # or feedback on one of your own traces
```

## Files

| File | What it does |
|---|---|
| `human_feedback.py` | Makes a traced run (or takes yours), then adds the three kinds of feedback |
| `human_feedback.ipynb` | The bootcamp's notebook (Week 4, `03-Human-Feedback`) |

## Changes from the original

- The notebook uses the instructor's own run ID, which only exists in his LangSmith account. The script makes a run of yours first, or takes one you pass.
