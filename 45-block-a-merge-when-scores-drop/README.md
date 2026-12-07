# Chapter 45: Fail a check when the agent's eval score drops below a threshold (CI quality gate)

**What it tests:** A quality gate: run the coordinator eval, wait for LangSmith's averages, and raise an error if the score is under `ACC_THRESHOLD` (0.6). In CI (GitHub Actions), that failure blocks the pull request.

## Inputs

- `OPENAI_API_KEY`, `LANGSMITH_API_KEY` in the course `.env`
- The dataset `coordinator_eval_dataset` (chapter 44)

## Outputs

- `✅ Success: <score>` when the average is at least 0.6, or an `AssertionError: ❌ Failure: <score>`
- The workflow file a repository needs to run this on every pull request

## How to run

```
uv sync
uv run python ci_quality_gate.py
```

## Files

| File | What it does |
|---|---|
| `ci_quality_gate.py` | The bootcamp notebook as a script: evaluate, read the stats, compare with the threshold |
| `ci_quality_gate.ipynb` | The bootcamp's notebook (Week 7, `03-CI-Quality-Gates`) |
| `bootcamp_eval_coordinator_agent.py` | The bootcamp's CI script (it imports the API package; it runs in chapter 47's app: `make run-evals-coordinator-agent`) |
| `.github/workflows/ci.yaml` | The "Eval Quality Gate" job for pull requests to `main` |
| `Makefile.example` | The make targets that run the evals |

## Changes from the original

- Keys loaded from the course `.env`. The CI workflow and the eval script are the bootcamp's; chapter 47 puts them where they run.
