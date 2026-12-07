# Chapter 14: Move the RAG prompt out of the code, into a file and into LangSmith

**What it tests:** prompt management. The same prompt four ways: an f-string in the code, a Jinja template, a YAML file with a name and version, and LangSmith's prompt registry, where each edit is a new version and the code pulls the latest.

## Inputs

- Nothing for steps 1-3
- For step 4: `LANGSMITH_API_KEY` in the course `.env`

## Outputs

1. The prompt built by an f-string
2. The prompt built from a Jinja template (`{{ question }}` blanks)
3. The prompt loaded from `prompts/retrieval_generation.yaml` and filled
4. The same prompt pushed to LangSmith as `retrieval-generation` (Prompts page in LangSmith), pulled back, and filled

## How to run

```
uv sync
uv run python prompt_versions.py
```

Then open LangSmith → Prompts → `retrieval-generation`. Edit it there, run step 4 again (`--no-langsmith` skips it), and the code gets your new version.

## Files

| File | What it does |
|---|---|
| `prompt_versions.py` | The four steps |
| `prompts/retrieval_generation.yaml` | The RAG prompt as a file: name, version, author, and the template |
| `prompt_versioning.ipynb` | The bootcamp's notebook (Week 2, `05-Prompt-Versioning`) |

## Changes from the original

- The notebook pulls `retrieval-generation` from LangSmith but never creates it. `prompt_versions.py` pushes the YAML prompt first (as a mustache template, which uses the same `{{ }}` blanks as Jinja).
- Steps 1 and 2 use a shortened prompt so the output fits on screen.
