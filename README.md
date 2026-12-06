# Agentic Bootcamp Coding Gym

Hands-on practice for the End-to-End AI Engineering Bootcamp. One goal per chapter.

Each chapter folder has:

- **The goal** (the chapter title): what you will have when the code finishes
- **Inputs**: what you need before you run it
- **Outputs**: what you get after you run it
- **The code**, and its own Python environment (`uv sync` in the folder)
- **A short video**, plus the slides (`slides.pdf`) and the narration as text (`transcript.txt`)
- **A catch-up step**: if you skipped earlier chapters, one command loads everything they would have produced. You don't have to run the earlier code.

No theory. You run the code and see the result.

## Chapters

| # | Goal |
|---|---|
| 00 | [Start the two databases: Postgres with fake warehouse stock, and an empty Qdrant](00-start-the-databases/) |
| ... | More chapters covering the whole bootcamp are being prepared |

## Set up once

1. Docker Desktop, running.
2. uv: https://docs.astral.sh/uv/ (it installs Python 3.12 for you if needed).
3. A `.env` file in this folder. Copy `.env.example` to `.env` and fill in your keys. `.gitignore` keeps `.env` out of git.

To open a chapter: open a terminal, `cd` into the chapter folder, run `uv sync` once, then follow the chapter's "Run it" steps.
