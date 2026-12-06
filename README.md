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
| 01 | [Get an answer from three AI providers (OpenAI, Google, Groq) with one script](01-call-three-ai-providers/) |
| 02 | [Chat with OpenAI, Google or Groq in a web page you run with Docker](02-chat-page-with-model-picker/) |
| 03 | [Run the chat page and an API as two Docker services, and call the API yourself](03-chat-page-and-api-as-two-services/) |
| ... | More chapters covering the whole bootcamp are being built |

## Set up once

1. Docker Desktop, running.
2. uv: https://docs.astral.sh/uv/ (it installs Python 3.12 for you if needed).
3. A `.env` file in this folder. Copy `.env.example` to `.env` and fill in your keys. `.gitignore` keeps `.env` out of git.

## Terminal on the course page

Double-click **`Start Terminal.bat`** in this folder. It opens the course in your browser at http://127.0.0.1:8765, and every chapter page gets a live terminal on the right, already open in that chapter's folder. Each command on the page has a **▶ Run** button that types it into the terminal for you. Keep the black helper window open while you work; close it to stop.

Prefer your own terminal? `cd` into the chapter folder, run `uv sync` once, then follow the chapter's "Run it" steps.
