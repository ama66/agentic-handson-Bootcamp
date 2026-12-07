"""Chapter 25: attach human feedback (a score, a comment, or both) to a trace in LangSmith.

  uv run python human_feedback.py                 # makes a small traced run first, then adds feedback to it
  uv run python human_feedback.py <run id>        # adds feedback to one of your own traces

The calls are the bootcamp notebook's (human_feedback.ipynb). The notebook uses the instructor's own run ID,
which only exists in his LangSmith account, so this script makes a run of yours first.
"""
import sys
from pathlib import Path

from dotenv import load_dotenv
from langsmith import Client, traceable, get_current_run_tree

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
client = Client()


# 0. Something to give feedback on: a tiny traced function (in the app, this is the agent's answer)
@traceable(name="answer_question")
def answer_question(question):
    run_id = get_current_run_tree().id
    return {"answer": f"You asked: {question}", "run_id": str(run_id)}


if __name__ == "__main__":
    if len(sys.argv) > 1:
        RUN_ID = sys.argv[1]
        print("1. Using your run:", RUN_ID)
    else:
        RUN_ID = answer_question("Do you have a waterproof speaker?")["run_id"]
        client.flush()  # make sure the run reaches LangSmith before feedback points at it
        print("1. Made a traced run:", RUN_ID)

    # 2. A score only: 0 = thumbs down, 1 = thumbs up
    client.create_feedback(run_id=RUN_ID, key="feedback", score=0, feedback_source_type="api")
    print("2. Added feedback 'feedback' with score 0 (thumbs down)")

    # 3. Free text only
    client.create_feedback(run_id=RUN_ID, key="comment", value="This is a long form free text feedback", feedback_source_type="api")
    print("3. Added feedback 'comment' with a text value")

    # 4. Both: a score and a comment
    client.create_feedback(run_id=RUN_ID, key="comments_with_score", value="This is a long form free text feedback", score=1, feedback_source_type="api")
    print("4. Added feedback 'comments_with_score' with score 1 and a text value")
    print("\nOpen LangSmith → your project → the 'answer_question' run → Feedback")
