"""Catch-up: creates the tables LangGraph uses to save conversations, in chapter 00's Postgres (langgraph_db).

Chapter 23 does this with checkpointer.setup(). Run it if you skipped chapter 23:  uv run python catch_up_memory.py
Running it again does no harm.
"""
from langgraph.checkpoint.postgres import PostgresSaver

if __name__ == "__main__":
    with PostgresSaver.from_conn_string("postgresql://langgraph_user:langgraph_password@localhost:5433/langgraph_db") as checkpointer:
        checkpointer.setup()
    print("Caught up: the checkpoint tables are in langgraph_db")
