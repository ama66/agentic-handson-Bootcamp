"""Catch-up: builds chapter 12's hybrid collection (all 1,000 products, dense + BM25) from ready-made embeddings. No OpenAI.

Run it if you skipped chapter 12:  uv run python catch_up.py
"""
import hybrid_search as h

if __name__ == "__main__":
    h.create_collection()
    data = h.read_products()
    n = h.load(data, h.ready_embeddings(data))
    print(f"Caught up: {n} products in Qdrant collection {h.COLLECTION}")
