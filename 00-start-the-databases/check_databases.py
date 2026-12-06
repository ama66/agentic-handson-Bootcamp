"""Goal: confirm both databases are up and Postgres has the fake data loaded.

Run:  uv run python check_databases.py
"""
import psycopg2
from qdrant_client import QdrantClient

conn = psycopg2.connect(host="localhost", port=5433, user="langgraph_user", password="langgraph_password", dbname="tools_database")
with conn.cursor() as cur:
    cur.execute("SELECT warehouse_name, COUNT(*), SUM(total_quantity) FROM warehouses.inventory GROUP BY warehouse_name ORDER BY warehouse_name")
    print("Postgres tools_database > warehouses.inventory")
    for name, products, units in cur.fetchall():
        print(f"   {name:<30} {products} products, {units} units in stock")

    cur.execute("SELECT user_id, shopping_cart_id, product_id, quantity, price FROM shopping_carts.shopping_cart_items")
    print("Postgres tools_database > shopping_carts.shopping_cart_items")
    for row in cur.fetchall():
        print("   ", row)
conn.close()

conn = psycopg2.connect(host="localhost", port=5433, user="langgraph_user", password="langgraph_password", dbname="langgraph_db")
print("Postgres langgraph_db: reachable (empty until a later chapter saves the first conversation)")
conn.close()

collections = QdrantClient(url="http://localhost:6333").get_collections().collections
print("Qdrant collections:", [c.name for c in collections] or "none yet (the next chapters create them)")
