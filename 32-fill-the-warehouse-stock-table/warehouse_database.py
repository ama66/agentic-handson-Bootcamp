"""Chapter 32: make fake stock for every product in six warehouses, and write it to Postgres.

The bootcamp notebook (warehouse_database.ipynb) as a script: the same cells, in the same order.
Run:  uv run python warehouse_database.py
"""
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent.parent / ".env")


# ======================================================================
# Warehouse Agent – Database
# ======================================================================
print("\n=== Warehouse Agent – Database ===")

# ======================================================================
# Import Dependencies
# ======================================================================
print("\n=== Import Dependencies ===")

from qdrant_client import QdrantClient
import numpy as np
import random
import psycopg2
from psycopg2.extras import RealDictCursor, execute_batch

# ======================================================================
# Fictional Warehouses
# ======================================================================
print("\n=== Fictional Warehouses ===")

warehouses = [
    {
        "warehouse_id": "DE-BER-01",
        "warehouse_location": "Berlin, Germany",
        "warehouse_name": "Berlin Distribution Center"
    },
    {
        "warehouse_id": "DE-MUN-01",
        "warehouse_location": "Munich, Germany",
        "warehouse_name": "Munich Logistics Hub"
    },
    {
        "warehouse_id": "DE-HAM-01",
        "warehouse_location": "Hamburg, Germany",
        "warehouse_name": "Hamburg North Warehouse"
    },
    {
        "warehouse_id": "FR-PAR-01",
        "warehouse_location": "Paris, France",
        "warehouse_name": "Paris Central Depot"
    },
    {
        "warehouse_id": "FR-LYO-01",
        "warehouse_location": "Lyon, France",
        "warehouse_name": "Lyon Regional Warehouse"
    },
    {
        "warehouse_id": "FR-MAR-01",
        "warehouse_location": "Marseille, France",
        "warehouse_name": "Marseille Mediterranean Hub"
    }
]

# ======================================================================
# Simulate Stock Availability for each of the warehouse
# ======================================================================
print("\n=== Simulate Stock Availability for each of the warehouse ===")

# ======================================================================
# Retrieve all item IDs from Amazon items Qdrant Collection
# ======================================================================
print("\n=== Retrieve all item IDs from Amazon items Qdrant Collection ===")

qdrant_client = QdrantClient(url="http://localhost:6333")

dummy_vector = np.zeros(1536).tolist()

payload = qdrant_client.query_points(
    collection_name="Amazon-items-collection-01-hybrid-search",
    query=dummy_vector,
    using="text-embedding-3-small",
    limit=1000,
    with_payload=["parent_asin"],
    with_vectors=False
)

print(payload.points)

parent_asin_list = [point.payload["parent_asin"] for point in payload.points]

print(parent_asin_list)

print(len(parent_asin_list))

# ======================================================================
# Generate Synthetic availability for all items in Qdrant
# ======================================================================
print("\n=== Generate Synthetic availability for all items in Qdrant ===")

def generate_inventory_data(warehouses, product_ids, availability_rate=0.75):

    inventory_records = []

    for warehouse in warehouses:
        for product_id in product_ids:
            # 75% chance the product is available in this warehouse
            if random.random() < availability_rate:
                total_quantity = random.randint(0, 100)

                # Only add to inventory if quantity > 0
                if total_quantity > 0:
                    inventory_records.append({
                        "warehouse_id": warehouse["warehouse_id"],
                        "warehouse_location": warehouse["warehouse_location"],
                        "warehouse_name": warehouse["warehouse_name"],
                        "product_id": product_id,
                        "total_quantity": total_quantity,
                        "reserved_quantity": 0  # Starting with no reservations
                    })

    return inventory_records

inventory_data = generate_inventory_data(warehouses, parent_asin_list, availability_rate=0.75)

print(inventory_data)

print(1000*0.75*6)

print(len(inventory_data))

# ======================================================================
# Write syntehetic data to Postgres
# ======================================================================
print("\n=== Write syntehetic data to Postgres ===")

# Added for the course: the notebook expects a fresh, empty table (it says: first run
# scripts/sql/warehouse_management.sql). Chapter 00 already filled it, so make it fresh again here.
def recreate_inventory_table():
    conn = psycopg2.connect(host="localhost", port=5433, database="tools_database", user="langgraph_user", password="langgraph_password")
    with conn, conn.cursor() as cur:
        cur.execute("DROP TABLE IF EXISTS warehouses.inventory CASCADE;")
        cur.execute(open(Path(__file__).resolve().parent / "warehouse_management.sql").read())
    conn.close()
    print("Recreated an empty warehouses.inventory table")

recreate_inventory_table()

def insert_inventory_to_db(inventory_records):

    conn = None
    cursor = None
    try:
        # Connect to the database
        conn = psycopg2.connect(
            host="localhost",
            port=5433,
            database="tools_database",
            user="langgraph_user",
            password="langgraph_password"
        )
        conn.autocommit = True

        with conn.cursor(cursor_factory=RealDictCursor) as cursor:

            # Prepare the INSERT query
            insert_query = """
            INSERT INTO warehouses.inventory
            (warehouse_id, warehouse_location, warehouse_name, product_id, total_quantity, reserved_quantity)
            VALUES (%(warehouse_id)s, %(warehouse_location)s, %(warehouse_name)s, %(product_id)s, %(total_quantity)s, %(reserved_quantity)s)
            """

            # Use execute_batch for better performance with many inserts
            execute_batch(cursor, insert_query, inventory_records, page_size=100)

            # Commit the transaction
            conn.commit()

            print(f"Successfully inserted {len(inventory_records)} records into warehouses.inventory")

            # Close cursor and connection
            cursor.close()
            conn.close()

    except psycopg2.Error as e:
        print(f"Database error: {e}")
        if conn:
            conn.rollback()
    except Exception as e:
        print(f"Error: {e}")
    finally:
        if cursor:
            cursor.close()
        if conn:
            conn.close()

print(insert_inventory_to_db(inventory_data))
