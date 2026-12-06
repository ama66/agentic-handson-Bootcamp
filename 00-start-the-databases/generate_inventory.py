"""Makes 01_inventory.sql: fake warehouse stock for the course's 1,000 real products.

Same rules as the bootcamp notebook week_5/04-Warehouse-Agent-Database.ipynb:
6 warehouses, each product has a 75% chance to be stocked in each warehouse,
with a random amount from 1 to 100. A fixed seed (42) gives everyone the same numbers.
The bootcamp read the product IDs from Qdrant; here they come from the data file,
so this chapter does not need Qdrant to be loaded first.

Run:  uv run python generate_inventory.py
"""
import json
import pathlib
import random

random.seed(42)
HERE = pathlib.Path(__file__).parent
DATA = HERE.parent / "data" / "meta_Electronics_2022_2023_with_category_ratings_100_sample_1000.jsonl"

# Copied from the bootcamp notebook (same order)
warehouses = [
    {"warehouse_id": "DE-BER-01", "warehouse_location": "Berlin, Germany", "warehouse_name": "Berlin Distribution Center"},
    {"warehouse_id": "DE-MUN-01", "warehouse_location": "Munich, Germany", "warehouse_name": "Munich Logistics Hub"},
    {"warehouse_id": "DE-HAM-01", "warehouse_location": "Hamburg, Germany", "warehouse_name": "Hamburg North Warehouse"},
    {"warehouse_id": "FR-PAR-01", "warehouse_location": "Paris, France", "warehouse_name": "Paris Central Depot"},
    {"warehouse_id": "FR-LYO-01", "warehouse_location": "Lyon, France", "warehouse_name": "Lyon Regional Warehouse"},
    {"warehouse_id": "FR-MAR-01", "warehouse_location": "Marseille, France", "warehouse_name": "Marseille Mediterranean Hub"},
]


def generate_inventory_data(warehouses, product_ids, availability_rate=0.75):
    """Copied from the bootcamp notebook."""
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
                        "reserved_quantity": 0,
                    })
    return inventory_records


product_ids = [json.loads(line)["parent_asin"] for line in DATA.open()]
rows = generate_inventory_data(warehouses, product_ids, availability_rate=0.75)

ddl = (HERE / "sql" / "warehouse_management.sql").read_text()
with open(HERE / "01_inventory.sql", "w") as f:
    f.write("-- Fake warehouse stock for the course's 1,000 products. Made by generate_inventory.py\n")
    f.write("DROP TABLE IF EXISTS warehouses.inventory CASCADE;\n")
    f.write(ddl + "\n\n")
    f.write("INSERT INTO warehouses.inventory\n    (warehouse_id, warehouse_location, warehouse_name, product_id, total_quantity, reserved_quantity)\nVALUES\n")
    f.write(",\n".join(
        f"    ('{r['warehouse_id']}', '{r['warehouse_location']}', '{r['warehouse_name']}', '{r['product_id']}', {r['total_quantity']}, {r['reserved_quantity']})"
        for r in rows))
    f.write(";\n")
print(f"{len(product_ids)} products, {len(rows)} stock rows -> 01_inventory.sql")
