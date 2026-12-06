# Chapter 00: Start the two databases: Postgres with fake warehouse stock, and an empty Qdrant

**What it tests:** data setup. Every later chapter reads from or writes to these two databases.

**Video:** [lesson-video.mp4](lesson-video.mp4)

## Inputs (what you need before you run it)

- Docker Desktop, running
- `uv` installed (it sets up Python for each chapter)
- Nothing else. All the data is in this folder.

## Outputs (what you get when you run it)

- **Postgres** running on `localhost:5433` (user `langgraph_user`, password `langgraph_password`) with two databases:
  - `tools_database`
    - table `warehouses.inventory`: fake stock for the course's 1,000 real products across 6 warehouses (Berlin, Munich, Hamburg, Paris, Lyon, Marseille), 4,450 rows in total
    - table `shopping_carts.shopping_cart_items`: 2 demo rows for user `123`, cart `456`
  - `langgraph_db`: empty. A later chapter saves conversations here so a paused conversation can be resumed.
- **Qdrant** running on `localhost:6333`, with no collections yet. The next chapters fill it. You can see it in the browser at http://localhost:6333/dashboard
- `check_databases.py` prints the stock per warehouse, the demo cart rows and the Qdrant collections. That is your proof it worked.

## How to run

Open a terminal in this folder, then:

```
uv sync                              # first time only: sets up this chapter's Python environment
docker compose up -d                 # starts Postgres and Qdrant
uv run python check_databases.py     # shows what is inside
```

To start over with fresh data (this also deletes anything you loaded into Qdrant): `docker compose down -v`, then `docker compose up -d`.

## Steps

1. Docker starts Postgres 16 and Qdrant.
2. On first start, Postgres runs `00_create_databases.sql`, which creates `tools_database`.
3. Then it runs `load_tools_db.sh`, which loads `01_inventory.sql` (warehouse stock) and `02_shopping_cart.sql` (cart table plus 2 demo rows).
4. `check_databases.py` connects to both databases and prints what is inside.

## Files in this folder

| File | What it does |
|---|---|
| `docker-compose.yml` | Starts Postgres (port 5433) and Qdrant (port 6333) |
| `00_create_databases.sql` | Creates the `tools_database` database |
| `load_tools_db.sh` | Loads the two seed files into `tools_database` |
| `01_inventory.sql` | Creates `warehouses.inventory` and fills it with fake stock |
| `02_shopping_cart.sql` | Creates the cart table and adds 2 demo rows |
| `sql/warehouse_management.sql` | The inventory table design (columns and rules) |
| `sql/shopping_cart_table.sql` | The cart table design |
| `generate_inventory.py` | Rebuilds `01_inventory.sql` from the 1,000 products in `../data` (same rules as the bootcamp, fixed seed). Optional. |
| `check_databases.py` | Prints what is in both databases |
| `pyproject.toml` | The Python packages this chapter needs (`uv sync` installs them) |
| `uv.lock` | The exact package versions, so everyone gets the same setup |

## Changes from the original (`scripts/fake_db`, `scripts/sql`)

- `docker-compose.yml` also starts Qdrant, keeps the data in Docker volumes, and is named `course` so later chapters can connect to it.
- The `sql/` folder sits inside this folder, so the paths in `docker-compose.yml` and `generate_inventory.py` point to `./sql`.
- `check_databases.py` is new.
- The stock is made the bootcamp's way (week 5 notebook 04): each product has a 75% chance to be stocked in each warehouse, 1 to 100 units. The product IDs are the course's real 1,000 products, read from `../data` instead of Qdrant, and a fixed seed gives everyone the same numbers.
- The 2 demo cart rows are real products from the catalog.
