# Chapter 32: Make stock for every product in six warehouses, and write it to Postgres

**What it tests:** Synthetic data for an agent's tools: for each of 6 warehouses, each product is in stock with 75% chance, with 0-100 units; the rows are bulk-inserted into `warehouses.inventory`.

## Inputs

- Chapter 00's Postgres running (localhost:5433).
- Qdrant running (chapter 00) with chapter 12's hybrid collection. Skipped chapter 12? `uv run python catch_up.py` (no OpenAI).

## Outputs

- About 4,450 stock rows (1,000 products x 6 warehouses x 75%)
- A fresh `warehouses.inventory` table filled with them

## How to run

```
uv sync
uv run python catch_up.py            # only if you skipped chapter 12
uv run python warehouse_database.py
```

## Files

| File | What it does |
|---|---|
| `warehouse_database.py` | The bootcamp notebook as a script |
| `warehouse_database.ipynb` | The bootcamp's notebook (Week 5, `04-Warehouse-Agent-Database`) |
| `warehouse_management.sql` | The table's definition |

## Changes from the original

- The notebook expects an empty table (it says to run `warehouse_management.sql` first). Chapter 00 already filled it, so the script recreates it first. The stock is random each run; chapter 00's `load_tools_db.sh` restores the course's fixed version (seed 42).
