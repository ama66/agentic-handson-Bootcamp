# Chapter 33: Check stock across warehouses, and reserve items in one transaction

**What it tests:** Two warehouse tools: `check_warehouse_availability` (which warehouses can fill an order fully or partly) and `reserve_warehouse_items` (locks the rows with `SELECT ... FOR UPDATE` and reserves all items, or none).

## Inputs

- Chapter 00's Postgres running (localhost:5433). (`warehouses.inventory`, from chapter 00 or 32)

## Outputs

- An availability report: warehouses that can fill the order completely, partly, and items unavailable
- A reservation result: `success`, reserved items per warehouse, failed items

## How to run

```
uv sync
uv run python warehouse_tools.py
```

## Files

| File | What it does |
|---|---|
| `warehouse_tools.py` | The bootcamp notebook as a script |
| `warehouse_tools.ipynb` | The bootcamp's notebook (Week 5, `05-Warehouse-Agent-Tools`) |

## Changes from the original

- Product IDs in the examples changed to products in the course's 1,000-product sample (the originals are not in it).
- `instructor` pinned to 1.14.5; keys loaded from the course `.env`.
