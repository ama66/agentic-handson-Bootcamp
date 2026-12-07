# Chapter 29: Build three shopping-cart tools on Postgres: add, list, remove

**What it tests:** Tools that change data: `add_to_shopping_cart` (looks up each product's price and image in Qdrant, then inserts or updates rows), `get_shopping_cart` and `remove_from_cart`, on the `shopping_carts.shopping_cart_items` table.

## Inputs

- Chapter 00's Postgres running (localhost:5433). (`tools_database` with the cart table, made by chapter 00)
- Qdrant running (chapter 00) with chapter 12's hybrid collection. Skipped chapter 12? `uv run python catch_up.py` (no OpenAI).

## Outputs

- Two products added to the cart of user `abc`, cart `cde`, then one again (its quantity goes up)
- The cart's rows with price, quantity, image and total
- An item removed (`True`)

## How to run

```
uv sync
uv run python catch_up.py            # only if you skipped chapter 12
uv run python shopping_cart_tools.py
```

## Files

| File | What it does |
|---|---|
| `shopping_cart_tools.py` | The bootcamp notebook as a script |
| `shopping_cart_tools.ipynb` | The bootcamp's notebook (Week 5, `01-Shopping-Cart-Agent-Tools`) |
| `utils/tools.py` | The bootcamp's tools for Week 5: items, reviews, shopping cart and warehouse tools |
| `utils/utils.py` | The bootcamp's helpers |

## Changes from the original

- Postgres port changed from 5432 to the course's 5433.
- Product IDs changed to products in the course's sample (the notebook's `B0B96LV4C5`, `B0BYYLJRHT` are not in it).
- Keys loaded from the course `.env`.
