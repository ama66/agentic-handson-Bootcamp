"""Goal: cut the Amazon Electronics data down to the bootcamp's 1,000 products and their reviews.

Same rules as the bootcamp notebook (explore_amazon_dataset.ipynb), but it reads the big files
line by line, so it runs on any laptop:
  1. keep products first sold in 2022 or later, that have a category and 100+ ratings
  2. pick 1,000 of them at random, with seed 42 (pandas .sample(n=1000, random_state=42))
  3. keep every review of those 1,000 products

Run:  uv run python cut_data.py "C:\\Users\\<you>\\Downloads"
Input:  meta_Electronics.jsonl.gz and Electronics.jsonl.gz in that folder
Output: two files in the course data folder (../data)
"""
import gzip, io, json, re, sys, time
from pathlib import Path
import pandas as pd

SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "Downloads"
OUT = Path(__file__).resolve().parent.parent / "data"
OUT.mkdir(exist_ok=True)
t0 = time.time()

# Step 1: products from 2022-2023, with a category and 100+ ratings
rating_re = re.compile(r'"rating_number": (\d+)')
kept, n = [], 0
with gzip.open(SRC / "meta_Electronics.jsonl.gz", "rt", encoding="utf-8") as fp:
    for line in fp:
        n += 1
        m = rating_re.search(line)
        if not m or int(m.group(1)) < 100:          # df["rating_number"] >= 100
            continue
        data = json.loads(line)
        try:
            if int(data["details"]["Date First Available"][-4:]) < 2022:   # notebook's filter_data
                continue
        except Exception:
            continue                                  # no date: the notebook leaves these out too
        if data["main_category"] is None:             # notebook's filter_category
            continue
        kept.append(json.dumps(data))
        if n % 200000 == 0:
            print(f"   read {n:,} products...", flush=True)
print(f"1. Read {n:,} products. {len(kept):,} are from 2022-2023, with a category and 100+ ratings. ({time.time()-t0:.0f}s)")

# Step 2: pick 1,000 at random, exactly like the notebook
df_ratings_100 = pd.read_json(io.StringIO("\n".join(kept)), lines=True)
df_sample_1000 = df_ratings_100.sample(n=1000, random_state=42)
items_file = OUT / "meta_Electronics_2022_2023_with_category_ratings_100_sample_1000.jsonl"
df_sample_1000.to_json(items_file, orient="records", lines=True)
ids = set(df_sample_1000["parent_asin"])
print(f"2. Picked 1,000 products -> {items_file.name}")

# Step 3: every review of those 1,000 products
key = '"parent_asin": "'
reviews_file = OUT / "Electornics_2022_2023_with_category_ratings_100_sample_1000.jsonl"
n = k = 0
with gzip.open(SRC / "Electronics.jsonl.gz", "rt", encoding="utf-8") as fp, open(reviews_file, "w", encoding="utf-8") as out:
    for line in fp:
        n += 1
        i = line.find(key)
        if i >= 0 and line[i + len(key): line.find('"', i + len(key))] in ids:
            json.dump(json.loads(line), out); out.write("\n"); k += 1
        if n % 5_000_000 == 0:
            print(f"   read {n:,} reviews, kept {k:,}...", flush=True)
print(f"3. Read {n:,} reviews. Kept {k:,} for the 1,000 products -> {reviews_file.name}")
print(f"Done in {time.time()-t0:.0f}s")
