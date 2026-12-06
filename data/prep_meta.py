"""Step 1: pick the bootcamp's 1,000 products (same rules as notebooks/week_1/01-explore-amazon-dataset.ipynb)."""
import gzip, io, json, re, sys, time
import pandas as pd
SRC, OUT = sys.argv[1], sys.argv[2]
rn_re = re.compile(r'"rating_number": (\d+)')
t0 = time.time(); kept = []; n = 0
with gzip.open(f"{SRC}/meta_Electronics.jsonl.gz", "rt") as fp:
    for line in fp:
        n += 1
        m = rn_re.search(line)
        if not m or int(m.group(1)) < 100:        # df["rating_number"] >= 100
            continue
        data = json.loads(line)
        try:
            if int(data['details']['Date First Available'][-4:]) < 2022:   # filter_data
                continue
        except Exception:
            continue                                # notebook puts these in the "no_date" file
        if data['main_category'] is None:           # filter_category
            continue
        kept.append(json.dumps(data))
print(f"{n:,} products read, {len(kept):,} from 2022-2023 with a category and 100+ ratings ({time.time()-t0:.0f}s)")
df_ratings_100 = pd.read_json(io.StringIO("\n".join(kept)), lines=True)
df_sample_1000 = df_ratings_100.sample(n=1000, random_state=42)
df_sample_1000.to_json(f"{OUT}/meta_Electronics_2022_2023_with_category_ratings_100_sample_1000.jsonl", orient='records', lines=True)
with open(f"{OUT}/sample_ids.txt", "w") as f:
    f.write("\n".join(f'"parent_asin": "{a}"' for a in df_sample_1000['parent_asin']))
print("saved 1,000 products")
