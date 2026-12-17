"""
Link 1, step 1: who bought which product, and when.

Streams transactions_train.csv and keeps purchases in the churn model's
26-week observation window (2020-02-23 .. 2020-08-22), the same window
build_datasets.py uses. Nothing from the label window is kept, so the new
features cannot leak the answer.

Output: final_data/link1/purchases.parquet
    cust  int32   row number in final_data/tabular_customer_churn.csv
    art   int64   article_id
    day   int16   days since 2020-02-23 (0 .. 181)
"""
import os, time
import numpy as np, pandas as pd
import pyarrow as pa, pyarrow.csv as pacsv, pyarrow.compute as pc

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "final_data", "link1"); os.makedirs(OUT, exist_ok=True)
OBS_START, CUTOFF = "2020-02-23", "2020-08-23"

t0 = time.time()
churn = pd.read_csv(os.path.join(ROOT, "final_data", "tabular_customer_churn.csv"),
                    usecols=["customer_id", "n_items"])
cust_map = pd.Series(np.arange(len(churn), dtype=np.int32), index=churn["customer_id"])
print(f"churn table: {len(churn):,} customers")

reader = pacsv.open_csv(
    os.path.join(ROOT, "transactions_train.csv"),
    read_options=pacsv.ReadOptions(block_size=256 << 20),
    convert_options=pacsv.ConvertOptions(
        include_columns=["t_dat", "customer_id", "article_id"],
        column_types={"t_dat": pa.string(), "customer_id": pa.string(), "article_id": pa.int64()}))
parts, seen = [], 0
for batch in reader:
    seen += batch.num_rows
    d = batch.column("t_dat")
    keep = pc.and_(pc.greater_equal(d, OBS_START), pc.less(d, CUTOFF))
    if not pc.any(keep).as_py():
        continue
    b = batch.filter(keep).to_pandas()
    day = (pd.to_datetime(b["t_dat"]) - pd.Timestamp(OBS_START)).dt.days.astype(np.int16)
    parts.append(pd.DataFrame({"cust": b["customer_id"].map(cust_map).values,
                               "art": b["article_id"].values, "day": day.values}))
print(f"scanned {seen:,} transactions in {time.time()-t0:.0f}s")

tx = pd.concat(parts, ignore_index=True)
assert tx["cust"].notna().all(), "a buyer in the window is missing from the churn table"
tx["cust"] = tx["cust"].astype(np.int32)
tx.to_parquet(os.path.join(OUT, "purchases.parquet"), index=False)

# Sanity check: item counts must match the churn table's n_items exactly.
cnt = np.bincount(tx["cust"].values, minlength=len(churn))
mismatch = int((cnt != churn["n_items"].values).sum())
print(f"kept {len(tx):,} purchases | {tx['art'].nunique():,} distinct products | "
      f"customers whose item count differs from n_items: {mismatch}")
