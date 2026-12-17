"""
Link 2, step 1: what did customers buy next, and which products were brand new?

The churn model predicts WHETHER a customer returns in the 31-day label window
(2020-08-23 .. 2020-09-22). Link 2 asks WHAT they buy when they do.

From transactions_train.csv (whole history, 2018-09-20 .. 2020-09-22) this builds:
  label_purchases.parquet  cust (row in churn table), art   - purchases in the label window
                           by customers in the churn table (the "answers")
  products.parquet         art, first_sale, is_new, pop7, sold_in_window
      is_new        never sold anywhere before 2020-08-23 (a brand-new product)
      pop7          units sold in the week before the cutoff (2020-08-16 .. 08-22),
                    the classic "best-sellers" signal; 0 for brand-new products
      sold_in_window sold at least once in the label window (the candidate products)
"""
import os, time
import numpy as np, pandas as pd
import pyarrow as pa, pyarrow.csv as pacsv, pyarrow.compute as pc

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "final_data", "link2"); os.makedirs(OUT, exist_ok=True)
CUTOFF, POP_START = "2020-08-23", "2020-08-16"

t0 = time.time()
churn = pd.read_csv(os.path.join(ROOT, "final_data", "tabular_customer_churn.csv"), usecols=["customer_id"])
cust_map = pd.Series(np.arange(len(churn), dtype=np.int32), index=churn["customer_id"])

reader = pacsv.open_csv(
    os.path.join(ROOT, "transactions_train.csv"),
    read_options=pacsv.ReadOptions(block_size=256 << 20),
    convert_options=pacsv.ConvertOptions(
        include_columns=["t_dat", "customer_id", "article_id"],
        column_types={"t_dat": pa.string(), "customer_id": pa.string(), "article_id": pa.int64()}))
first, pop, lab, window_arts = [], [], [], []
for batch in reader:
    d = batch.column("t_dat")
    b = pa.table({"t_dat": d, "art": batch.column("article_id")}).group_by("art").aggregate([("t_dat", "min")])
    first.append(b.to_pandas())
    pw = batch.filter(pc.and_(pc.greater_equal(d, POP_START), pc.less(d, CUTOFF)))
    if pw.num_rows: pop.append(pw.column("article_id").to_pandas())
    lw = batch.filter(pc.greater_equal(d, CUTOFF))
    if lw.num_rows:
        l = lw.select(["customer_id", "article_id"]).to_pandas()
        window_arts.append(l["article_id"])
        l["cust"] = l["customer_id"].map(cust_map)
        lab.append(l.dropna(subset=["cust"])[["cust", "article_id"]])
print(f"scanned transactions in {time.time()-t0:.0f}s")

first = pd.concat(first).groupby("art")["t_dat_min"].min().rename("first_sale")
prod = first.to_frame()
prod["is_new"] = prod["first_sale"] >= CUTOFF
prod["pop7"] = pd.concat(pop).value_counts().reindex(prod.index).fillna(0).astype(np.int32)
prod["sold_in_window"] = prod.index.isin(pd.concat(window_arts).unique())
prod = prod.reset_index()
prod.to_parquet(os.path.join(OUT, "products.parquet"), index=False)

lab = pd.concat(lab).rename(columns={"article_id": "art"})
lab["cust"] = lab["cust"].astype(np.int32)
lab.to_parquet(os.path.join(OUT, "label_purchases.parquet"), index=False)

cand = prod[prod.sold_in_window]
print(f"products sold in label window (candidates): {len(cand):,} | brand new: {cand.is_new.sum():,}")
print(f"label-window purchases by churn-table customers: {len(lab):,} | customers: {lab.cust.nunique():,}")
newset = set(prod.loc[prod.is_new, "art"])
print(f"share of those purchases that are brand-new products: {lab.art.isin(newset).mean():.1%} | "
      f"customers who bought at least one brand-new product: {lab[lab.art.isin(newset)].cust.nunique():,}")
print(f"avg distinct products per returning customer: {lab.groupby('cust').art.nunique().mean():.1f}")
