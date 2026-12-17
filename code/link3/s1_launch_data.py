"""
Link 3, step 1: every product launch in 2020, what was known at launch, and how it sold.

A "launch" is an article's first sale anywhere in the data (history starts 2018-09-20).
Target: units sold in the first 28 days after launch (from transactions).
Known at launch (no future information):
  launch_price      average price in the first 7 days (the store sets the price before launch)
  launch_dow, launch_doy   day of week / day of year of the launch
  n_colourways_same_day    articles of the same product code launched the same day
  sib_prev                 earlier-launched articles of the same product code (other colours)
  sib_units_28_before      units those siblings sold in the 28 days before this launch (log)
  + H&M catalog labels (joined in step 2)

Window: launches 2020-03-01 .. 2020-08-25 (so every 28-day window ends inside the data).
Output: final_data/link3/launches.parquet
"""
import os, time
import numpy as np, pandas as pd
import pyarrow as pa, pyarrow.csv as pacsv, pyarrow.compute as pc

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "final_data", "link3"); os.makedirs(OUT, exist_ok=True)
D0 = pd.Timestamp("2020-01-01")
t0 = time.time()

first = pd.read_parquet(os.path.join(ROOT, "final_data", "link2", "products.parquet"), columns=["art", "first_sale"])
first["fday"] = (pd.to_datetime(first.first_sale) - D0).dt.days          # launch day relative to 2020-01-01

reader = pacsv.open_csv(os.path.join(ROOT, "transactions_train.csv"),
                        read_options=pacsv.ReadOptions(block_size=256 << 20),
                        convert_options=pacsv.ConvertOptions(include_columns=["t_dat", "article_id", "price"],
                                                             column_types={"t_dat": pa.string(), "article_id": pa.int64(),
                                                                           "price": pa.float32()}))
parts = []
for b in reader:
    b = b.filter(pc.greater_equal(b.column("t_dat"), "2020-01-01"))
    if b.num_rows:
        d = b.to_pandas()
        parts.append(pd.DataFrame({"art": d.article_id.values, "price": d.price.values,
                                   "day": (pd.to_datetime(d.t_dat) - D0).dt.days.astype(np.int16).values}))
tx = pd.concat(parts, ignore_index=True)
print(f"2020 transactions: {len(tx):,} ({time.time()-t0:.0f}s)")

tx = tx.merge(first[["art", "fday"]], on="art", how="left")
age = tx.day - tx.fday
units28 = tx[(age >= 0) & (age < 28)].groupby("art").size()
price7 = tx[(age >= 0) & (age < 7)].groupby("art").price.mean()

lo, hi = (pd.Timestamp("2020-03-01") - D0).days, (pd.Timestamp("2020-08-25") - D0).days
L = first[(first.fday >= lo) & (first.fday <= hi)].copy()
L["units_28"] = L.art.map(units28).fillna(0).astype(int)
L["launch_price"] = L.art.map(price7)
L["launch_dow"] = (L.fday + D0.dayofweek) % 7
L["launch_doy"] = L.fday
L["pcode"] = L.art // 1000

# siblings: other colours of the same product code
first["pcode"] = first.art // 1000
same_day = first.groupby(["pcode", "fday"]).size()
L["n_colourways_same_day"] = same_day.reindex(pd.MultiIndex.from_arrays([L.pcode, L.fday])).values
daily = tx.groupby(["art", "day"]).size().rename("u").reset_index()
daily["pcode"] = daily.art // 1000
sib_prev, sib_units = [], []
fs = first.set_index("art").fday
by_pc = {k: g for k, g in daily.groupby("pcode")}
first_by_pc = {k: g for k, g in first.groupby("pcode")}
for a, p, f in zip(L.art.values, L.pcode.values, L.fday.values):
    sibs = first_by_pc[p]; earlier = sibs[(sibs.fday < f)]
    sib_prev.append(len(earlier))
    if len(earlier) and p in by_pc:
        g = by_pc[p]; g = g[g.art.isin(earlier.art) & (g.day >= f - 28) & (g.day < f)]
        sib_units.append(int(g.u.sum()))
    else:
        sib_units.append(0)
L["sib_prev"] = sib_prev
L["sib_units_28_before"] = np.log1p(sib_units)
L.to_parquet(os.path.join(OUT, "launches.parquet"), index=False)

tr = L[L.first_sale <= "2020-06-03"]; te = L[L.first_sale >= "2020-07-01"]
print(f"launches: {len(L):,} | train (Mar 1 - Jun 3): {len(tr):,} | test (Jul 1 - Aug 25): {len(te):,}")
print(f"first-28-day units: median {L.units_28.median():.0f}, mean {L.units_28.mean():.0f}, "
      f"top 10% sell {L.units_28.quantile(.9):.0f}+ | share relaunching an existing product code: {(L.sib_prev>0).mean():.0%}")
print(f"done in {time.time()-t0:.0f}s")
