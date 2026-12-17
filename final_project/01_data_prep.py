"""
01 - Data preparation (CRISP-DM: data understanding + data preparation)

How the datasets link: customer_id -> transactions -> article_id -> product photo + attributes.

Outputs (final_data/fp/):
  articles.parquet     one row per article: art (int index), article_id, attributes, first_sale_day
  tx.parquet           transactions since 2020-05-01: day, cust, art (int indexes), price, online
  customers.parquet    cust (int index), age, club_member_status, fashion_news_frequency, FN, Active
  img_dataset.parquet  CNN dataset: art, split (train/val/test/test_new), one label per attribute
  img_cache_128.npy    every needed product photo as 128x128x3 uint8; img_index.parquet maps art -> row
Charts (final_project/results/): eda_weekly_sales.png, eda_new_products.png, eda_image_targets.png
"""
import os, glob
import numpy as np, pandas as pd
import pyarrow as pa, pyarrow.csv as pacsv, pyarrow.compute as pc
from multiprocessing import Pool
from common import *
from common import _init_zip

if __name__ == "__main__":
    # ---------- customers and articles (only needed columns, compact dtypes) ----------
    cust = pd.read_csv(sorted(glob.glob(os.path.join(ROOT, "customers.csv*")))[0],
                       usecols=["customer_id", "age", "club_member_status", "fashion_news_frequency", "FN", "Active"])
    cust["cust"] = np.arange(len(cust), dtype=np.int32)
    for c in ["club_member_status", "fashion_news_frequency"]:
        cust[c] = cust[c].fillna("UNKNOWN").replace({"NONE": "None"}).astype("category")
    cust[["FN", "Active"]] = cust[["FN", "Active"]].fillna(0).astype(np.int8)
    cust["age"] = cust["age"].astype(np.float32)
    cust_map = pd.Series(cust["cust"].values, index=cust["customer_id"])
    cust.to_parquet(os.path.join(DATA, "customers.parquet"), index=False)

    arts = pd.read_csv(sorted(glob.glob(os.path.join(ROOT, "articles.csv*")))[0], dtype={"article_id": str})
    arts["article_id"] = arts["article_id"].str.zfill(10)
    arts["aid"] = arts["article_id"].astype(np.int64)
    arts["art"] = np.arange(len(arts), dtype=np.int32)
    art_map = pd.Series(arts["art"].values, index=arts["aid"])
    log(f"customers {len(cust):,} | articles {len(arts):,}")

    # ---------- transactions: first sale over full history; keep 2020-05-01 onward ----------
    reader = pacsv.open_csv(os.path.join(ROOT, "transactions_train.csv"),
                            read_options=pacsv.ReadOptions(block_size=256 << 20),
                            convert_options=pacsv.ConvertOptions(column_types={
                                "t_dat": pa.string(), "customer_id": pa.string(), "article_id": pa.int64(),
                                "price": pa.float32(), "sales_channel_id": pa.int8()}))
    first, parts, n = [], [], 0
    for b in reader:
        n += b.num_rows; d = b.column("t_dat")
        first.append(pa.table({"t": d, "a": b.column("article_id")}).group_by("a").aggregate([("t", "min")]).to_pandas())
        b = b.filter(pc.greater_equal(d, TX_START))
        if b.num_rows:
            x = b.to_pandas()
            parts.append(pd.DataFrame({"day": (pd.to_datetime(x.t_dat) - D0).dt.days.astype(np.int16).values,
                                       "cust": x.customer_id.map(cust_map).astype(np.int32).values,
                                       "art": x.article_id.map(art_map).astype(np.int32).values,
                                       "price": x.price.values, "online": (x.sales_channel_id == 2).astype(np.int8).values}))
    tx = pd.concat(parts, ignore_index=True); tx.to_parquet(os.path.join(DATA, "tx.parquet"), index=False)
    fs = pd.concat(first).groupby("a")["t_min"].min()
    arts["first_sale_day"] = arts["aid"].map((pd.to_datetime(fs) - D0).dt.days).astype("float32")  # NaN = never sold
    log(f"transactions scanned {n:,} | kept since {TX_START}: {len(tx):,}")

    # ---------- image dataset (Part A) ----------
    has_photo = photo_ids(); arts["has_photo"] = arts["aid"].isin(has_photo)
    gcount = arts["product_group_name"].value_counts()
    GROUPS = sorted(g for g in gcount.index if gcount[g] >= 1000 and g not in ("Unknown",))
    pool = arts[arts.has_photo & arts.product_group_name.isin(GROUPS)]
    is_new = pool.first_sale_day >= day(NEW_CUTOFF)
    old = pool[~is_new]
    sample = pd.concat([g.sample(n=min(3000, len(g)), random_state=42) for _, g in old.groupby("product_group_name")])

    # targets: top-k classes from the sample, the rest -> "Other"
    TOPK = {"product_type": 30, "colour": 12, "pattern": 8}
    keep = {a: set(sample[RAW[a]].value_counts().index[:k]) for a, k in TOPK.items()}
    def labels(df):
        out = pd.DataFrame({"art": df.art.values})
        for a in ATTRS:
            v = df[RAW[a]].values
            out[a] = np.where(np.isin(v, list(keep[a])), v, "Other") if a in keep else v
        return out
    from sklearn.model_selection import train_test_split
    s = labels(sample)
    tr, rest = train_test_split(s.index, test_size=0.30, stratify=s.product_group, random_state=42)
    va, te = train_test_split(rest, test_size=0.50, stratify=s.product_group[rest], random_state=42)
    s["split"] = "train"; s.loc[va, "split"] = "val"; s.loc[te, "split"] = "test"
    nw = labels(pool[is_new]); nw["split"] = "test_new"            # new products: test only, never trained on
    ds = pd.concat([s, nw], ignore_index=True)
    ds.to_parquet(os.path.join(DATA, "img_dataset.parquet"), index=False)
    log(f"image dataset: {len(s):,} sampled ({(s.split=='train').sum():,}/{(s.split=='val').sum():,}/"
        f"{(s.split=='test').sum():,} train/val/test) + {len(nw):,} new products (test only) | groups: {len(GROUPS)}")

    # ---------- photo cache: dataset images + every product sold since TX_START ----------
    need = set(ds.art) | set(tx.art.unique())
    need = arts[arts.art.isin(need) & arts.has_photo]
    ids = need["aid"].values; arts_need = need["art"].values
    cache = np.lib.format.open_memmap(os.path.join(DATA, "img_cache_128.npy"), mode="w+", dtype=np.uint8,
                                      shape=(len(ids), 128, 128, 3))
    with Pool(8, initializer=_init_zip) as p:
        for i, a in enumerate(p.imap(load_square, ids.tolist(), chunksize=64)):
            cache[i] = a
            if (i + 1) % 20000 == 0: log(f"  cached {i+1:,}/{len(ids):,} photos")
    cache.flush(); del cache
    pd.DataFrame({"art": arts_need, "row": np.arange(len(ids))}).to_parquet(os.path.join(DATA, "img_index.parquet"), index=False)
    arts.drop(columns=["aid"]).assign(aid=arts["aid"]).to_parquet(os.path.join(DATA, "articles.parquet"), index=False)
    log(f"photo cache: {len(ids):,} products at 128x128")

    # ---------- EDA charts ----------
    plt = style()
    g = tx.groupby(tx.day // 7); wk = g.size()[g.day.nunique() == 7]          # complete weeks only
    x = [D0 + pd.Timedelta(days=int(w) * 7) for w in wk.index]
    fig, ax = plt.subplots(figsize=(9, 3.6)); ax.plot(x, wk.values / 1e3, color=BLUE, lw=2)
    for k, (a, b) in WEEKS.items():
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b) + pd.Timedelta(days=1), color=GRID, alpha=0.9, lw=0)
    ax.text(pd.Timestamp("2020-08-24"), wk.max() / 1e3 * 0.98, "target weeks\n(train, train, val, test)", fontsize=9,
            color=MUTED, ha="right", va="top")
    ax.set_ylabel("Items sold per week (thousands)"); ax.grid(axis="x", visible=False)
    save_fig(plt, "eda_weekly_sales.png", "Weekly sales, May–Sep 2020, with the four target weeks")

    launch = arts[(arts.first_sale_day >= day("2020-01-01"))]
    lw = launch.groupby((launch.first_sale_day // 7).astype(int)).size()
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.bar([D0 + pd.Timedelta(days=int(w) * 7) for w in lw.index], lw.values, width=5, color=BLUE)
    ax.axvline(pd.Timestamp(NEW_CUTOFF), color=MUTED, lw=1, ls="--")
    ax.set_ylim(0, lw.max() * 1.22)
    ax.text(pd.Timestamp(NEW_CUTOFF) - pd.Timedelta(days=3), lw.max() * 1.15, "launched from Aug 26: never shown to the CNN",
            fontsize=9, color=MUTED, ha="right", va="center")
    ax.set_ylabel("New products launched"); ax.grid(axis="x", visible=False)
    save_fig(plt, "eda_new_products.png", "H&M launches hundreds of brand-new products every week")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, a in zip(axes, ["product_group", "colour", "pattern"]):
        vc = s[a].value_counts().sort_values()
        ax.barh([str(v)[:24] for v in vc.index], vc.values, color=BLUE); ax.grid(axis="y", visible=False)
        ax.set_title(a.replace("_", " ").capitalize() + f" ({len(vc)} classes)"); ax.set_xlabel("Images")
    save_fig(plt, "eda_image_targets.png", "CNN targets: groups are balanced, colours and patterns are not")
    log("done")
