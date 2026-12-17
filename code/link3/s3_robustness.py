"""
Link 3, step 3: does the photo gain hold on other time periods?

Same features and model as s2_forecast.py (main specification: launch info + catalog
labels, with vs without 64 ResNet-50 PCA numbers), re-run on three forward-in-time splits.
Each training window's 28-day sales end before its test period starts.

Output: figures/link3/link3_robustness.csv
"""
import os, glob
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
L1, L2, L3 = (os.path.join(ROOT, "final_data", k) for k in ("link1", "link2", "link3"))
FIG = os.path.join(ROOT, "figures", "link3"); rng = np.random.default_rng(0)
SPLITS = [("Test June", "2020-03-01", "2020-05-03", "2020-06-01", "2020-06-30"),
          ("Test Jul-Aug (main)", "2020-03-01", "2020-06-03", "2020-07-01", "2020-08-25"),
          ("Test August", "2020-03-01", "2020-07-03", "2020-08-01", "2020-08-25")]

L0 = pd.read_parquet(os.path.join(L3, "launches.parquet"))
arts = pd.read_csv(sorted(glob.glob(os.path.join(ROOT, "articles.csv*")))[0], dtype={"article_id": np.int64})
CATS = ["product_type_name", "product_group_name", "graphical_appearance_name", "colour_group_name",
        "perceived_colour_value_name", "perceived_colour_master_name", "department_name", "index_name",
        "index_group_name", "section_name", "garment_group_name"]
LAUNCH = ["launch_price", "launch_dow", "n_colourways_same_day", "sib_prev", "sib_units_28_before"]
L0 = L0.merge(arts[["article_id"] + CATS].rename(columns={"article_id": "art"}), on="art", how="left")
L0["launch_price"] = np.log(L0.launch_price)
img_ids = np.concatenate([np.load(os.path.join(L1, "img_ids.npy")), np.load(os.path.join(L2, "new_ids.npy"))])
row = pd.Series(np.arange(len(img_ids)), index=img_ids)
E = np.concatenate([np.load(os.path.join(L1, "resnet.npy")), np.load(os.path.join(L2, "new_resnet.npy"))]).astype(np.float32)
E = E / np.linalg.norm(E, axis=1, keepdims=True)

out = []
for name, a0, a1, b0, b1 in SPLITS:
    L = L0.copy(); tr = ((L.first_sale >= a0) & (L.first_sale <= a1)).values; te = ((L.first_sale >= b0) & (L.first_sale <= b1)).values
    y = np.log1p(L.units_28.values)
    for c in CATS:
        keep = L.loc[tr, c].value_counts(); keep = set(keep[keep >= 5].index)
        L[c] = pd.Categorical(L[c].where(L[c].isin(keep), "other")).codes
    has = L.art.isin(row.index).values; Z = np.full((len(L), 64), np.nan, np.float32)
    Z[has] = PCA(64, random_state=0).fit(E[row[L.art[tr & has]].values]).transform(E[row[L.art[has]].values])
    pred = {}
    for setname, extra in [("no photo", None), ("+ photo", Z)]:
        X = L[LAUNCH + CATS].values.astype(np.float32)
        if extra is not None: X = np.hstack([X, extra])
        catmask = np.r_[np.zeros(len(LAUNCH), bool), np.ones(len(CATS), bool), np.zeros(0 if extra is None else 64, bool)]
        p = np.zeros(te.sum())
        for s in range(5):
            m = HistGradientBoostingRegressor(max_iter=1000, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20,
                                              l2_regularization=1.0, early_stopping=True, validation_fraction=0.15,
                                              n_iter_no_change=50, categorical_features=catmask, random_state=s)
            p += m.fit(X[tr], y[tr]).predict(X[te]) / 5
        pred[setname] = p
    yt = y[te]; d_r2, d_sp = [], []
    for _ in range(1000):
        i = rng.integers(0, len(yt), len(yt))
        d_r2.append(r2_score(yt[i], pred["+ photo"][i]) - r2_score(yt[i], pred["no photo"][i]))
        d_sp.append(spearmanr(yt[i], pred["+ photo"][i])[0] - spearmanr(yt[i], pred["no photo"][i])[0])
    r = {"Split": name, "Train launches": int(tr.sum()), "Test launches": int(te.sum()),
         "R2 no photo": r2_score(yt, pred["no photo"]), "R2 + photo": r2_score(yt, pred["+ photo"]),
         "R2 gain": r2_score(yt, pred["+ photo"]) - r2_score(yt, pred["no photo"]),
         "R2 gain CI low": np.percentile(d_r2, 2.5), "R2 gain CI high": np.percentile(d_r2, 97.5),
         "Spearman no photo": spearmanr(yt, pred["no photo"])[0], "Spearman + photo": spearmanr(yt, pred["+ photo"])[0],
         "Spearman gain CI low": np.percentile(d_sp, 2.5), "Spearman gain CI high": np.percentile(d_sp, 97.5)}
    out.append(r); print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
pd.DataFrame(out).round(4).to_csv(os.path.join(FIG, "link3_robustness.csv"), index=False)
