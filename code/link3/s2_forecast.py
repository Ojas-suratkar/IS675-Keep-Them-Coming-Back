"""
Link 3, step 2: can a new product's photo predict its first-month sales, beyond
everything else the store knows at launch?

Train: products launched 2020-03-01 .. 2020-06-03 (their 28-day windows end before July).
Test:  products launched 2020-07-01 .. 2020-08-25 (predicted as if in the future).
Target: log(1 + units sold in the first 28 days).
Model: gradient boosted trees (5 seeds averaged) on different feature sets. Photos enter either as
64 PCA numbers, or as one learned "photo score" (ridge regression on all 2,048 numbers, out-of-fold).

Metrics on test products
  Spearman      rank agreement between predicted and actual sales (all test products)
  Within-type   the same, computed inside each product type (e.g. only new dresses)
                and averaged over types with 30+ test products: can it tell which dress sells best?
  Top-10% hit   of the 10% of products predicted to sell best, the share that really were in
                the top 10% (random = 10%)
  R2            on the log scale
Uncertainty: paired bootstrap over test products (1,000 draws).
"""
import os, glob, time
import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
L1, L2, L3 = (os.path.join(ROOT, "final_data", k) for k in ("link1", "link2", "link3"))
FIG = os.path.join(ROOT, "figures", "link3"); os.makedirs(FIG, exist_ok=True)
T0 = time.time(); rng = np.random.default_rng(0)
def log(*a): print(f"[{time.time()-T0:4.0f}s]", *a, flush=True)

L = pd.read_parquet(os.path.join(L3, "launches.parquet"))
arts = pd.read_csv(sorted(glob.glob(os.path.join(ROOT, "articles.csv*")))[0], dtype={"article_id": np.int64})
CATS = ["product_type_name", "product_group_name", "graphical_appearance_name", "colour_group_name",
        "perceived_colour_value_name", "perceived_colour_master_name", "department_name", "index_name",
        "index_group_name", "section_name", "garment_group_name"]
L = L.merge(arts[["article_id"] + CATS].rename(columns={"article_id": "art"}), on="art", how="left")
tr = (L.first_sale <= "2020-06-03").values; te = (L.first_sale >= "2020-07-01").values
y = np.log1p(L.units_28.values)

# catalog labels -> integer codes (categories seen 5+ times in training, else "other")
for c in CATS:
    keep = L.loc[tr, c].value_counts(); keep = set(keep[keep >= 5].index)
    L[c] = pd.Categorical(L[c].where(L[c].isin(keep), "other")).codes
LAUNCH = ["launch_price", "launch_dow", "n_colourways_same_day", "sib_prev", "sib_units_28_before"]
L["launch_price"] = np.log(L.launch_price)

# photo embeddings, compressed with PCA fitted on training products only
img_ids = np.concatenate([np.load(os.path.join(L1, "img_ids.npy")), np.load(os.path.join(L2, "new_ids.npy"))])
row = pd.Series(np.arange(len(img_ids)), index=img_ids)
has = L.art.isin(row.index).values
def photo(e1, e2, k, p):
    E = np.concatenate([np.load(os.path.join(L1, e1)), np.load(os.path.join(L2, e2))]).astype(np.float32)
    E = E / np.linalg.norm(E, axis=1, keepdims=True)
    Z = np.full((len(L), k), np.nan, np.float32); idx = row[L.art[has]].values
    pca = PCA(k, random_state=0).fit(E[row[L.art[tr & has]].values])
    Z[has] = pca.transform(E[idx]); return pd.DataFrame(Z, columns=[f"{p}{i}" for i in range(k)])
L = pd.concat([L, photo("resnet.npy", "new_resnet.npy", 64, "rn"), photo("cnn.npy", "new_cnn.npy", 32, "cnn")], axis=1)
RN, CNN = [f"rn{i}" for i in range(64)], [f"cnn{i}" for i in range(32)]

# Learned photo score: ridge regression from all 2,048 ResNet numbers to log sales.
# Training products get out-of-fold scores (each scored by a model that never saw it);
# test products are scored by a model fitted on all training products.
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
E = np.concatenate([np.load(os.path.join(L1, "resnet.npy")), np.load(os.path.join(L2, "new_resnet.npy"))]).astype(np.float32)
E = E / np.linalg.norm(E, axis=1, keepdims=True)
Ef = np.full((len(L), E.shape[1]), np.nan, np.float32); Ef[has] = E[row[L.art[has]].values]
trh, teh = np.flatnonzero(tr & has), np.flatnonzero(te & has)
score = np.full(len(L), np.nan, np.float32); alphas = np.logspace(-1, 3, 9)
for a, b in KFold(5, shuffle=True, random_state=0).split(trh):
    score[trh[b]] = RidgeCV(alphas=alphas).fit(Ef[trh[a]], y[trh[a]]).predict(Ef[trh[b]])
score[teh] = RidgeCV(alphas=alphas).fit(Ef[trh], y[trh]).predict(Ef[teh])
L["rn_score"] = score
log(f"{tr.sum():,} train / {te.sum():,} test launches | with photo: {has.mean():.1%}")

SETS = {"Catalog labels only": CATS,
        "Catalog labels + ResNet-50 photo": CATS + RN,
        "Team CNN photo only": CNN,
        "ResNet-50 photo only": RN,
        "Everything known at launch (no photo)": LAUNCH + CATS,
        "Everything + team CNN photo": LAUNCH + CATS + CNN,
        "Everything + ResNet-50 photo": LAUNCH + CATS + RN,
        "ResNet-50 learned photo score only": ["rn_score"],
        "Everything + ResNet-50 learned photo score": LAUNCH + CATS + ["rn_score"]}
pred = {}
for name, cols in SETS.items():
    X = L[cols].values.astype(np.float32); catmask = np.array([c in CATS for c in cols])
    p = np.zeros(te.sum())
    for s in range(5):
        m = HistGradientBoostingRegressor(max_iter=1000, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20,
                                          l2_regularization=1.0, early_stopping=True, validation_fraction=0.15,
                                          n_iter_no_change=50, categorical_features=catmask if catmask.any() else None,
                                          random_state=s)
        p += m.fit(X[tr], y[tr]).predict(X[te]) / 5
    pred[name] = p; log(f"fitted {name}")

yt = y[te]; ptype = L.loc[te, "product_type_name"].values
types = [t for t, n in zip(*np.unique(ptype, return_counts=True)) if n >= 30]
def metrics(yv, pv, tv):
    k = max(1, int(round(0.1 * len(yv))))
    top_true = set(np.argsort(-yv)[:k]); top_pred = np.argsort(-pv)[:k]
    within = np.nanmean([spearmanr(yv[tv == t], pv[tv == t])[0] for t in types if (tv == t).sum() >= 10])
    return {"Spearman": spearmanr(yv, pv)[0], "Within-type Spearman": within,
            "Top-10% hit": np.mean([i in top_true for i in top_pred]), "R2": r2_score(yv, pv)}
res = pd.DataFrame([{"Features": n, **metrics(yt, p, ptype)} for n, p in pred.items()])
res = pd.concat([pd.DataFrame([{"Features": "Random guess", "Spearman": 0, "Within-type Spearman": 0,
                                "Top-10% hit": 0.10, "R2": np.nan}]), res], ignore_index=True)
res.round(4).to_csv(os.path.join(FIG, "link3_results.csv"), index=False)
log("\n" + res.round(4).to_string(index=False))

# paired bootstrap over test products
G = []
for a, b in [("Catalog labels only", "Catalog labels + ResNet-50 photo"),
             ("Catalog labels only", "ResNet-50 photo only"),
             ("Everything known at launch (no photo)", "Everything + ResNet-50 photo"),
             ("Everything known at launch (no photo)", "Everything + team CNN photo"),
             ("Everything known at launch (no photo)", "Everything + ResNet-50 learned photo score")]:
    base = metrics(yt, pred[a], ptype); new = metrics(yt, pred[b], ptype); draws = []
    for _ in range(1000):
        i = rng.integers(0, len(yt), len(yt)); ma, mb = metrics(yt[i], pred[a][i], ptype[i]), metrics(yt[i], pred[b][i], ptype[i])
        draws.append({k: mb[k] - ma[k] for k in ma})
    d = pd.DataFrame(draws)
    for k in base:
        G.append({"From": a, "To": b, "Metric": k, "From value": base[k], "To value": new[k], "Gain": new[k] - base[k],
                  "95% CI low": d[k].quantile(.025), "95% CI high": d[k].quantile(.975)})
gains = pd.DataFrame(G); gains.round(4).to_csv(os.path.join(FIG, "link3_gains.csv"), index=False)
log("\n" + gains.round(4).to_string(index=False))

out = L.loc[te, ["art", "product_type_name", "units_28"]].copy()
out["product_type"] = L.loc[te].merge(arts[["article_id", "product_type_name"]], left_on="art", right_on="article_id",
                                     how="left")["product_type_name_y"].values
for n in ["Everything known at launch (no photo)", "Everything + ResNet-50 photo", "ResNet-50 photo only",
          "Everything + ResNet-50 learned photo score", "ResNet-50 learned photo score only"]:
    out[n] = pred[n]
out.to_parquet(os.path.join(L3, "test_predictions.parquet"), index=False)
log("done")
