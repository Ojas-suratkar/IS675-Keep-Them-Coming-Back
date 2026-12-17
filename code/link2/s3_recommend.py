"""
Link 2, step 3: the churn model picks WHO, the photos pick WHAT.

For customers who returned in the label window, every product on sale that month
(about 29,000 candidates with a photo) is scored, and we check whether the
top-scored products include what the customer actually bought next.
Everything a method uses comes from before 2020-08-23; the answers come after.

Signals per (customer, product)
  pop      best-seller count in the week before the cutoff (log)
  bought   customer bought this exact product before
  same_pc  customer bought this product in any colour before (same product code)
  cat      similarity of the product's H&M catalog labels to the customer's past purchases
  cnn, rn  similarity of the product's PHOTO to photos of the customer's past purchases
           (team CNN 128 numbers / ResNet-50 2048 numbers; cosine to the customer's average)

Methods: single signals, and logistic-regression rankers trained on 10,000 customers
(pairs: products bought vs 20 random products not bought), evaluated on 20,000 other customers.

Metrics per customer, then averaged:
  Hit@12  at least one of the top 12 products was bought (an email with 12 products)
  AUC     chance a product they bought is ranked above one they did not buy
Subsets: all candidate products; brand-new products only (no sales history at all).
Groups:  all test customers; customers the churn model flagged as at risk.
"""
import os, time, json, glob
import numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_predict, StratifiedKFold

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
L1, L2 = os.path.join(ROOT, "final_data", "link1"), os.path.join(ROOT, "final_data", "link2")
FIG = os.path.join(ROOT, "figures", "link2"); os.makedirs(FIG, exist_ok=True)
rng = np.random.default_rng(42); T0 = time.time(); K = 12; CH = 500
def log(*a): print(f"[{time.time()-T0:5.0f}s]", *a, flush=True)
def unit(E):
    E = np.asarray(E, np.float32); return E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-8)

# ---------- products and embeddings ----------
img_ids = np.concatenate([np.load(os.path.join(L1, "img_ids.npy")), np.load(os.path.join(L2, "new_ids.npy"))])
E_rn = unit(np.concatenate([np.load(os.path.join(L1, "resnet.npy")), np.load(os.path.join(L2, "new_resnet.npy"))]))
E_cnn = unit(np.concatenate([np.load(os.path.join(L1, "cnn.npy")), np.load(os.path.join(L2, "new_cnn.npy"))]))
img_row = pd.Series(np.arange(len(img_ids)), index=img_ids)

prod = pd.read_parquet(os.path.join(L2, "products.parquet"))
cand = prod[prod.sold_in_window & prod.art.isin(img_row.index)].reset_index(drop=True)
C = len(cand); cand_col = pd.Series(np.arange(C), index=cand.art.values)
is_new = cand.is_new.values; pop = np.log1p(cand.pop7.values).astype(np.float32)
Rn_c, Cnn_c = E_rn[img_row[cand.art].values], E_cnn[img_row[cand.art].values]

arts = pd.read_csv(sorted(glob.glob(os.path.join(ROOT, "articles.csv*")))[0], dtype={"article_id": np.int64})
cols = ["product_type_name", "colour_group_name", "perceived_colour_value_name", "perceived_colour_master_name",
        "graphical_appearance_name", "garment_group_name", "index_name", "section_name"]
E_cat = pd.get_dummies(arts[cols].astype(str), dtype=np.float32).values / np.sqrt(len(cols))
art_row = pd.Series(np.arange(len(arts)), index=arts.article_id.values)
Cat_c = E_cat[art_row[cand.art].values]
pcode = arts.article_id.values // 1000
pc_idx = pd.Series(np.arange(len(np.unique(pcode))), index=np.unique(pcode))
cand_pc = pc_idx[cand.art.values // 1000].values
log(f"{C:,} candidate products with photos ({is_new.sum():,} brand new)")

# ---------- customer histories (observation window) as sparse matrices ----------
n_cust = 737783
tx = pd.read_parquet(os.path.join(L1, "purchases.parquet"))
def spm(rows, cols_, ncol):
    return sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols_)), shape=(n_cust, ncol))
ok = tx.art.isin(img_row.index).values
A_img = spm(tx.cust.values[ok], img_row[tx.art.values[ok]].values, len(img_ids))
A_cat = spm(tx.cust.values, art_row[tx.art.values].values, len(arts))
inc = tx.art.isin(cand_col.index).values
A_bought = spm(tx.cust.values[inc], cand_col[tx.art.values[inc]].values, C)
A_pc = spm(tx.cust.values, pc_idx[tx.art.values // 1000].values, len(pc_idx))
lab = pd.read_parquet(os.path.join(L2, "label_purchases.parquet"))
lab = lab[lab.art.isin(cand_col.index)]
P = spm(lab.cust.values, cand_col[lab.art.values].values, C); P.data[:] = 1

def features(cu):
    prof = lambda A, E: unit(np.asarray(A[cu] @ E))
    return {"pop": np.broadcast_to(pop, (len(cu), C)),
            "bought": (A_bought[cu].toarray() > 0).astype(np.float32),
            "same_pc": (A_pc[cu][:, cand_pc].toarray() > 0).astype(np.float32),
            "cat": prof(A_cat, E_cat) @ Cat_c.T,
            "cnn": prof(A_img, E_cnn) @ Cnn_c.T,
            "rn": prof(A_img, E_rn) @ Rn_c.T}

# ---------- who: churn model's at-risk flag (out-of-fold, so no customer is scored by a model that saw them) ----------
df = pd.read_csv(os.path.join(ROOT, "final_data", "tabular_customer_churn.csv"))
y = df["buys_again_30d"].values
X = pd.get_dummies(df.drop(columns=["customer_id", "buys_again_30d"]),
                   columns=["club_member_status", "fashion_news_frequency", "favourite_product_group"], dtype=float)
X["age"] = X["age"].fillna(X["age"].median())
X["avg_days_between_visits"] = X["avg_days_between_visits"].fillna(X["first_purchase_days"].max())
churn_p = cross_val_predict(HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced",
                                                           random_state=42), X.fillna(0).values.astype(np.float32), y,
                            cv=StratifiedKFold(5, shuffle=True, random_state=42), method="predict_proba")[:, 1]
at_risk = churn_p < np.median(churn_p)
log(f"churn model: {at_risk.mean():.0%} of customers flagged at risk; "
    f"{y[at_risk].mean():.1%} of them returned vs {y[~at_risk].mean():.1%} of the rest")

# ---------- train / test customers ----------
elig = np.unique(lab.cust.values); rng.shuffle(elig)
train_c, test_c = np.sort(elig[:10000]), np.sort(elig[10000:30000])

SETS = {"Best-sellers + history + labels": ["pop", "bought", "same_pc", "cat"],
        "... + team CNN photos": ["pop", "bought", "same_pc", "cat", "cnn"],
        "... + ResNet-50 photos": ["pop", "bought", "same_pc", "cat", "rn"]}
FEATS = ["pop", "bought", "same_pc", "cat", "cnn", "rn"]
Xp, yp = [], []
for i in range(0, len(train_c), CH):
    cu = train_c[i:i + CH]; F = features(cu); Pd = P[cu].toarray() > 0
    for r in range(len(cu)):
        pos = np.flatnonzero(Pd[r]); neg = rng.integers(0, C, 20 * len(pos)); neg = neg[~Pd[r, neg]]
        idx = np.concatenate([pos, neg])
        Xp.append(np.stack([F[f][r, idx] for f in FEATS], 1)); yp.append(np.r_[np.ones(len(pos)), np.zeros(len(neg))])
Xp, yp = np.concatenate(Xp), np.concatenate(yp)
W = {}
for name, fs in SETS.items():
    j = [FEATS.index(f) for f in fs]; mu, sd = Xp[:, j].mean(0), Xp[:, j].std(0) + 1e-9
    lr = LogisticRegression(max_iter=2000).fit((Xp[:, j] - mu) / sd, yp)
    W[name] = dict(zip(fs, (lr.coef_[0] / sd).tolist()))
    log(f"ranker '{name}': standardized weights " + ", ".join(f"{f} {c:+.2f}" for f, c in zip(fs, lr.coef_[0])))
log(f"trained on {len(yp):,} pairs from {len(train_c):,} customers")

METHODS = {"Best-sellers": {"pop": 1.0}, "Catalog labels only": {"cat": 1.0},
           "Team CNN photos only": {"cnn": 1.0}, "ResNet-50 photos only": {"rn": 1.0}, **W}

# ---------- evaluate on test customers ----------
def per_customer(S, Pd):
    """AUC (ties count half) and Hit@12 for each row; NaN where the row has no positives."""
    n = len(S); auc = np.full(n, np.nan); hit = np.full(n, np.nan); kpos = Pd.sum(1)
    top = np.argpartition(-S, K, axis=1)[:, :K]
    hit_all = Pd[np.arange(n)[:, None], top].any(1)
    for r in np.flatnonzero(kpos > 0):
        s = S[r]; p = Pd[r]; sp_, sn = s[p], s[~p]
        auc[r] = ((sn[None, :] < sp_[:, None]).sum() + 0.5 * (sn[None, :] == sp_[:, None]).sum()) / (len(sp_) * len(sn))
        hit[r] = hit_all[r]
    return auc, hit

rows = {}; ex = {}
for i in range(0, len(test_c), CH):
    cu = test_c[i:i + CH]; F = features(cu); Pd = P[cu].toarray() > 0
    jitter = rng.random((len(cu), C), dtype=np.float32) * 1e-6        # break exact ties at random
    for m, w in METHODS.items():
        S = sum(c * F[f] for f, c in w.items()) + jitter
        for subset, colmask in [("All products", slice(None)), ("Brand-new products", is_new)]:
            if subset == "Brand-new products" and m == "Best-sellers":
                continue                                               # no sales history to rank by
            a, h = per_customer(S[:, colmask], Pd[:, colmask])
            rows.setdefault((m, subset), [[], [], []])
            rows[(m, subset)][0].append(a); rows[(m, subset)][1].append(h); rows[(m, subset)][2].append(cu)
        if i == 0 and m == "ResNet-50 photos only":
            ex = {"cust": cu, "S_new": S[:, is_new]}
    log(f"evaluated {min(i + CH, len(test_c)):,}/{len(test_c):,} test customers")

# random baseline (exact expected Hit@12 for each customer)
def rand_hit(k, n):
    return 1 - np.prod([(n - k - j) / (n - j) for j in range(K)], axis=0)
Pt = P[test_c]; k_all = np.asarray(Pt.sum(1)).ravel(); k_new = np.asarray(Pt[:, np.flatnonzero(is_new)].sum(1)).ravel()

per = {}
for (m, subset), (a, h, cu) in rows.items():
    per[(m, subset)] = pd.DataFrame({"cust": np.concatenate(cu), "AUC": np.concatenate(a), "Hit12": np.concatenate(h)}).dropna()
out = []
for grp, gmask in [("All returning customers", None), ("Customers the churn model flagged at risk", at_risk)]:
    for subset in ["All products", "Brand-new products"]:
        k = k_all if subset == "All products" else k_new; n = C if subset == "All products" else int(is_new.sum())
        sel = (k > 0) & (True if gmask is None else gmask[test_c])
        out.append({"Group": grp, "Products": subset, "Method": "Random picks", "Customers": int(sel.sum()),
                    "AUC": 0.5, "Hit@12": float(rand_hit(k[sel], n).mean())})
        for (m, s_), d in per.items():
            if s_ != subset: continue
            if gmask is not None: d = d[gmask[d.cust.values]]
            out.append({"Group": grp, "Products": subset, "Method": m, "Customers": len(d),
                        "AUC": d.AUC.mean(), "Hit@12": d.Hit12.mean()})
res = pd.DataFrame(out)
rnd = res[res.Method == "Random picks"].set_index(["Group", "Products"])["Hit@12"]
res["Hit@12 vs random (x)"] = res.apply(lambda r: r["Hit@12"] / rnd[(r.Group, r.Products)], axis=1)
res.round(4).to_csv(os.path.join(FIG, "link2_results.csv"), index=False)
log("\n" + res.round(4).to_string(index=False))

# paired bootstrap over customers for the key comparisons
def boot(a, b, B=1000):
    d = b - a; idx = rng.integers(0, len(d), (B, len(d))); return np.percentile(d[idx].mean(1), [2.5, 97.5])
G = []
for grp, gmask in [("All returning customers", None), ("Customers the churn model flagged at risk", at_risk)]:
    for subset in ["All products", "Brand-new products"]:
        for a_, b_ in [("Catalog labels only", "ResNet-50 photos only"), ("Catalog labels only", "Team CNN photos only"),
                       ("Best-sellers + history + labels", "... + ResNet-50 photos"),
                       ("Best-sellers + history + labels", "... + team CNN photos")]:
            da, db = per[(a_, subset)], per[(b_, subset)]
            if gmask is not None: da, db = da[gmask[da.cust.values]], db[gmask[db.cust.values]]
            mrg = da.merge(db, on="cust", suffixes=("_a", "_b"))
            for met, col in [("Hit@12", "Hit12"), ("AUC", "AUC")]:
                lo, hi = boot(mrg[col + "_a"].values, mrg[col + "_b"].values)
                G.append({"Group": grp, "Products": subset, "From": a_, "To": b_, "Metric": met,
                          "From value": mrg[col + "_a"].mean(), "To value": mrg[col + "_b"].mean(),
                          "Gain": mrg[col + "_b"].mean() - mrg[col + "_a"].mean(), "95% CI low": lo, "95% CI high": hi})
gains = pd.DataFrame(G); gains.round(5).to_csv(os.path.join(FIG, "link2_gains.csv"), index=False)
log("\n" + gains[gains.Metric == "Hit@12"].round(4).drop(columns="Metric").to_string(index=False))

# example customers for the explainer figure: random test customers with 4+ past items who bought a brand-new product
c0, S_new = ex["cust"], ex["S_new"]; Pn = P[c0][:, np.flatnonzero(is_new)].toarray() > 0
pick = [r for r in rng.permutation(len(c0)) if Pn[r].any() and A_img[c0[r]].nnz >= 4][:3]
examples = []
for r in pick:
    hist = tx[tx.cust == c0[r]].sort_values("day").art.drop_duplicates().tolist()[-6:]
    top = np.argsort(-S_new[r])[:6]
    examples.append({"past": [int(a) for a in hist], "recs": [int(a) for a in cand.art.values[is_new][top]],
                     "bought_new": [int(a) for a in cand.art.values[is_new][Pn[r]]][:6],
                     "rec_hits": [bool(x) for x in Pn[r, top]]})
json.dump(examples, open(os.path.join(L2, "examples.json"), "w"), indent=1)
json.dump({"candidates": C, "brand_new": int(is_new.sum()), "train_customers": len(train_c), "test_customers": len(test_c),
           "train_pairs": int(len(yp)), "minutes": (time.time() - T0) / 60}, open(os.path.join(FIG, "link2_run_info.json"), "w"), indent=1)
log("done")
