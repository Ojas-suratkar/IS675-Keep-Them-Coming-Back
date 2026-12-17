"""
06 - What does the photo model really "see"? Probing the 512-number style fingerprint for details it was never taught.

The ResNet-18 from 02 was trained on five labels only (group, type, colour, pattern, who-it's-for). Here we test whether
its 512-number internal description of each photo (the embedding) also carries finer details, using LINEAR probes:
a ridge regression on the 512 numbers. A linear probe cannot invent knowledge, so a high score means the detail is
already written in the fingerprint.

Targets (none of them were used to train the network):
  details from H&M's written product descriptions: hood, zip, buttons, pockets, loose/oversized fit, slim fit,
     straight cut, stretch, denim, knitted, ribbed, lace, warm (padded/quilted/fleece/teddy/faux fur), cotton, wool,
     sweatshirt fabric, dressy fabric (satin/chiffon/crepe), sleeves, high waist, drawstring, collar, V-neck, belt
  fine product types the network lumped into "Other": hoodie vs sweater vs cardigan vs blazer vs coat vs jacket
  style ("vibe"): fashion-forward lines vs everyday basics, smart/tailored vs casual/street, basic vs fancy jersey,
     bright vs muted colours
  season: sells mainly in summer vs mainly in winter (2 years of sales)
  price: premium vs budget compared with products of the same type (2 years of sales)
  trend: launch was a top-20% seller of its type in its first 4 weeks
Not testable: size (no size data in this dataset), "varsity" (4 products of 62,000).

Fair test: 5-fold cross-validation grouped by product_code (all colour versions of a design stay together), scored only
on products the network never saw in training. Compared with (a) the 5 tags the network outputs and (b) H&M's own
structured catalog labels (full product type, group, colour, pattern, who-it's-for).

Then the link to customers: do people keep buying the same details, and does that still hold when the details are
read from photos alone?
"""
import os, re, time
import numpy as np, pandas as pd
import pyarrow.csv as pacsv, pyarrow.compute as pc
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold
from common import *

rng = np.random.default_rng(0)
# ---------------- products, photo fingerprints, labels ----------------
A = pd.read_parquet(os.path.join(DATA, "articles.parquet"))
emb = pd.read_parquet(os.path.join(DATA, "cnn_embeddings.parquet"))
tags = pd.read_parquet(os.path.join(DATA, "cnn_tags.parquet"))
P = A.set_index("art").loc[emb.art.values].reset_index()          # products with a photo, in embedding order
E = emb.drop(columns="art").values.astype(np.float32)
split = pd.read_parquet(os.path.join(DATA, "img_dataset.parquet"), columns=["art", "split"]).set_index("art").split
seen = P.art.map(split).isin(["train", "val"]).values               # used to train / tune the network
EVAL = ~seen                                                         # scores are computed on never-seen products only
log(f"{len(P):,} products with photos; scored on {EVAL.sum():,} the network never saw")

def onehot(df):
    return np.column_stack([pd.get_dummies(df[c].astype(str)).values for c in df.columns]).astype(np.float32)
FEATS = {"Photo fingerprint (512 numbers)": E,
         "CNN's 5 output tags": onehot(tags.set_index("art").loc[P.art, [c for c in tags.columns if c.startswith("pred_")]]),
         "Catalog labels (type, group, colour, pattern, audience)": onehot(P[["product_type_name", "product_group_name", "colour_group_name",
                                                                               "graphical_appearance_name", "index_group_name"]])}
FEATS["Photo fingerprint + catalog labels"] = np.hstack([E, FEATS["Catalog labels (type, group, colour, pattern, audience)"]])

# ---------------- 2 years of sales: season, price, launch trend ----------------
t = time.time()
tbl = pacsv.read_csv(os.path.join(ROOT, "transactions_train.csv"),
                     convert_options=pacsv.ConvertOptions(include_columns=["t_dat", "article_id", "price"]))
month = pc.month(tbl["t_dat"]).to_numpy()                                       # t_dat is parsed as a date
dayn = (tbl["t_dat"].cast("int32").to_numpy() - 18262).astype(np.int32)          # days since 2020-01-01
amap = pd.Series(A.art.values, index=A.article_id.astype(np.int64).values)
art = amap.reindex(tbl["article_id"].to_numpy()).values.astype(np.int64); price = tbl["price"].to_numpy(); del tbl
log(f"read {len(art):,} transactions (Sep 2018 - Sep 2020) in {time.time()-t:.0f}s")
n_all = np.bincount(art, minlength=len(A))
summer = np.bincount(art, weights=np.isin(month, [5, 6, 7, 8]), minlength=len(A)) / np.maximum(n_all, 1)
winter = np.bincount(art, weights=np.isin(month, [11, 12, 1, 2]), minlength=len(A)) / np.maximum(n_all, 1)
logp = np.bincount(art, weights=np.log(price), minlength=len(A)) / np.maximum(n_all, 1)
first = pd.Series(dayn).groupby(art).min().reindex(range(len(A))).values
w28 = dayn - first[art] < 28; first28 = np.bincount(art[w28], minlength=len(A))

pa_ = P.art.values; ptype = P.product_type_name.values
def within_type(v, ok):
    s = pd.Series(np.where(ok, v, np.nan)); return (s - s.groupby(ptype).transform("median")).values
rel_price = within_type(logp[pa_], n_all[pa_] >= 10)

# ---------------- targets ----------------
d = P.detail_desc.fillna("").str.lower()
DETAILS = {"Hood": r"\bhood", "Zip": r"\bzip", "Buttons": r"\bbutton", "Pockets": r"pocket",
           "Loose / oversized fit": r"oversized|\bloose|relaxed", "Slim / fitted": r"\bslim|\bfitted|skinny",
           "Straight cut": r"straight", "Stretch": r"stretch|elastane", "Denim": r"denim", "Knitted": r"\bknit",
           "Ribbed": r"\bribbed|\bribbing|\brib\b", "Lace": r"\blace\b",
           "Warm (padded, quilted, fleece, teddy, faux fur)": r"padded|quilted|fleece|teddy|faux fur|wadding",
           "Cotton": r"cotton", "Wool": r"\bwool", "Sweatshirt fabric": r"sweatshirt",
           "Dressy fabric (satin, chiffon, crepe)": r"satin|chiffon|cr[eê]pe", "Sleeveless": r"sleeveless",
           "Long sleeves": r"long sleeve", "Short sleeves": r"short sleeve|short-sleeve", "High waist": r"high waist",
           "Drawstring": r"drawstring", "Collar": r"collar", "V-neck": r"v-neck", "Belt": r"\bbelt"}
T = {}                                    # name -> (y float array with NaN = not defined, family)
for k, rx in DETAILS.items(): T[k] = (d.str.contains(rx).astype(float).values, "Detail (from product description)")
garment = P.product_group_name.str.startswith("Garment").values
def pair(pos, neg, extra=True):
    y = np.full(len(P), np.nan); y[neg & extra] = 0; y[pos & extra] = 1; return y
sec = P.section_name.values
T["Fashion-forward line (vs everyday basics)"] = (pair(np.isin(sec, ["Womens Trend", "Womens Premium", "Divided Selected", "Special Collections", "Divided Projects"]),
                                                       np.isin(sec, ["Womens Everyday Collection", "Womens Everyday Basics", "Divided Basics"]), garment), "Style / vibe")
T["Smart / tailored (vs casual / street)"] = (pair(np.isin(sec, ["Womens Tailoring", "Contemporary Smart", "Men Suits & Tailoring"]),
                                                   np.isin(sec, ["Womens Casual", "Contemporary Casual", "Contemporary Street"]), garment), "Style / vibe")
gg = P.garment_group_name.values
T["Basic (vs fancy) jersey"] = (pair(gg == "Jersey Basic", gg == "Jersey Fancy"), "Style / vibe")
cv = P.perceived_colour_value_name.values
T["Bright (vs muted) colour"] = (pair(cv == "Bright", np.isin(cv, ["Dusty Light", "Medium Dusty"])), "Style / vibe")
ok30 = n_all[pa_] >= 30
T["Sells mainly in summer (vs winter)"] = (pair((summer[pa_] >= 0.6) & (winter[pa_] <= 0.1), (winter[pa_] >= 0.6) & (summer[pa_] <= 0.1), ok30), "Season / price / trend")
q1, q2 = np.nanquantile(rel_price, [1 / 3, 2 / 3])
T["Premium vs budget price for its type"] = (pair(rel_price >= q2, rel_price <= q1, ~np.isnan(rel_price)), "Season / price / trend")
launched = (first[pa_] >= -365) & (first[pa_] <= 237)                  # first sold 2019-01-01 .. 2020-08-25 (4 full weeks)
f28 = pd.Series(np.where(launched, first28[pa_], np.nan)); top = f28 >= f28.groupby(ptype).transform(lambda s: s.quantile(0.8))
T["Launch is a top-20% seller of its type (first 4 weeks)"] = (pair(top.values, ~top.values, launched), "Season / price / trend")
for k, (y, fam) in T.items():
    ok = ~np.isnan(y)
    if ok.sum() < 300 or y[ok].mean() < 0.01: log(f"  skipping {k}: too few examples")

# ---------------- linear probes (ridge), 5-fold grouped by design, scored on never-seen products ----------------
folds = list(GroupKFold(5).split(E, groups=P.product_code.values))
def ridge_oof(X, Y, lams):
    """Out-of-fold ridge predictions for every target and every strength in lams.
    Targets defined on all products share one solve per fold; targets defined on a subset are solved on their rows."""
    X = ((X - X.mean(0)) / (X.std(0) + 1e-6)).astype(np.float64); I = np.eye(X.shape[1])
    out = {lam: np.full(Y.shape, np.nan) for lam in lams}; full = ~np.isnan(Y).any(0)
    for tr, te in folds:
        Xt = X[tr]; G = Xt.T @ Xt
        if full.any():
            Yf = Y[np.ix_(tr, np.flatnonzero(full))]; mu = Yf.mean(0); R = Xt.T @ (Yf - mu)
            for lam in lams: out[lam][np.ix_(te, np.flatnonzero(full))] = X[te] @ np.linalg.solve(G + lam * I, R) + mu
        for j in np.flatnonzero(~full):
            ok = ~np.isnan(Y[tr, j]); Xo = Xt[ok]; mu = Y[tr, j][ok].mean(); Go = Xo.T @ Xo; r = Xo.T @ (Y[tr, j][ok] - mu)
            for lam in lams: out[lam][te, j] = X[te] @ np.linalg.solve(Go + lam * I, r) + mu
    return out
def auc_ci(y, s, n=200):
    from sklearn.metrics import roc_auc_score
    a = roc_auc_score(y, s); idx = rng.integers(0, len(y), (n, len(y)))
    bs = [roc_auc_score(y[i], s[i]) for i in idx if 0 < y[i].mean() < 1]
    return a, np.percentile(bs, 2.5), np.percentile(bs, 97.5)

names = [k for k, (y, _) in T.items() if (~np.isnan(y)).sum() >= 300 and np.nanmean(y) >= 0.01]
Y = np.column_stack([T[k][0] for k in names] + [rel_price])
from sklearn.metrics import roc_auc_score
OOF, LAM = {}, {}
for fname, X in FEATS.items():
    t = time.time(); outs = ridge_oof(X, Y, (10.0, 100.0, 1000.0))
    # strength picked on the products the network WAS trained on, never on the products we score
    sc = {lam: np.mean([roc_auc_score(Y[seen, j], o[seen, j]) for j in range(len(DETAILS))]) for lam, o in outs.items()}
    best = (None, max(sc, key=sc.get)); LAM[fname] = best[1]; OOF[fname] = outs[best[1]]
    log(f"probe on {fname}: ridge lambda {best[1]:g} ({time.time()-t:.0f}s)")

rows = []
for j, k in enumerate(names):
    y = Y[:, j]; m = EVAL & ~np.isnan(y); r = {"Target": k, "Family": T[k][1], "Products scored": int(m.sum()), "Share positive": y[m].mean()}
    for fname in FEATS: r[fname] = roc_auc_score(y[m], OOF[fname][m, j])
    a, lo, hi = auc_ci(y[m], OOF["Photo fingerprint (512 numbers)"][m, j]); r["Photo AUC 95% CI low"], r["Photo AUC 95% CI high"] = lo, hi
    yy, s1, s0 = y[m], OOF["Photo fingerprint + catalog labels"][m, j], OOF["Catalog labels (type, group, colour, pattern, audience)"][m, j]
    idx = rng.integers(0, len(yy), (200, len(yy)))
    diffs = [roc_auc_score(yy[i], s1[i]) - roc_auc_score(yy[i], s0[i]) for i in idx if 0 < yy[i].mean() < 1]
    r["Photo adds to catalog labels (AUC)"] = r["Photo fingerprint + catalog labels"] - r["Catalog labels (type, group, colour, pattern, audience)"]
    r["Adds 95% CI low"], r["Adds 95% CI high"] = np.percentile(diffs, 2.5), np.percentile(diffs, 97.5)
    rows.append(r)
res = pd.DataFrame(rows).sort_values("Photo fingerprint (512 numbers)", ascending=False)
res.round(4).to_csv(os.path.join(RES, "F_probe_auc.csv"), index=False)
show = res[["Target", "Products scored", "Share positive", "CNN's 5 output tags", "Catalog labels (type, group, colour, pattern, audience)",
            "Photo fingerprint (512 numbers)", "Photo AUC 95% CI low", "Photo adds to catalog labels (AUC)", "Adds 95% CI low", "Adds 95% CI high"]]
show.columns = ["Target", "n", "pos", "CNN tags", "Catalog", "Photo", "Photo lo", "Adds", "Adds lo", "Adds hi"]
log("\nAUC (0.5 = coin flip, 1.0 = perfect), never-seen products:\n" + show.round(3).to_string(index=False))

# price as a number: how well does the photo rank products of the SAME type by price?
m = EVAL & ~np.isnan(rel_price)
price_rows = [{"Inputs": f, "Spearman correlation with within-type price": spearmanr(rel_price[m], OOF[f][m, -1]).correlation} for f in FEATS]
pd.DataFrame(price_rows).round(4).to_csv(os.path.join(RES, "F_price_within_type.csv"), index=False)
log("\nprice within type (Spearman rho):\n" + pd.DataFrame(price_rows).round(3).to_string(index=False))

# ---------------- fine types the network lumped together ----------------
FT = ["Hoodie", "Sweater", "Cardigan", "Blazer", "Coat", "Jacket"]
mft = np.isin(ptype, FT); yft = pd.Categorical(ptype[mft], categories=FT).codes
Yft = np.full((len(P), len(FT)), np.nan); Yft[mft] = np.eye(len(FT))[yft]
oft = ridge_oof(E, Yft, (LAM["Photo fingerprint (512 numbers)"],))[LAM["Photo fingerprint (512 numbers)"]]
ev = EVAL[mft]; pred = oft[mft].argmax(1)
acc = (pred[ev] == yft[ev]).mean(); maj = pd.Series(yft[ev]).value_counts(normalize=True).iloc[0]
cnn_type = tags.set_index("art").loc[P.art[mft], "pred_product_type"].values
cnn_ok = np.isin(cnn_type, FT)
cm = confusion_matrix(yft[ev], pred[ev], labels=range(len(FT)))
import json
head_classes = json.load(open(os.path.join(DATA, "cnn_classes.json")))["product_type"]
rec = pd.DataFrame({"Type": FT, "Products scored": cm.sum(1), "Recall (photo fingerprint probe)": np.diag(cm) / cm.sum(1),
                    "Network's own type head has this class": [t in head_classes for t in FT]})
rec.round(3).to_csv(os.path.join(RES, "F_fine_types.csv"), index=False)
log(f"\nfine types {FT}: probe accuracy {acc:.1%} (most-common-type guess {maj:.1%}); the network's own type head only names "
    f"{[t for t in FT if t in head_classes]} and says something else for {1 - cnn_ok[ev].mean():.0%} of these products\n" + rec.round(3).to_string(index=False))

# ---------------- link to customers: do people keep buying the same details? ----------------
tx = pd.read_parquet(os.path.join(DATA, "tx.parquet"), columns=["day", "cust", "art"])
ws, we = day(WEEKS["test"][0]), day(WEEKS["test"][1])
hist = tx[(tx.day < ws) & (tx.day >= ws - 84)]; nxt = tx[(tx.day >= ws) & (tx.day <= we)]
nh = hist.groupby("cust").size(); custs = np.intersect1d(nh.index[nh >= 5], nxt.cust.unique())
hist = hist[hist.cust.isin(custs)]; nxt = nxt[nxt.cust.isin(custs)]
in_p = np.zeros(len(A), bool); in_p[pa_] = True                     # products with a photo
H = hist[in_p[hist.art.values]]; N = nxt[in_p[nxt.art.values]]
def taste_lift(flag_by_row):
    """flag_by_row: bool per product (rows of P). 'Regular buyers' = top 10% of customers by past share of X
    (and at least one past X purchase). Returns (share of their next-week purchases that are X, share for everyone)."""
    f = np.zeros(len(A), bool); f[pa_] = flag_by_row
    share = pd.Series(f[H.art.values]).groupby(H.cust.values).mean()
    regular = share.index[share >= max(share.quantile(0.9), 1e-9)]
    x = f[N.art.values]; return x[np.isin(N.cust.values, regular)].mean(), x.mean(), len(regular)
lift_rows = []
for j, k in enumerate(names[:len(DETAILS)]):
    y = Y[:, j]; s = OOF["Photo fingerprint (512 numbers)"][:, j]
    photo_flag = s >= np.quantile(s, 1 - y.mean())                  # photo says "has it": same share of products as the truth
    r_t, b_t, n_t = taste_lift(y == 1); r_p, b_p, n_p = taste_lift(photo_flag)
    lift_rows.append({"Detail": k, "Regular buyers' next-week share (description)": r_t, "Everyone (description)": b_t,
                      "Lift (description)": r_t / b_t, "Regular buyers' next-week share (photo only)": r_p, "Everyone (photo only)": b_p,
                      "Lift (photo only)": r_p / b_p})
pf = OOF["Photo fingerprint (512 numbers)"][:, -1]; ok = ~np.isnan(rel_price)
r_t, b_t, _ = taste_lift(ok & (rel_price >= q2)); r_p, b_p, _ = taste_lift(pf >= np.nanquantile(pf, 2 / 3))
lift_rows.append({"Detail": "Premium price for its type", "Regular buyers' next-week share (description)": r_t, "Everyone (description)": b_t,
                  "Lift (description)": r_t / b_t, "Regular buyers' next-week share (photo only)": r_p, "Everyone (photo only)": b_p, "Lift (photo only)": r_p / b_p})
lift = pd.DataFrame(lift_rows).sort_values("Lift (photo only)", ascending=False)
lift.round(4).to_csv(os.path.join(RES, "F_taste_lift.csv"), index=False)
log(f"\ncustomers: {len(custs):,} test-week buyers with 5+ purchases in the 12 weeks before. 'Regular buyers' = top 10% by past share."
    "\n(For price the 'description' column uses actual prices.)\n" + lift.round(3).to_string(index=False))

# ---------------- charts ----------------
plt = style()
r = res.iloc[::-1]; fig, ax = plt.subplots(figsize=(10, 0.32 * len(r) + 1.6)); yy = np.arange(len(r))
ax.barh(yy + 0.2, r["Catalog labels (type, group, colour, pattern, audience)"] - 0.5, left=0.5, height=0.38, color=BLUE, label="H&M catalog labels")
ax.barh(yy - 0.2, r["Photo fingerprint (512 numbers)"] - 0.5, left=0.5, height=0.38, color=ORANGE, label="Photo fingerprint only")
ax.set_yticks(yy); ax.set_yticklabels(r.Target, fontsize=8.5); ax.set_xlim(0.5, 1.0); ax.grid(axis="y", visible=False)
ax.set_xlabel("AUC on products the network never saw (0.5 = coin flip, 1.0 = perfect)")
ax.legend(loc="lower right", fontsize=9)
n_beat = int((res["Photo fingerprint (512 numbers)"] > res["Catalog labels (type, group, colour, pattern, audience)"]).sum())
save_fig(plt, "F_probe_auc.png", f"The photo fingerprint knows details it was never taught (beats catalog labels on {n_beat} of {len(res)})")
plot_cm(plt, cm, FT, f"Fine types the network lumped together: {acc:.0%} correct from the fingerprint (guessing: {maj:.0%})", "F_fine_types.png")
l = lift.iloc[::-1]; fig, ax = plt.subplots(figsize=(9, 0.3 * len(l) + 1.6)); yy = np.arange(len(l))
ax.barh(yy + 0.2, l["Lift (description)"], height=0.38, color=BLUE, label="detail from the written description / real price")
ax.barh(yy - 0.2, l["Lift (photo only)"], height=0.38, color=ORANGE, label="detail read from the photo only")
ax.axvline(1, color=INK, lw=0.8); ax.set_yticks(yy); ax.set_yticklabels(l.Detail, fontsize=8.5); ax.grid(axis="y", visible=False)
ax.set_xlabel("Top-10% fans of a detail: × as likely as average to buy it next week")
ax.legend(loc="lower right", fontsize=8.5)
save_fig(plt, "F_taste_lift.png", "Customers stick to their details, and photos alone can see it")
log("done")
