"""
05 - Cold-start bridge (Part C): can photo tags replace missing catalog data for brand-new products?

New product = first sold during the target week (a stand-in for H&M's launch list, which the retailer knows
in advance). New products have no sales history, so the 04 recommender cannot rank them by popularity or repeat
purchases. For each customer who bought at least one new product (and has purchase history), we rank ALL new
products of the week and score the top 12 (MAP@12, hit@12).

What the ranking may use (history = the 12 weeks before the target week, nothing from the week itself):
  match features: for each attribute (group, type, colour, pattern, who-it-is-for), the share of the customer's
  past purchases that have the new product's value, taken from
      A  the true H&M catalog labels of the new product
      B  the CNN's predicted tags from the new product's photo
      C  CNN tags + photo similarity (cosine between the product's photo fingerprint and the customer's average)
      D  catalog labels + photo similarity
  The customer's own history always uses true labels (those products are already in the catalog).
  Labels are mapped to the CNN's label space (top-k classes + "Other") so A and B are like-for-like.
  References without training: photo similarity alone, an attribute-match rule (sum of log shares), random order.

Design choice (found by testing, see results summary): features describe only how well a product matches the
customer, never the product category on its own; models that also saw product categories learned which kinds of
launches sold well in the training weeks, which did not carry over to later weeks.

Training: Aug 26-Sep 1 and Sep 2-8, each customer's purchased new products vs 40 random new products they did not
buy. Models: Logistic Regression (C = 0.01, 1) and Gradient Boosted Trees, picked per version by validation
MAP@12 on Sep 9-15 (ranking all new products, as in the test). Test: Sep 16-22, with paired bootstrap CIs.
Optional targeting: a small churn model (trained on an earlier snapshot) flags at-risk customers; we report
whether new-product recommendations work as well for them.
"""
import os, json, time
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from common import *
from recsys import *

rng = np.random.default_rng(7)
B = load(); A = B["arts"]; CL = B["classes"]
FS = A.first_sale_day.values; HAS = (B["erow"] >= 0) & A.pred_product_group.notna().values
# class codes in the CNN label space: true catalog labels vs CNN predictions
def codes(col, a):
    c = pd.Categorical(col, categories=CL[a]).codes.astype(np.int16); c[c < 0] = len(CL[a]); return c   # extra code = outside label set
TRUE = {a: codes(A[f"true_{a}"], a) for a in ATTRS}
PRED = {a: codes(A[f"pred_{a}"], a) for a in ATTRS}
N_TEST_CUST = 10000

def build(name, n_cust, n_neg=None):
    """Customers who bought >= 1 new product in the week (and have history) x new products of the week."""
    ws, we = day(WEEKS[name][0]), day(WEEKS[name][1])
    new = np.flatnonzero((FS >= ws) & (FS <= we) & HAS)
    hist = history(B, ws); tw = B["tx"][(B["tx"].day >= ws) & (B["tx"].day <= we)]
    nb = tw[tw.art.isin(new)]
    custs = np.intersect1d(nb.cust.unique(), hist.cust.unique())
    if len(custs) > n_cust: custs = np.sort(rng.choice(custs, n_cust, replace=False))
    actual = nb[nb.cust.isin(custs)].groupby("cust").art.apply(set).to_dict()
    h = hist[hist.cust.isin(custs)]; loc = pd.Series(np.arange(len(custs)), index=custs); hl = loc[h.cust.values].values
    # customer side (history only): share of past purchases in each class, and the average photo fingerprint
    share = {}
    for a in ATTRS:
        M = np.zeros((len(custs), len(CL[a]) + 1), np.float32); np.add.at(M, (hl, TRUE[a][h.art.values]), 1)
        share[a] = M / M.sum(1, keepdims=True)
    ok = B["erow"][h.art.values] >= 0
    P = np.zeros((len(custs), B["E"].shape[1]), np.float32); np.add.at(P, hl[ok], B["E"][B["erow"][h.art.values[ok]]])
    P /= np.maximum(np.linalg.norm(P, axis=1, keepdims=True), 1e-8)
    # pairs: every new product for evaluation, or purchases + n_neg random non-purchased new products for training
    if n_neg is None:
        ci, ii = np.repeat(np.arange(len(custs)), len(new)), np.tile(np.arange(len(new)), len(custs))
    else:
        pos = nb[nb.cust.isin(custs)][["cust", "art"]].drop_duplicates()
        pc, pi = loc[pos.cust.values].values, np.searchsorted(new, pos.art.values)
        nc, ni = np.repeat(np.arange(len(custs)), n_neg), rng.integers(0, len(new), len(custs) * n_neg)
        d = pd.DataFrame({"c": np.concatenate([pc, nc]), "i": np.concatenate([pi, ni])}).drop_duplicates()
        ci, ii = d.c.values, d.i.values
    art = new[ii]
    lab = pd.DataFrame({"cust": custs[ci], "art": art}).merge(nb[["cust", "art"]].drop_duplicates().assign(y=1),
                                                             on=["cust", "art"], how="left").y.fillna(0).values
    F = {"cust": custs[ci], "art": art, "label": lab.astype(np.int8)}
    for src, CODE in (("true", TRUE), ("cnn", PRED)):
        for a in ATTRS: F[f"{src}_share_{a}"] = share[a][ci, CODE[a][art]]
    F["photo_sim"] = np.concatenate([np.einsum("ij,ij->i", P[ci[s:s + 500_000]], B["E"][B["erow"][art[s:s + 500_000]]])
                                     for s in range(0, len(ci), 500_000)])   # cosine: customer fingerprint vs product photo
    df = pd.DataFrame(F)
    log(f"{name}: {len(new):,} new products with photos | {len(custs):,} customers bought one | {len(df):,} pairs | "
        f"positives {df.label.mean():.2%}")
    return {"df": df, "custs": custs, "actual": actual, "new": new}

W = {"train1": build("train1", 15000, 40), "train2": build("train2", 15000, 40),
     "val": build("val", 10000), "test": build("test", N_TEST_CUST)}
train = pd.concat([W["train1"]["df"], W["train2"]["df"]], ignore_index=True)
WK = ("val", "test")

def X(d, src, sim):
    """Match features only: log share of the customer's past purchases with the product's class, per attribute (+ photo similarity)."""
    cols = [np.log(d[f"{src}_share_{a}"].values + 1e-3) for a in ATTRS]
    if sim: cols.append(d.photo_sim.values)
    return np.column_stack(cols).astype(np.float32)

per = {w: pd.DataFrame({"cust": W[w]["custs"]}) for w in WK}        # per-customer AP / hit, for bootstrap CIs
def evaluate(v, score_fn):
    out = {}
    for w in WK:
        mp, hit, ap, hits = rank_eval(W[w]["df"], score_fn(W[w]["df"]), W[w]["custs"], W[w]["actual"])
        per[w][v], per[w][v + " hit"] = ap, hits; out[w] = (mp, hit)
    return out

VERS = {"A: catalog labels": ("true", False), "B: CNN photo tags": ("cnn", False),
        "C: CNN photo tags + photo similarity": ("cnn", True), "D: catalog labels + photo similarity": ("true", True)}
MODELS = {"Logistic Regression (C=0.01)": 0.01, "Logistic Regression (C=1)": 1.0, "Gradient Boosted Trees": None}
rows, tuning = [], []
for v, (src, sim) in VERS.items():
    best = None
    for kname, C in MODELS.items():
        t = time.time(); Xt = X(train, src, sim)
        if C is not None:
            m = LogisticRegression(C=C, max_iter=2000).fit(Xt, train.label)
            f = lambda d, m=m, src=src, sim=sim: m.decision_function(X(d, src, sim))
        else:
            m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=200, subsample=0.8,
                                   subsample_freq=1, verbose=-1, random_state=0, n_jobs=10).fit(Xt, train.label)
            f = lambda d, m=m, src=src, sim=sim: m.predict_proba(X(d, src, sim))[:, 1]
        secs = time.time() - t
        vm = rank_eval(W["val"]["df"], f(W["val"]["df"]), W["val"]["custs"], W["val"]["actual"])[0]
        tuning.append({"Version": v, "Model": kname, "Val MAP@12": vm, "Train time (s)": secs})
        if best is None or vm > best[0]: best = (vm, kname, f, secs)
    vm, kname, f, secs = best; r = evaluate(v, f)
    rows.append({"Version": v, "Model (picked on validation)": kname, "Val MAP@12": r["val"][0], "Test MAP@12": r["test"][0],
                 "Test Hit@12": r["test"][1], "Train time (s)": secs})
    log(f"{v}: {kname} | val MAP@12 {r['val'][0]:.4f} | test MAP@12 {r['test'][0]:.4f} | test hit@12 {r['test'][1]:.3f}")
pd.DataFrame(tuning).round(5).to_csv(os.path.join(RES, "C_cold_start_tuning.csv"), index=False)
REFS = {"E: photo similarity only (no model)": lambda d: d.photo_sim.values,
        "Rule: attribute match, catalog labels (no model)": lambda d: X(d, "true", False).sum(1),
        "Rule: attribute match, CNN tags (no model)": lambda d: X(d, "cnn", False).sum(1),
        "Random order": lambda d: rng.random(len(d))}
for v, f in REFS.items():
    r = evaluate(v, lambda d, f=f: f(d) + rng.random(len(d)) * 1e-9)         # tiny jitter breaks ties at random
    rows.append({"Version": v, "Model (picked on validation)": "none", "Val MAP@12": r["val"][0], "Test MAP@12": r["test"][0],
                 "Test Hit@12": r["test"][1]})
    log(f"{v}: val MAP@12 {r['val'][0]:.4f} | test MAP@12 {r['test'][0]:.4f} | test hit@12 {r['test'][1]:.3f}")

# paired bootstrap over customers (test week; the validation week is reported as a second, independent week)
def boot(w, a, b=None, n=2000):
    x = per[w][a].values - (per[w][b].values if b else 0); idx = rng.integers(0, len(x), (n, len(x)))
    m = x[idx].mean(1); return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)
res = pd.DataFrame(rows)
ci = [boot("test", v) for v in res.Version]
res["Test MAP@12 95% CI low"], res["Test MAP@12 95% CI high"] = [c[1] for c in ci], [c[2] for c in ci]
res.round(5).to_csv(os.path.join(RES, "C_cold_start_results.csv"), index=False)
V = list(VERS); RL, RC = "Rule: attribute match, catalog labels (no model)", "Rule: attribute match, CNN tags (no model)"
comp = []
for a_, b_, q in [(V[1], V[0], "Photo tags instead of catalog labels (trained)"), (RC, RL, "Photo tags instead of catalog labels (no-model rule)"),
                  (V[2], V[0], "Photo tags + similarity vs catalog labels"), (V[2], V[1], "Adding photo similarity to photo tags"),
                  (V[3], V[0], "Adding photo similarity to catalog labels"), (V[1], "Random order", "Photo tags vs random order")]:
    row = {"Comparison": q, "A": a_, "B": b_}
    for w in WK:
        d, lo, hi = boot(w, a_, b_)
        row.update({f"{w}: MAP@12 difference (A - B)": d, f"{w}: 95% CI low": lo, f"{w}: 95% CI high": hi,
                    f"{w}: relative to B": d / per[w][b_].mean(), f"{w}: clear (CI excludes 0)": lo > 0 or hi < 0})
    comp.append(row)
comp = pd.DataFrame(comp); comp.round(5).to_csv(os.path.join(RES, "C_cold_start_comparisons.csv"), index=False)
log("\n" + res.round(4).to_string(index=False))
log("\n" + comp[["Comparison"] + [c for c in comp.columns if c.startswith(("val:", "test:"))]].round(4).to_string(index=False))
T = W["test"]

# how good are the CNN tags on this week's new products?
new = T["new"]
acc = pd.DataFrame([{"Attribute": a, "Classes": len(CL[a]), "CNN tag accuracy on test-week new products": (PRED[a][new] == TRUE[a][new]).mean(),
                     "Majority-class accuracy": pd.Series(TRUE[a][new]).value_counts(normalize=True).iloc[0]} for a in ATTRS])
acc.round(4).to_csv(os.path.join(RES, "C_cnn_tag_accuracy_new_products.csv"), index=False); log("\n" + acc.round(3).to_string(index=False))

# ---------------- optional: at-risk customers (churn model trained on an earlier snapshot, no test-week data) ----------------
s0 = day("2020-08-19"); h0 = history(B, s0)
pool = h0.cust.unique(); pool = np.sort(rng.choice(pool, min(120000, len(pool)), replace=False))
f0, _, _ = customer_features(B, h0, s0, pool)
for c in ["share_ladieswear", "share_baby_children", "share_menswear", "share_sport", "share_divided"]:
    if c not in f0: f0[c] = 0.0
fut = B["tx"][(B["tx"].day >= s0) & (B["tx"].day < s0 + 28)].cust.unique()
y0 = np.isin(f0.cust.values, fut).astype(int)          # returns within 4 weeks (Aug 19 - Sep 15, before the test week)
CF = [c for c in f0.columns if c not in ("cust",)]
cut = rng.random(len(f0)) < 0.8
cm_ = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, verbose=-1, random_state=0)
cm_.fit(f0.loc[cut, CF], y0[cut])
auc0 = roc_auc_score(y0[~cut], cm_.predict_proba(f0.loc[~cut, CF])[:, 1])
thr = np.quantile(cm_.predict_proba(f0[CF])[:, 1], 1 / 3)            # bottom third of predicted return = "at risk"
ws = day(WEEKS["test"][0]); ft, _, _ = customer_features(B, history(B, ws), ws, T["custs"])
risk = cm_.predict_proba(ft.reindex(columns=CF, fill_value=0))[:, 1] < thr
r2 = [{"Group": g, "Customers": int(mask.sum()), **{v: per["test"].loc[mask, v].mean() for v in res.Version}}
      for g, mask in (("At risk (bottom third of predicted return)", risk), ("Other customers", ~risk))]
r2 = pd.DataFrame(r2); r2.round(5).to_csv(os.path.join(RES, "C_at_risk_map.csv"), index=False)
log(f"\nchurn model (snapshot Aug 19, label = returns by Sep 15): held-out AUC {auc0:.3f}; "
    f"{risk.mean():.0%} of test new-product buyers were flagged at risk\n" + r2.round(4).to_string(index=False))

# ---------------- charts ----------------
plt = style()
r = res.copy(); fig, ax = plt.subplots(figsize=(9.2, 4.4)); yy = np.arange(len(r))
photo = lambda v: v.startswith(("B", "C", "D", "E")) or "CNN" in v
col = [GRAYB if v == "Random order" else ORANGE if photo(v) else BLUE for v in r.Version]
ax.barh(yy, r["Test MAP@12"], color=col, height=0.6)
ax.errorbar(r["Test MAP@12"], yy, xerr=[r["Test MAP@12"] - r["Test MAP@12 95% CI low"], r["Test MAP@12 95% CI high"] - r["Test MAP@12"]],
            fmt="none", ecolor=INK, elinewidth=1, capsize=3)
for y_, (x, v) in enumerate(zip(r["Test MAP@12 95% CI high"], r["Test MAP@12"])):
    ax.text(x + r["Test MAP@12"].max() * 0.015, y_, f"{v:.4f}", va="center", fontsize=9.5, color=INK)
ax.set_yticks(yy); ax.set_yticklabels(r.Version); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
ax.set_xlim(0, r["Test MAP@12 95% CI high"].max() * 1.18)
ax.set_xlabel(f"MAP@12, Sep 16–22: all {len(T['new'])} new products ranked (lines: 95% CI)")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=BLUE, label="catalog labels only"), Patch(color=ORANGE, label="uses the product photo"),
                   Patch(color=GRAYB, label="random")], loc="lower right", fontsize=8.5)
save_fig(plt, "C_cold_start_map.png", "New products: photo similarity is the strongest signal; photo tags ≈ catalog labels")
fig, ax = plt.subplots(figsize=(7.5, 3.4)); yy = np.arange(len(acc))
ax.barh(yy - 0.18, acc["CNN tag accuracy on test-week new products"], height=0.36, color=ORANGE, label="CNN tag accuracy")
ax.barh(yy + 0.18, acc["Majority-class accuracy"], height=0.36, color=GRAYB, label="Always guess the most common class")
for y_, v in zip(yy, acc["CNN tag accuracy on test-week new products"]): ax.text(v + 0.01, y_ - 0.18, f"{v:.0%}", va="center", fontsize=9, color=INK)
ax.set_yticks(yy); ax.set_yticklabels([{"index_group": "who it's for"}.get(a, a.replace("_", " ")) for a in acc.Attribute]); ax.invert_yaxis()
ax.set_xlim(0, 1.08); ax.grid(axis="y", visible=False); ax.set_xlabel("Accuracy on the new products of the test week")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8.5)
save_fig(plt, "C_tag_accuracy_new.png", "How often the photo model gets a brand-new product's tags right")
log("done")
