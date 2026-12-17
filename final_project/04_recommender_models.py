"""
04 - Purchase-history recommender (Part B): "will this customer buy this item next week?"

Time split (no leakage): for each target week, features and candidates use ONLY earlier transactions.
  train weeks Aug 26-Sep 1 and Sep 2-8 (every buyer with purchase history), validation Sep 9-15 (20,000 buyers,
  used for tuning and early stopping), test Sep 16-22 (every buyer who has purchase history).
Candidates (about 50 per customer): items they bought in the last 4 weeks, last week's 24 best-sellers,
  best-sellers of product types linked to their recent types by basket rules (03), and the 12 items whose
  CNN style fingerprint (02) is closest to the customer's average fingerprint.
Features: customer (recency, frequency, spend, online share, age, club, category shares, favourite group),
  item (price, popularity last week/month, age, true H&M attributes), pair (bought before, days since,
  share of the customer's purchases with the same type/colour/pattern/index/group, basket-rule lift,
  cosine similarity of style fingerprints, candidate source).
Imbalance: negatives downsampled to 4 per positive for training, plus class weights.
Models: Logistic Regression, Decision Tree, Random Forest, Gradient Boosted Trees (LightGBM), PyTorch MLP;
  each tuned by random/grid search on validation MAP@12.
Evaluation on the test week: accuracy, precision, recall, F1, ROC-AUC, confusion matrix (pairs, threshold 0.5),
  and ranking quality MAP@12 / hit rate@12 vs the "last week's best-sellers" baseline.
"""
import os, json, time
import numpy as np, pandas as pd
import lightgbm as lgb   # import before torch (macOS OpenMP clash)
import torch, torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from common import *
from recsys import *

# one thread: with LightGBM's OpenMP runtime also loaded, torch's multi-threaded CPU ops can deadlock on macOS;
# the MLP is small, so single-threaded training is still quick
torch.set_num_threads(1); torch.manual_seed(0)
rng = np.random.default_rng(42)
B = load(); A_ = B["arts"]; N_ART = len(A_); TYPES = A_.product_type_name.values
IG = ["share_ladieswear", "share_baby_children", "share_menswear", "share_sport", "share_divided"]

def by_art(s, fill=np.nan):
    x = np.full(N_ART, fill, np.float32); x[s.index.values] = s.values; return x

def build_week(name, n_cust=None):
    ws, we = day(WEEKS[name][0]), day(WEEKS[name][1])
    hist = history(B, ws); tw = B["tx"][(B["tx"].day >= ws) & (B["tx"].day <= we)]
    buyers = tw.cust.unique(); custs = np.intersect1d(buyers, hist.cust.unique())
    if n_cust and len(custs) > n_cust: custs = np.sort(rng.choice(custs, n_cust, replace=False))
    actual = tw[tw.cust.isin(custs)].groupby("cust").art.apply(set).to_dict()
    last7 = hist[hist.day >= ws - 7]; pop7 = last7.art.value_counts(); top = pop7.index.values[:24]
    cf, P, loc = customer_features(B, hist, ws, custs)
    C = [pd.DataFrame({"cust": np.repeat(custs, len(top)), "art": np.tile(top, len(custs)), "src_pop": 1})]
    h28 = hist[(hist.day >= ws - 28) & hist.cust.isin(custs)].sort_values("day", ascending=False).drop_duplicates(["cust", "art"])
    C.append(h28.groupby("cust").head(12)[["cust", "art"]].assign(src_rep=1))
    R = B["rules"]; R = R[(R.lift >= 1.5) & (R.confidence >= 0.03)].sort_values("lift", ascending=False).groupby("antecedent").head(3)
    rt = pd.DataFrame({"cust": h28.cust.values, "antecedent": TYPES[h28.art.values]}).drop_duplicates()
    cons = rt.merge(R, on="antecedent").sort_values("lift", ascending=False).drop_duplicates(["cust", "consequent"]).groupby("cust").head(3)
    bytype = pd.DataFrame({"art": pop7.index.values, "consequent": TYPES[pop7.index.values]}).groupby("consequent").head(3)
    C.append(cons[["cust", "consequent"]].merge(bytype, on="consequent")[["cust", "art"]].groupby("cust").head(8).assign(src_rule=1))
    active = pop7.index.values[B["erow"][pop7.index.values] >= 0]; EA = B["E"][B["erow"][active]]
    has_p = np.linalg.norm(P, axis=1) > 0                     # customers with at least one photographed purchase
    cp, Pp = custs[has_p], P[has_p]
    for i in range(0, len(cp), 2000):
        S = Pp[i:i + 2000] @ EA.T; k = np.argpartition(-S, 12, axis=1)[:, :12]
        C.append(pd.DataFrame({"cust": np.repeat(cp[i:i + 2000], 12), "art": active[k].ravel(), "src_emb": 1}))
    cand = pd.concat(C).fillna(0).groupby(["cust", "art"], as_index=False).max()
    bought = tw[tw.cust.isin(custs)][["cust", "art"]].drop_duplicates().assign(label=1)
    cand = cand.merge(bought, on=["cust", "art"], how="left").fillna({"label": 0})
    # ---- features ----
    Aa = cand.art.values; h28a = hist[hist.day >= ws - 28]   # (left merges below keep row order)
    cand["item_price"] = by_art(h28a.groupby("art").price.mean())[Aa]
    cand["pop7"] = by_art(pop7, 0)[Aa]; cand["pop28"] = by_art(h28a.art.value_counts(), 0)[Aa]
    cand["pop_trend"] = cand.pop7 / (cand.pop28 / 4 + 1); cand["item_age"] = ws - A_.first_sale_day.values[Aa]
    for col, s in [("product_type_name", "type"), ("product_group_name", "group"), ("colour_group_name", "colour"),
                   ("graphical_appearance_name", "pattern"), ("index_group_name", "index"), ("garment_group_name", "garment")]:
        cand[f"c_{s}"] = B[f"code_{col}"][Aa]
    for c in IG:
        if c not in cf: cf[c] = 0.0
    cand = cand.merge(cf, on="cust", how="left")
    hb = hist[hist.cust.isin(custs)].groupby(["cust", "art"]).agg(n_bought=("day", "size"), last=("day", "max")).reset_index()
    cand = cand.merge(hb, on=["cust", "art"], how="left")
    cand["n_bought"] = cand.n_bought.fillna(0); cand["days_since_bought"] = (ws - cand.pop("last")).fillna(999)
    for col, s in [("product_type_name", "type"), ("colour_group_name", "colour"), ("graphical_appearance_name", "pattern"),
                   ("index_group_name", "index"), ("product_group_name", "group")]:
        v = B[f"code_{col}"]; cand[f"share_{s}"] = share_feature(hist, custs, v[Aa], v, f"share_{s}", cand)
    cand["rule_lift"] = rule_lift_feature(B, hist, ws, custs, TYPES[Aa], cand)
    cand["cos"] = cosine_feature(B, P, loc, cand)
    cand["price_ratio"] = cand.item_price / cand.avg_price
    assert (cand.art.values == Aa).all()
    for c in cand.columns:
        if c not in ("cust", "art") and cand[c].dtype.kind == "f": cand[c] = cand[c].astype(np.float32)
    cov = cand.label.sum() / sum(len(v) for v in actual.values())   # share of (customer, item) purchases among candidates
    log(f"{name}: {len(custs):,} customers ({len(buyers)-len(np.intersect1d(buyers, hist.cust.unique())):,} buyers had no history) | "
        f"{len(cand):,} candidate pairs ({len(cand)/len(custs):.0f}/customer) | positives {cand.label.mean():.2%} | "
        f"share of purchases covered by candidates {cov:.1%}")
    return {"pairs": cand, "custs": custs, "actual": actual, "pop": list(top), "tw": tw, "hist_custs": hist.cust.unique()}

W = {"train1": build_week("train1"), "train2": build_week("train2"),
     "val": build_week("val", 20000), "test": build_week("test")}

FEATS = ["src_pop", "src_rep", "src_rule", "src_emb", "item_price", "pop7", "pop28", "pop_trend", "item_age",
         "c_type", "c_group", "c_colour", "c_pattern", "c_index", "c_garment", "recency", "frequency", "n_visits",
         "spend", "avg_price", "online_share", "n_types"] + IG + [
         "fav_group", "age", "club", "fnf", "fn", "active", "n_bought", "days_since_bought", "share_type",
         "share_colour", "share_pattern", "share_index", "share_group", "rule_lift", "cos", "price_ratio"]
CAT = ["c_type", "c_group", "c_colour", "c_pattern", "c_index", "c_garment", "fav_group", "club", "fnf"]
NUM = [f for f in FEATS if f not in CAT]

train = pd.concat([W["train1"]["pairs"], W["train2"]["pairs"]], ignore_index=True)
pos = train[train.label == 1]; neg = train[train.label == 0].sample(n=min(4 * len(pos), (train.label == 0).sum()), random_state=0)
train = pd.concat([pos, neg]).sample(frac=1, random_state=0).reset_index(drop=True)
val, test = W["val"]["pairs"], W["test"]["pairs"]
log(f"training pairs after downsampling: {len(train):,} ({train.label.mean():.0%} positive) | val {len(val):,} | test {len(test):,}")

# design matrices: trees use raw features (NaN allowed); LR / MLP use filled + scaled numeric + one-hot of small categoricals
med = train[NUM].median()
def lin_X(df):
    X = df[NUM].fillna(med).copy(); X["cos"] = df["cos"].fillna(0)
    for c, k in [("c_index", 6), ("c_group", 20), ("club", 4), ("fnf", 4)]:
        for v in range(k): X[f"{c}_{v}"] = (df[c].values == v).astype(np.float32)
    return X.values.astype(np.float32)
sc = StandardScaler().fit(lin_X(train))
Xtr_l, Xva_l, Xte_l = (sc.transform(lin_X(d)).astype(np.float32) for d in (train, val, test))
Xtr_t, Xva_t, Xte_t = (d[FEATS].astype(np.float32) for d in (train, val, test))
ytr, yva, yte = (d.label.values.astype(int) for d in (train, val, test))

def val_map(p): return rank_eval(val, p, W["val"]["custs"], W["val"]["actual"])[0]
FULL = {"tr_l": Xtr_l, "va_l": Xva_l, "te_l": Xte_l, "tr_t": Xtr_t, "va_t": Xva_t, "te_t": Xte_t}
CNN_COLS = ["cos", "src_emb"]                                          # the only inputs that come from the photo model
def blank_cnn(D):
    out = {k: v.copy() for k, v in D.items()}; li = [NUM.index(c) for c in CNN_COLS]
    for k in ("tr_l", "va_l", "te_l"): out[k][:, li] = 0.0
    for k in ("tr_t", "va_t", "te_t"): out[k][CNN_COLS] = 0.0
    return out

class MLP(nn.Module):
    def __init__(s, d, layers, drop):
        super().__init__(); L, prev = [], d
        for h in layers: L += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(drop)]; prev = h
        s.net = nn.Sequential(*L, nn.Linear(prev, 1))
    def forward(s, x): return s.net(x).squeeze(1)

def fit(kind, p, D=None):
    D = D or FULL; t = time.time()
    if kind == "Logistic Regression":
        m = LogisticRegression(C=p["C"], max_iter=1000, class_weight="balanced").fit(D["tr_l"], ytr)
        f = lambda X: m.predict_proba(X)[:, 1]; return f, "lin", time.time() - t, m
    if kind == "Decision Tree":
        m = DecisionTreeClassifier(class_weight="balanced", random_state=0, **p).fit(D["tr_t"], ytr)
        return (lambda X: m.predict_proba(X)[:, 1]), "tree", time.time() - t, m
    if kind == "Random Forest":
        m = RandomForestClassifier(class_weight="balanced", n_jobs=-1, random_state=0, **p).fit(D["tr_t"], ytr)
        return (lambda X: m.predict_proba(X)[:, 1]), "tree", time.time() - t, m
    if kind == "Gradient Boosted Trees":
        cat = [c for c in CAT if c in FEATS] if p["cat"] else "auto"     # "auto" on float columns = codes used as numbers
        m = lgb.LGBMClassifier(n_estimators=1000, learning_rate=p["lr"], num_leaves=p["leaves"], min_child_samples=100,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.8, is_unbalance=True, cat_smooth=50,
                               min_data_per_group=200, cat_l2=10, verbose=-1, random_state=0, n_jobs=10,
                               metric="auc")   # only AUC: default log-loss on unbalanced validation data stops training after ~1 tree
        m.fit(D["tr_t"], ytr, eval_set=[(D["va_t"], yva)], categorical_feature=cat,
              callbacks=[lgb.early_stopping(50, verbose=False)])
        log(f"    GBT {p}: {m.best_iteration_} trees")
        return (lambda X: m.predict_proba(X)[:, 1]), "tree", time.time() - t, m
    # PyTorch MLP
    torch.manual_seed(0)
    net = MLP(D["tr_l"].shape[1], p["layers"], p["drop"])
    opt = (torch.optim.Adam(net.parameters(), lr=p["lr"]) if p["opt"] == "adam"
           else torch.optim.SGD(net.parameters(), lr=p["lr"], momentum=0.9, nesterov=True))
    Xt, yt = torch.from_numpy(D["tr_l"]), torch.from_numpy(ytr.astype(np.float32)); Xv = torch.from_numpy(D["va_l"])
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - ytr.mean()) / ytr.mean()))
    best, best_state, bad = -1, None, 0
    for ep in range(p["epochs"]):
        net.train(); perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), p["bs"]):
            b = perm[i:i + p["bs"]]; opt.zero_grad(); lossf(net(Xt[b]), yt[b]).backward(); opt.step()
        net.eval()
        with torch.no_grad(): auc = roc_auc_score(yva, net(Xv).numpy())
        if auc > best: best, bad, best_state = auc, 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 2: break
    net.load_state_dict(best_state); net.eval()
    def f(X):
        with torch.no_grad(): return torch.sigmoid(net(torch.from_numpy(X))).numpy()
    return f, "lin", time.time() - t, net

GRID = {"Logistic Regression": [{"C": c} for c in (0.01, 0.1, 1.0)],
        "Decision Tree": [{"max_depth": d, "min_samples_leaf": l} for d in (6, 10, 14) for l in (100, 500)],
        "Random Forest": [{"n_estimators": 200, "max_depth": 12, "min_samples_leaf": 50, "max_features": "sqrt"},
                          {"n_estimators": 300, "max_depth": 18, "min_samples_leaf": 50, "max_features": "sqrt"},
                          {"n_estimators": 200, "max_depth": 18, "min_samples_leaf": 20, "max_features": 0.3}],
        "Gradient Boosted Trees": [{"lr": 0.05, "leaves": l, "cat": c} for l in (15, 31, 63) for c in (False, True)]
                                  + [{"lr": 0.1, "leaves": 31, "cat": False}],
        "Neural Network (PyTorch MLP)": [
            {"opt": "adam", "lr": 1e-3, "bs": 1024, "layers": [128, 64], "drop": 0.2, "epochs": 15},
            {"opt": "adam", "lr": 3e-3, "bs": 4096, "layers": [256, 128, 64], "drop": 0.3, "epochs": 15},
            {"opt": "sgd", "lr": 0.02, "bs": 1024, "layers": [128, 64], "drop": 0.2, "epochs": 15},
            {"opt": "sgd", "lr": 0.05, "bs": 4096, "layers": [256, 128, 64], "drop": 0.1, "epochs": 15},
            {"opt": "adam", "lr": 1e-3, "bs": 512, "layers": [256, 128], "drop": 0.3, "epochs": 15}]}
tuning, BEST = [], {}
for kind, grid in GRID.items():
    best = None
    for p in grid:
        f, mode, secs, m = fit(kind, p); pv = f(Xva_l if mode == "lin" else Xva_t)
        vm = val_map(pv); tuning.append({"Model": kind, "Params": json.dumps(p), "Val MAP@12": vm,
                                         "Val ROC-AUC": roc_auc_score(yva, pv), "Train time (s)": secs})
        if best is None or vm > best[0]: best = (vm, p, f, mode, secs, m)
    BEST[kind] = best; log(f"tuned {kind}: {best[1]} -> val MAP@12 {best[0]:.4f}")
pd.DataFrame(tuning).round(5).to_csv(os.path.join(RES, "B_rec_tuning.csv"), index=False)

# ---------------- test week ----------------
T = W["test"]; tcust, tact = T["custs"], T["actual"]
all_buyers = T["tw"].cust.unique(); cold = np.setdiff1d(all_buyers, tcust)
cold_act = T["tw"][T["tw"].cust.isin(cold)].groupby("cust").art.apply(set)
ap_cold_pop = np.array([apk(cold_act[c], T["pop"]) for c in cold])          # new customers: best-sellers only
pop_ap = np.array([apk(tact[c], T["pop"]) for c in tcust]); pop_hit = np.array([len(set(T["pop"][:12]) & tact[c]) > 0 for c in tcust])
rows = [{"Model": "Baseline: last week's best-sellers", "MAP@12": pop_ap.mean(), "Hit@12": pop_hit.mean(),
         "MAP@12 (all buyers incl. new customers)": (pop_ap.sum() + ap_cold_pop.sum()) / len(all_buyers)}]
per_cust = pd.DataFrame({"cust": tcust, "ap_pop": pop_ap, "hit_pop": pop_hit})
cms_ = {}; scores = {}
for kind, (vm, p, f, mode, secs, m) in BEST.items():
    pt = f(Xte_l if mode == "lin" else Xte_t); scores[kind] = pt
    mp, hit, ap, hits = rank_eval(test, pt, tcust, tact, fill=T["pop"])
    rows.append({"Model": kind, **clf_metrics(yte, pt), "MAP@12": mp, "Hit@12": hit,
                 "MAP@12 (all buyers incl. new customers)": (ap.sum() + ap_cold_pop.sum()) / len(all_buyers),
                 "Train time (s)": secs, "Params": json.dumps(p)})
    cms_[kind] = confusion_matrix(yte, (pt >= 0.5).astype(int)); per_cust[f"ap_{kind}"] = ap; per_cust[f"hit_{kind}"] = hits
    log(f"TEST {kind}: MAP@12 {mp:.4f} | hit@12 {hit:.3f} | AUC {rows[-1]['ROC-AUC']:.3f} | F1 {rows[-1]['F1']:.3f}")
# ablation on the model picked by validation MAP: (1) same candidates, photo-model features blanked;
# (2) no photo input at all: also drop candidates that only the photo-similarity source proposed
best_kind = max(BEST, key=lambda k: BEST[k][0])
NO = blank_cnn(FULL); f, mode, secs, m = fit(best_kind, BEST[best_kind][1], NO); pt_no = f(NO["te_l"] if mode == "lin" else NO["te_t"])
only_emb = (test.src_emb == 1) & (test.src_rep == 0) & (test.src_pop == 0) & (test.src_rule == 0)
for lab_, keep in ((f"{best_kind} without CNN style features (ablation)", np.ones(len(test), bool)),
                   (f"{best_kind} without any photo input (ablation: no CNN features, no look-alike candidates)", ~only_emb.values)):
    mp, hit, ap, _ = rank_eval(test[keep], pt_no[keep], tcust, tact, fill=T["pop"])
    rows.append({"Model": lab_, "MAP@12": mp, "Hit@12": hit, "MAP@12 (all buyers incl. new customers)": (ap.sum() + ap_cold_pop.sum()) / len(all_buyers),
                 "Train time (s)": secs}); per_cust[f"ap_{lab_}"] = ap
    log(f"TEST {lab_}: MAP@12 {mp:.4f} | hit@12 {hit:.3f}")
# paired bootstrap: full model vs each ablation, and vs the best-seller baseline
brs = np.random.default_rng(0); idx = brs.integers(0, len(tcust), (2000, len(tcust))); boots = []
for other in [c for c in per_cust.columns if c.startswith("ap_") and c != f"ap_{best_kind}"]:
    x = per_cust[f"ap_{best_kind}"].values - per_cust[other].values; bm = x[idx].mean(1)
    boots.append({"Comparison": f"{best_kind} minus {other[3:]}", "MAP@12 difference": x.mean(),
                  "95% CI low": np.percentile(bm, 2.5), "95% CI high": np.percentile(bm, 97.5)})
boots = pd.DataFrame(boots); boots.round(5).to_csv(os.path.join(RES, "B_rec_bootstrap.csv"), index=False)
log("\n" + boots.round(4).to_string(index=False))
res = pd.DataFrame(rows); res.round(5).to_csv(os.path.join(RES, "B_rec_results.csv"), index=False)
log("\n" + res.drop(columns=["Params"], errors="ignore").round(4).to_string(index=False))
per_cust.to_parquet(os.path.join(DATA, "B_test_customer_ap.parquet"), index=False)
pd.DataFrame([{"Model": k, "TN": c[0, 0], "FP": c[0, 1], "FN": c[1, 0], "TP": c[1, 1]} for k, c in cms_.items()]).to_csv(
    os.path.join(RES, "B_confusion_matrices.csv"), index=False)
src = test.assign(s=scores[best_kind]).sort_values(["cust", "s"], ascending=[True, False]).groupby("cust").head(12)
srcs = pd.DataFrame({k: [test[k].mean(), src[k].mean(), test.loc[test.label == 1, k].mean()] for k in ["src_rep", "src_pop", "src_rule", "src_emb"]},
                    index=["share of candidates", "share of top-12 recommendations", "share of actual purchases found"]).T
srcs.round(3).to_csv(os.path.join(RES, "B_candidate_sources.csv")); log("\ncandidate sources:\n" + srcs.round(3).to_string())

# ---------------- charts ----------------
plt = style()
r = res.dropna(subset=["MAP@12"]).copy(); r = r[~r.Model.str.contains("ablation")]
fig, ax = plt.subplots(figsize=(8.5, 3.8)); yy = np.arange(len(r))
ax.barh(yy, r["MAP@12"], color=[GRAYB if "Baseline" in m else BLUE for m in r.Model], height=0.6)
for y_, v in zip(yy, r["MAP@12"]): ax.text(v + r["MAP@12"].max() * 0.01, y_, f"{v:.4f}", va="center", fontsize=9.5, color=INK)
ax.set_yticks(yy); ax.set_yticklabels(r.Model.str.replace(" (PyTorch MLP)", " (MLP)")); ax.invert_yaxis()
ax.set_xlim(0, r["MAP@12"].max() * 1.15); ax.grid(axis="y", visible=False); ax.set_xlabel("MAP@12 on the test week (Sep 16–22, 2020)")
base_map = res.loc[res.Model.str.startswith("Baseline"), "MAP@12"].item()
save_fig(plt, "B_map12.png", f"Personalised ranking beats last week's best-sellers {res.loc[res.Model == best_kind, 'MAP@12'].item() / base_map:.0f}x on MAP@12")
imp_kind = best_kind if best_kind in ("Random Forest", "Gradient Boosted Trees", "Decision Tree") else "Random Forest"
gm = BEST[imp_kind][5]
imp = pd.Series(gm.booster_.feature_importance("gain") if imp_kind == "Gradient Boosted Trees" else gm.feature_importances_,
                index=FEATS).sort_values()
imp = imp / imp.sum() * 100                                            # share of total importance, %
imp.round(2).rename("Importance (%)").to_csv(os.path.join(RES, "B_feature_importance.csv"))
imp = imp.tail(15)
NICE = {"days_since_bought": "days since customer last bought this item", "pop7": "item's sales last week",
        "src_rep": "customer bought it in the last 4 weeks", "c_type": "product type", "pop28": "item's sales last 4 weeks",
        "n_bought": "times customer bought this item", "age": "customer age", "cos": "photo similarity to customer's style (CNN)",
        "recency": "days since customer's last purchase", "pop_trend": "item's sales trend", "share_index": "customer's share in item's index group",
        "price_ratio": "item price vs customer's usual price", "online_share": "customer's share of online purchases",
        "share_type": "customer's share of this product type", "item_age": "days since the item launched", "src_emb": "proposed by photo look-alike search",
        "share_colour": "customer's share of this colour", "share_pattern": "customer's share of this pattern", "share_group": "customer's share of this product group",
        "rule_lift": "basket-rule lift from customer's recent types", "item_price": "item price", "frequency": "customer's purchases (12 weeks)",
        "spend": "customer's spend (12 weeks)", "avg_price": "customer's average price", "n_visits": "customer's shopping days (12 weeks)",
        "c_colour": "colour", "c_garment": "garment group", "c_group": "product group", "c_pattern": "pattern", "c_index": "index group",
        "src_pop": "in last week's top 24", "src_rule": "proposed by basket rules", "n_types": "customer's distinct product types",
        "fav_group": "customer's favourite product group", "club": "club member status", "fnf": "fashion-news frequency", "fn": "fashion-news flag",
        "active": "active flag"}
fig, ax = plt.subplots(figsize=(9, 4.8)); ax.barh([NICE.get(i, i) for i in imp.index], imp.values,
                                                  color=[ORANGE if i in ("cos", "src_emb") else BLUE for i in imp.index])
ax.set_xlabel("Share of total feature importance (%)"); ax.grid(axis="y", visible=False)
save_fig(plt, "B_feature_importance.png", f"What the {imp_kind} relies on (orange = photo-model features)")
plot_cm(plt, cms_[best_kind], ["Not bought", "Bought"], f"{best_kind}: test pairs at threshold 0.5", "B_cm_best.png")
log(f"model picked on validation: {best_kind} | done")
