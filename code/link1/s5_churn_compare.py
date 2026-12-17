"""
Link 1, step 5: does adding photo-based taste features improve churn prediction?

Same target, preprocessing, models and hyperparameters as code/tabular_analysis.py,
but on all 737,783 customers (80/20 split, same seed) so that small differences
can be measured. Every model is trained on identical customers with and
without the new features.

Experiments
  A. All five models x {Baseline, + team CNN photo features, + ResNet-50 photo features}
  B. Control (gradient boosted trees): do photos add anything beyond H&M's own
     catalog labels? {+ catalog, + catalog & CNN, + catalog & ResNet}
  C. Robustness (gradient boosted trees): 5-fold cross-validation of the AUC gain.
  (What each feature family adds on its own: see s5b_feature_families.py.)
Uncertainty: paired Poisson bootstrap (500 draws) of the AUC difference on the test set.

Outputs: figures/link1/*.csv, figures/link1/*.png
"""
import os, time, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import torch, torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
L1 = os.path.join(ROOT, "final_data", "link1")
FIG = os.path.join(ROOT, "figures", "link1"); os.makedirs(FIG, exist_ok=True)
torch.set_num_threads(os.cpu_count())
T0 = time.time()
def log(*a): print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)

# ---------- data ----------
df = pd.read_csv(os.path.join(ROOT, "final_data", "tabular_customer_churn.csv"))
cf = pd.read_parquet(os.path.join(L1, "customer_features.parquet")).fillna(0)
y = df["buys_again_30d"].values
X = df.drop(columns=["customer_id", "buys_again_30d"])
X = pd.get_dummies(X, columns=["club_member_status", "fashion_news_frequency", "favourite_product_group"], dtype=float)
X["age"] = X["age"].fillna(X["age"].median())
X["avg_days_between_visits"] = X["avg_days_between_visits"].fillna(X["first_purchase_days"].max())
X = X.fillna(0)
BASE = list(X.columns)
X = pd.concat([X, cf], axis=1).astype(np.float32)
GROUP = {p: [c for c in cf.columns if c.startswith(p + "_")] for p in ("cnn", "rn", "cat")}
SETS = {"Baseline": [], "+ Team CNN photos": ["cnn"], "+ ResNet-50 photos": ["rn"],
        "+ Catalog labels": ["cat"], "+ Catalog + Team CNN": ["cat", "cnn"], "+ Catalog + ResNet-50": ["cat", "rn"]}
def cols(s): return BASE + sum((GROUP[g] for g in SETS[s]), [])

tr, te = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=42)
yte = y[te]
log(f"{len(y):,} customers | {len(BASE)} baseline features | positive rate {y.mean():.1%} | test {len(te):,}")


# ---------- models (same settings as tabular_analysis.py) ----------
class MLP(nn.Module):
    def __init__(s, d):
        super().__init__()
        s.net = nn.Sequential(nn.Linear(d, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
                              nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1))
    def forward(s, x): return s.net(x).squeeze(1)

def fit_predict(model, Xtr, ytr, Xte):
    if model == "Gradient Boosted Trees":
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced", random_state=42)
        return m.fit(Xtr, ytr), m.predict_proba(Xte)[:, 1]
    if model == "Random Forest":
        m = RandomForestClassifier(n_estimators=300, max_depth=14, min_samples_leaf=20, class_weight="balanced",
                                   n_jobs=-1, random_state=42)
        return m.fit(Xtr, ytr), m.predict_proba(Xte)[:, 1]
    if model == "Decision Tree":
        m = DecisionTreeClassifier(max_depth=8, min_samples_leaf=50, class_weight="balanced", random_state=42)
        return m.fit(Xtr, ytr), m.predict_proba(Xte)[:, 1]
    sc = StandardScaler().fit(Xtr); Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    if model == "Logistic Regression":
        m = LogisticRegression(max_iter=2000, class_weight="balanced")
        return m.fit(Xtr, ytr), m.predict_proba(Xte)[:, 1]
    torch.manual_seed(42)
    Xt, yt = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr, dtype=torch.float32)
    net = MLP(Xt.shape[1]); opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - ytr.mean()) / ytr.mean()))
    for ep in range(20):
        net.train(); perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 512):
            b = perm[i:i + 512]; opt.zero_grad(); lossf(net(Xt[b]), yt[b]).backward(); opt.step()
    net.eval()
    with torch.no_grad():
        return net, torch.sigmoid(net(torch.tensor(Xte, dtype=torch.float32))).numpy()

def metrics(yt, p):
    pred = (p >= 0.5).astype(int)
    return {"Accuracy": accuracy_score(yt, pred), "Precision": precision_score(yt, pred), "Recall": recall_score(yt, pred),
            "F1": f1_score(yt, pred), "AUC": roc_auc_score(yt, p)}

def boot_delta(yt, p0, p1, B=500, seed=0):
    """Paired Poisson bootstrap of AUC(p1) - AUC(p0) on the same test customers."""
    rng = np.random.default_rng(seed)
    prep = [np.unique(p, return_inverse=True) for p in (p0, p1)]
    d = []
    for _ in range(B):
        w = rng.poisson(1.0, len(yt)).astype(np.float64); a = []
        for u, inv in prep:
            pos = np.bincount(inv, w * yt, len(u)); neg = np.bincount(inv, w * (1 - yt), len(u))
            a.append((pos * (np.cumsum(neg) - neg + 0.5 * neg)).sum() / (pos.sum() * neg.sum()))
        d.append(a[1] - a[0])
    return np.percentile(d, [2.5, 97.5])


# ---------- A: all five models, with vs without photo features ----------
MODELS = ["Logistic Regression", "Decision Tree", "Random Forest", "Gradient Boosted Trees", "Neural Network (MLP)"]
rows, preds, fitted = [], {}, {}
for model in MODELS:
    for s in ["Baseline", "+ Team CNN photos", "+ ResNet-50 photos"]:
        c = cols(s); t = time.time()
        m, p = fit_predict(model, X.iloc[tr][c].values, y[tr], X.iloc[te][c].values)
        preds[(model, s)] = p
        if model == "Gradient Boosted Trees": fitted[(model, s)] = m   # keep only what part D needs
        rows.append({"Model": model, "Features": s, "n_features": len(c), **metrics(yte, p), "Train time (s)": time.time() - t})
        log(f"{model:24s} {s:22s} AUC {rows[-1]['AUC']:.4f}  F1 {rows[-1]['F1']:.4f}")
        del m

# ---------- B: control vs catalog labels (GBT) ----------
for s in ["+ Catalog labels", "+ Catalog + Team CNN", "+ Catalog + ResNet-50"]:
    c = cols(s); t = time.time(); model = "Gradient Boosted Trees"
    m, p = fit_predict(model, X.iloc[tr][c].values, y[tr], X.iloc[te][c].values)
    preds[(model, s)] = p; fitted[(model, s)] = m
    rows.append({"Model": model, "Features": s, "n_features": len(c), **metrics(yte, p), "Train time (s)": time.time() - t})
    log(f"{model:24s} {s:22s} AUC {rows[-1]['AUC']:.4f}  F1 {rows[-1]['F1']:.4f}")

res = pd.DataFrame(rows)
res.round(4).to_csv(os.path.join(FIG, "link1_results.csv"), index=False)

# ---------- paired comparisons with bootstrap CIs ----------
COMPARE = [(m, "Baseline", s) for m in MODELS for s in ["+ Team CNN photos", "+ ResNet-50 photos"]] + [
    ("Gradient Boosted Trees", "Baseline", "+ Catalog labels"),
    ("Gradient Boosted Trees", "+ Catalog labels", "+ Catalog + Team CNN"),
    ("Gradient Boosted Trees", "+ Catalog labels", "+ Catalog + ResNet-50")]
drows = []
for m, a, b in COMPARE:
    ra = res[(res.Model == m) & (res.Features == a)].iloc[0]; rb = res[(res.Model == m) & (res.Features == b)].iloc[0]
    lo, hi = boot_delta(yte, preds[(m, a)], preds[(m, b)])
    drows.append({"Model": m, "From": a, "To": b, "AUC from": ra.AUC, "AUC to": rb.AUC, "AUC gain": rb.AUC - ra.AUC,
                  "AUC gain 95% CI low": lo, "AUC gain 95% CI high": hi, "F1 from": ra.F1, "F1 to": rb.F1,
                  "F1 gain": rb.F1 - ra.F1})
deltas = pd.DataFrame(drows)
deltas.round(5).to_csv(os.path.join(FIG, "link1_gains.csv"), index=False)
log("\n" + deltas[["Model", "From", "To", "AUC gain", "AUC gain 95% CI low", "AUC gain 95% CI high", "F1 gain"]]
    .round(4).to_string(index=False))

# ---------- C: 5-fold cross-validation of the gain (GBT) ----------
cv = []
for k, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=7).split(X, y)):
    r = {"fold": k + 1}
    for s in ["Baseline", "+ Team CNN photos", "+ ResNet-50 photos", "+ Catalog labels", "+ Catalog + ResNet-50"]:
        _, p = fit_predict("Gradient Boosted Trees", X.iloc[a][cols(s)].values, y[a], X.iloc[b][cols(s)].values)
        r[s] = roc_auc_score(y[b], p)
    cv.append(r); log("CV fold", r)
cv = pd.DataFrame(cv); cv.round(5).to_csv(os.path.join(FIG, "link1_cv_auc.csv"), index=False)

# Part D (what each feature family adds) lives in s5b_feature_families.py.

json.dump({"n_customers": int(len(y)), "n_test": int(len(te)), "pos_rate": float(y.mean()),
           "n_base_features": len(BASE), "minutes": (time.time() - T0) / 60},
          open(os.path.join(FIG, "link1_run_info.json"), "w"), indent=1)
log("done")
