"""
Link 1, step 5b: what does each photo feature family add on its own?

Retrains gradient boosted trees on Baseline + one family at a time
(taste profile / style spread / taste drift) and measures the AUC gain over
Baseline on the same test customers, with a paired bootstrap 95% CI.

(Scrambling a feature in a trained model is NOT used here: taste drift is blank
for one-day shoppers, so it partly repeats n_visits, and scrambling it
overstates what it adds.)

Output: figures/link1/link1_feature_families.csv
"""
import os, time
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
L1 = os.path.join(ROOT, "final_data", "link1"); FIG = os.path.join(ROOT, "figures", "link1")
T0 = time.time()

df = pd.read_csv(os.path.join(ROOT, "final_data", "tabular_customer_churn.csv"))
cf = pd.read_parquet(os.path.join(L1, "customer_features.parquet")).fillna(0)
y = df["buys_again_30d"].values
X = df.drop(columns=["customer_id", "buys_again_30d"])
X = pd.get_dummies(X, columns=["club_member_status", "fashion_news_frequency", "favourite_product_group"], dtype=float)
X["age"] = X["age"].fillna(X["age"].median())
X["avg_days_between_visits"] = X["avg_days_between_visits"].fillna(X["first_purchase_days"].max())
X = X.fillna(0); BASE = list(X.columns)
X = pd.concat([X, cf], axis=1).astype(np.float32)
tr, te = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=42)

def gbt(c):
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced", random_state=42)
    return m.fit(X.iloc[tr][c].values, y[tr]).predict_proba(X.iloc[te][c].values)[:, 1]

def boot_delta(yt, p0, p1, B=500, seed=0):
    rng = np.random.default_rng(seed); prep = [np.unique(p, return_inverse=True) for p in (p0, p1)]; d = []
    for _ in range(B):
        w = rng.poisson(1.0, len(yt)).astype(np.float64); a = []
        for u, inv in prep:
            pos = np.bincount(inv, w * yt, len(u)); neg = np.bincount(inv, w * (1 - yt), len(u))
            a.append((pos * (np.cumsum(neg) - neg + 0.5 * neg)).sum() / (pos.sum() * neg.sum()))
        d.append(a[1] - a[0])
    return np.percentile(d, [2.5, 97.5])

p0 = gbt(BASE); auc0 = roc_auc_score(y[te], p0); rows = []
for p, name in [("cnn", "Team CNN"), ("rn", "ResNet-50")]:
    for fam, fc in [("Taste profile (16)", [f"{p}_taste_{i}" for i in range(1, 17)]),
                    ("Style spread", [f"{p}_style_spread"]), ("Taste drift", [f"{p}_taste_drift"]),
                    ("All three", [c for c in cf.columns if c.startswith(p + "_")])]:
        p1 = gbt(BASE + fc); lo, hi = boot_delta(y[te], p0, p1)
        rows.append({"Photo model": name, "Feature family": fam, "AUC gain": roc_auc_score(y[te], p1) - auc0,
                     "AUC gain 95% CI low": lo, "AUC gain 95% CI high": hi})
        print(f"[{time.time()-T0:4.0f}s] {name:9s} {fam:20s} gain {rows[-1]['AUC gain']*100:+.3f} pts "
              f"[{lo*100:+.3f}, {hi*100:+.3f}]", flush=True)
pd.DataFrame(rows).round(6).to_csv(os.path.join(FIG, "link1_feature_families.csv"), index=False)
