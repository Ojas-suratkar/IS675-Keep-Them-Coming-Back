"""Shared recommender building blocks for 04 (all products) and 05 (cold-start bridge).

For a target week starting on day ws, ONLY transactions before ws are used (history = last 84 days).
"""
import os, json
import numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.decomposition import PCA
from common import *

HIST_DAYS = 84

def load():
    B = {"tx": pd.read_parquet(os.path.join(DATA, "tx.parquet"))}
    a = pd.read_parquet(os.path.join(DATA, "articles.parquet"))
    classes = json.load(open(os.path.join(DATA, "cnn_classes.json")))
    for at in ATTRS:                                   # true labels expressed in the CNN's label space
        a[f"true_{at}"] = np.where(a[RAW[at]].isin(classes[at]), a[RAW[at]], "Other")
    tags = pd.read_parquet(os.path.join(DATA, "cnn_tags.parquet"))
    a = a.merge(tags, on="art", how="left").sort_values("art").reset_index(drop=True)
    emb = pd.read_parquet(os.path.join(DATA, "cnn_embeddings.parquet"))
    E = PCA(128, random_state=0).fit_transform(emb.drop(columns="art").values.astype(np.float32))
    B["E"] = (E / np.linalg.norm(E, axis=1, keepdims=True)).astype(np.float32)   # 128-d style fingerprint
    B["erow"] = np.full(len(a), -1); B["erow"][emb.art.values] = np.arange(len(emb))
    B["arts"], B["classes"] = a, classes
    c = pd.read_parquet(os.path.join(DATA, "customers.parquet")).sort_values("cust")
    B["cust_age"] = c.age.values.astype(np.float32)
    B["cust_club"] = c.club_member_status.cat.codes.values
    B["cust_fnf"] = c.fashion_news_frequency.cat.codes.values
    B["cust_fn"], B["cust_active"] = c.FN.values, c.Active.values
    B["rules"] = pd.read_parquet(os.path.join(DATA, "rules_type.parquet"))
    for col in ["product_type_name", "product_group_name", "colour_group_name", "graphical_appearance_name",
                "index_group_name", "garment_group_name"]:
        B[f"code_{col}"] = pd.factorize(a[col])[0]
    return B

def history(B, ws):
    tx = B["tx"]; return tx[(tx.day < ws) & (tx.day >= ws - HIST_DAYS)]

def customer_features(B, hist, ws, custs):
    """One row per customer from history only; plus their average style fingerprint (rows of P)."""
    a = B["arts"]; h = hist[hist.cust.isin(custs)]
    g = h.groupby("cust")
    f = pd.DataFrame({"recency": ws - g.day.max(), "frequency": g.size(), "n_visits": g.day.nunique(),
                      "spend": g.price.sum(), "avg_price": g.price.mean(), "online_share": g.online.mean(),
                      "n_types": pd.Series(a.product_type_name.values[h.art.values], index=h.index).groupby(h.cust).nunique()})
    ig = pd.crosstab(h.cust, a.index_group_name.values[h.art.values], normalize="index")
    ig.columns = ["share_" + str(c).lower().replace("/", "_").replace(" ", "_") for c in ig.columns]
    f = f.join(ig).reindex(custs).fillna(0)
    f["fav_group"] = pd.Series(B["code_product_group_name"][h.art.values], index=h.index).groupby(h.cust).agg(
        lambda s: s.value_counts().index[0]).reindex(custs).values
    for k in ["age", "club", "fnf", "fn", "active"]: f[k] = B[f"cust_{k}"][custs]
    f.index.name = "cust"
    # average style fingerprint of past purchases
    ok = B["erow"][h.art.values] >= 0; loc = pd.Series(np.arange(len(custs)), index=custs)
    M = sp.csr_matrix((np.ones(ok.sum(), np.float32), (loc[h.cust.values[ok]].values, B["erow"][h.art.values[ok]])),
                      shape=(len(custs), len(B["E"])))
    P = np.asarray(M @ B["E"]); P /= np.maximum(np.linalg.norm(P, axis=1, keepdims=True), 1e-8)
    return f.reset_index(), P.astype(np.float32), loc

def share_feature(hist, custs, item_vals, cust_vals, name, pairs):
    """Share of the customer's past purchases whose attribute equals the candidate item's attribute."""
    h = hist[hist.cust.isin(custs)]
    t = pd.DataFrame({"cust": h.cust.values, "v": cust_vals[h.art.values]})
    t = (t.groupby(["cust", "v"]).size() / t.groupby("cust").size()).rename(name).reset_index()
    p = pd.DataFrame({"cust": pairs.cust.values, "v": item_vals})
    return p.merge(t, on=["cust", "v"], how="left")[name].fillna(0).values

def rule_lift_feature(B, hist, ws, custs, item_types, pairs):
    """Highest basket-rule lift from any product type the customer bought in the last 28 days to the item's type."""
    h = hist[(hist.day >= ws - 28) & hist.cust.isin(custs)]
    rt = pd.DataFrame({"cust": h.cust.values, "antecedent": B["arts"].product_type_name.values[h.art.values]}).drop_duplicates()
    R = B["rules"][B["rules"].lift >= 1.0][["antecedent", "consequent", "lift"]]
    t = rt.merge(R, on="antecedent").groupby(["cust", "consequent"]).lift.max().reset_index()
    p = pd.DataFrame({"cust": pairs.cust.values, "consequent": item_types})
    return p.merge(t, on=["cust", "consequent"], how="left").lift.fillna(1.0).values

def cosine_feature(B, P, loc, pairs, chunk=500_000):
    er = B["erow"][pairs.art.values]; cl = loc[pairs.cust.values].values; out = np.full(len(pairs), np.nan, np.float32)
    for i in range(0, len(pairs), chunk):
        s = slice(i, i + chunk); ok = er[s] >= 0
        out[s][ok] = np.einsum("ij,ij->i", P[cl[s][ok]], B["E"][er[s][ok]])
    return out

def rank_eval(pairs, score, custs, actual, k=12, fill=None):
    """MAP@k / hit@k from per-pair scores; customers' lists padded with `fill` items if short."""
    d = pd.DataFrame({"cust": pairs.cust.values, "art": pairs.art.values, "s": score})
    d = d.sort_values(["cust", "s"], ascending=[True, False]).groupby("cust").head(k)
    top = d.groupby("cust").art.apply(list)
    recs = []
    for c in custs:
        r = list(top.get(c, []))
        if fill is not None and len(r) < k: r += [x for x in fill if x not in r][: k - len(r)]
        recs.append(r)
    act = [actual[c] for c in custs]
    ap = np.array([apk(a, r, k) for r, a in zip(recs, act)]); hit = np.array([len(set(r) & a) > 0 for r, a in zip(recs, act)])
    return ap.mean(), hit.mean(), ap, hit
