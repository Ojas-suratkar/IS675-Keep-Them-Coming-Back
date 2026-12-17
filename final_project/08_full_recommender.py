"""
08 - The complete recommender: one ranking system that uses all three data sources.

  1. Purchase history (transactions): what each customer bought, when and how often; item popularity and trend;
     basket rules (03).
  2. Customer table (tabular data): age, club status, fashion-news settings; a churn-risk score from a separate tabular
     churn model; best-sellers among customers of the same age band.
  3. Product photos (deep learning): the ResNet-18 style fingerprint (02) and the attribute bank (07): 93 details,
     season, price level and product type read from each photo. These exist even for brand-new products.

Who is served: every customer who bought in the test week (Sep 16-22, 2020).
  Returning customers (bought in the 12 weeks before): candidates + a LightGBM ranker.
  New or lapsed customers (nothing in the 12 weeks before): best-sellers of their customer segment (age band and/or
  club / fashion-news status), with the segmentation picked on the validation week.
Candidates for returning customers: items bought in the last 4 weeks, last week's 24 best-sellers, basket-rule items,
  12 photo look-alikes, the 12 best-sellers of the customer's age band, and this week's NEW LAUNCHES: 6 by photo
  similarity to the customer's style and 6 by catalog-label match. (New launch = first sold during the week: a stand-in
  for the launch list the retailer knows in advance. Launches have no sales history: popularity 0, age 0, no price.)
Leakage control: every feature uses only data before the target week. The churn model is trained once on an earlier
  snapshot (Jul 22, return window Jul 22 - Aug 18). Photo attributes come from 07 (out-of-fold; sales-based targets end
  Aug 25). The ranker is tuned on the validation week only; the test week is used once.
Evaluation: MAP@12 and hit@12 on ALL test-week buyers, split into returning and new/lapsed customers; launch hit rate;
  ablations (an input removed, model retrained) with paired bootstrap 95% CIs; results by churn-risk quartile.
"""
import os, json, re, time
import numpy as np, pandas as pd, scipy.sparse as sp
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from common import *
from recsys import *

rng = np.random.default_rng(42)
B = load(); A_ = B["arts"]; N_ART = len(A_); TYPES = A_.product_type_name.values; FS = A_.first_sale_day.values; TX = B["tx"]
IG = ["share_ladieswear", "share_baby_children", "share_menswear", "share_sport", "share_divided"]
N_TRAIN_CUST, N_VAL_CUST, NEG_RATIO, K_NEW = 50_000, 20_000, 4, 6

def by_art(s, fill=np.nan):
    x = np.full(N_ART, fill, np.float32); x[s.index.values] = s.values; return x

# ---------------- photo attribute bank (07) ----------------
bank = pd.read_parquet(os.path.join(DATA, "attr_bank.parquet")); meta = json.load(open(os.path.join(DATA, "attr_bank.json")))
ATTR, FAMS, CONT = meta["attributes"], meta["families"], meta["continuous"]
FAM_NAMES = list(dict.fromkeys(FAMS)); FAM_IDX = [np.flatnonzero(np.array(FAMS) == f) for f in FAM_NAMES]
SLUG = {f: re.sub(r"[^a-z]+", "_", f.lower()).strip("_") for f in FAM_NAMES}
def per_art(cols, standardize):
    v = bank[cols].values.astype(np.float32)
    if standardize: v = (v - np.nanmean(v, 0)) / (np.nanstd(v, 0) + 1e-6)
    X = np.full((N_ART, len(cols)), np.nan, np.float32); X[bank.art.values] = v; return X
# pt = read from the photo (out-of-fold probe scores); tt = from the written description / past sales (for comparison)
SRC = {pre: {"Z": per_art([f"{k}::{a}" for a in ATTR], True), "season": per_art([f"{k}::{CONT[0]}"], False)[:, 0],
             "price": per_art([f"{k}::{CONT[1]}"], False)[:, 0]} for pre, k in (("pt", "p"), ("tt", "t"))}
PTYPE = np.full(N_ART, -1); PTYPE[bank.art.values] = pd.factorize(bank["p::type"])[0]
AGEB = np.digitize(np.nan_to_num(B["cust_age"], nan=-1), [0, 25, 35, 45, 55]).astype(np.int32)   # 0 = age unknown
log(f"attribute bank: {len(ATTR)} photo-read details in {len(FAM_NAMES)} families + season + price level + product type")

# ---------------- tabular churn model: who is likely to lapse ----------------
def churn_table(ws):
    h = history(B, ws); g = h.groupby("cust")
    f = pd.DataFrame({"recency": ws - g.day.max(), "frequency": g.size(), "n_visits": g.day.nunique(), "spend": g.price.sum(),
                      "avg_price": g.price.mean(), "online_share": g.online.mean(), "first_seen_days_ago": ws - g.day.min()})
    f["visits_last_28d"] = h[h.day >= ws - 28].groupby("cust").day.nunique().reindex(f.index).fillna(0)
    for k in ["age", "club", "fnf", "fn", "active"]: f[k] = B[f"cust_{k}"][f.index.values]
    return f.astype(np.float32)
def came_back(ws, days=28): return TX[(TX.day >= ws) & (TX.day < ws + days)].cust.unique()
S0, S1 = day("2020-07-22"), day("2020-08-19")
c0 = churn_table(S0); y0 = (~c0.index.isin(came_back(S0))).astype(int)          # 1 = no purchase in the next 28 days
tr0 = rng.random(len(c0)) < 0.8
churn = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=200, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=0, n_jobs=10).fit(c0[tr0], y0[tr0])
p0 = churn.predict_proba(c0[~tr0])[:, 1]
c1 = churn_table(S1); y1 = (~c1.index.isin(came_back(S1))).astype(int); p1 = churn.predict_proba(c1)[:, 1]
def top10(y, p): return y[p >= np.quantile(p, 0.9)].mean()
CH = pd.DataFrame([{"Check": "held-out 20% of customers, snapshot Jul 22", "Customers": int((~tr0).sum()), "Lapse rate": y0[~tr0].mean(),
                    "ROC-AUC": roc_auc_score(y0[~tr0], p0), "Lapse rate in top 10% risk": top10(y0[~tr0], p0)},
                   {"Check": "later snapshot Aug 19 (out of time, model not refit)", "Customers": len(c1), "Lapse rate": y1.mean(),
                    "ROC-AUC": roc_auc_score(y1, p1), "Lapse rate in top 10% risk": top10(y1, p1)}])
CH.round(4).to_csv(os.path.join(RES, "H_churn_model.csv"), index=False)
log("churn model (lapse = no purchase in the next 28 days), trained on the Jul 22 snapshot:\n" + CH.round(3).to_string(index=False))

# ---------------- one target week: candidates + features ----------------
ALL_SRC = ["src_pop", "src_rep", "src_rule", "src_emb", "src_seg", "src_newp", "src_newc"]
def taste_block(pre, hist, custs, loc, cand):
    """Customer's attribute profile (average over past purchases, relative to the average purchase) x the candidate's
    attributes: overall and per family; plus the item's season / price level and its gap to the customer's average."""
    S = SRC[pre]; Z = S["Z"]; h = hist[hist.cust.isin(custs)]; ha = h.art.values; ok = ~np.isnan(Z[ha, 0])
    Zf = np.nan_to_num(Z); allart = hist.art.values; gm = Zf[allart[~np.isnan(Z[allart, 0])]].mean(0)
    M = sp.csr_matrix((np.ones(ok.sum(), np.float32), (loc[h.cust.values[ok]].values, ha[ok])), shape=(len(custs), N_ART))
    cnt = np.asarray(M.sum(1)).ravel()
    prof = (np.asarray(M @ Zf) / np.maximum(cnt, 1)[:, None] - gm).astype(np.float32); prof[cnt == 0] = np.nan
    cl = loc[cand.cust.values].values; ai = cand.art.values; out = np.full((len(cand), 1 + len(FAM_IDX)), np.nan, np.float32)
    for s in range(0, len(cand), 250_000):
        sl = slice(s, s + 250_000); prod = prof[cl[sl]] * (Z[ai[sl]] - gm)
        out[sl, 0] = prod.mean(1)
        for k, idx in enumerate(FAM_IDX): out[sl, k + 1] = prod[:, idx].mean(1)
    cand[f"{pre}_match"] = out[:, 0]
    for k, f in enumerate(FAM_NAMES): cand[f"{pre}_{SLUG[f]}"] = out[:, k + 1]
    for nm in ("season", "price"):
        V = S[nm]; v = V[ha]; m = ~np.isnan(v); cm = pd.Series(v[m]).groupby(h.cust.values[m]).mean()
        cand[f"{pre}_{nm}_item"] = V[ai]; cand[f"{pre}_{nm}_gap"] = V[ai] - cm.reindex(cand.cust.values).values.astype(np.float32)

def build_week(name, n_cust=None, neg_ratio=None):
    t = time.time(); ws, we = day(WEEKS[name][0]), day(WEEKS[name][1])
    hist = history(B, ws); tw = TX[(TX.day >= ws) & (TX.day <= we)]
    buyers = tw.cust.unique(); hc = hist.cust.unique(); custs = np.intersect1d(buyers, hc); cold = np.setdiff1d(buyers, hc)
    if n_cust and len(custs) > n_cust: custs = np.sort(rng.choice(custs, n_cust, replace=False))
    actual = tw[tw.cust.isin(custs)].groupby("cust").art.apply(set).to_dict()
    cold_actual = tw[tw.cust.isin(cold)].groupby("cust").art.apply(set).to_dict()
    last7 = hist[hist.day >= ws - 7]; pop7 = last7.art.value_counts(); top = pop7.index.values[:24]
    cf, P, loc = customer_features(B, hist, ws, custs)
    # --- candidates: the four Part B sources (04) ---
    C = [pd.DataFrame({"cust": np.repeat(custs, len(top)), "art": np.tile(top, len(custs)), "src_pop": 1})]
    h28 = hist[(hist.day >= ws - 28) & hist.cust.isin(custs)].sort_values("day", ascending=False).drop_duplicates(["cust", "art"])
    C.append(h28.groupby("cust").head(12)[["cust", "art"]].assign(src_rep=1))
    R = B["rules"]; R = R[(R.lift >= 1.5) & (R.confidence >= 0.03)].sort_values("lift", ascending=False).groupby("antecedent").head(3)
    rt = pd.DataFrame({"cust": h28.cust.values, "antecedent": TYPES[h28.art.values]}).drop_duplicates()
    cons = rt.merge(R, on="antecedent").sort_values("lift", ascending=False).drop_duplicates(["cust", "consequent"]).groupby("cust").head(3)
    bytype = pd.DataFrame({"art": pop7.index.values, "consequent": TYPES[pop7.index.values]}).groupby("consequent").head(3)
    C.append(cons[["cust", "consequent"]].merge(bytype, on="consequent")[["cust", "art"]].groupby("cust").head(8).assign(src_rule=1))
    active = pop7.index.values[B["erow"][pop7.index.values] >= 0]; EA = B["E"][B["erow"][active]]
    has_p = np.linalg.norm(P, axis=1) > 0; cp, Pp = custs[has_p], P[has_p]
    for i in range(0, len(cp), 2000):
        S = Pp[i:i + 2000] @ EA.T; k = np.argpartition(-S, 12, axis=1)[:, :12]
        C.append(pd.DataFrame({"cust": np.repeat(cp[i:i + 2000], 12), "art": active[k].ravel(), "src_emb": 1}))
    # --- customer table x history: best-sellers of the customer's age band last week ---
    seg7 = pd.DataFrame({"ageb": AGEB[last7.cust.values], "art": last7.art.values}).value_counts().rename("n").reset_index()
    seg7["sh"] = (seg7.n / seg7.groupby("ageb").n.transform("sum") * 1000).astype(np.float32)   # per mille of the band's purchases
    segtop = seg7.sort_values("n", ascending=False).groupby("ageb").head(12)
    C.append(pd.DataFrame({"cust": custs, "ageb": AGEB[custs]}).merge(segtop[["ageb", "art"]], on="ageb")[["cust", "art"]].assign(src_seg=1))
    # --- new launches of the week: by photo similarity, and by catalog-label match (sum of log shares) ---
    new = np.flatnonzero((FS >= ws) & (FS <= we) & (B["erow"] >= 0)); EN = B["E"][B["erow"][new]]
    for i in range(0, len(cp), 2000):
        S = Pp[i:i + 2000] @ EN.T; k = np.argpartition(-S, K_NEW, axis=1)[:, :K_NEW]
        C.append(pd.DataFrame({"cust": np.repeat(cp[i:i + 2000], K_NEW), "art": new[k].ravel(), "src_newp": 1}))
    h = hist[hist.cust.isin(custs)]; hl = loc[h.cust.values].values; LS = []
    for col in ["product_type_name", "colour_group_name", "graphical_appearance_name", "index_group_name", "product_group_name"]:
        v = B[f"code_{col}"]; K = int(v.max()) + 1
        M = np.bincount(hl * K + v[h.art.values], minlength=len(custs) * K).reshape(len(custs), K).astype(np.float32)
        LS.append((np.log(M / M.sum(1, keepdims=True) + 0.01), v[new]))
    for i in range(0, len(custs), 4000):
        S = sum(L[i:i + 4000][:, vn] for L, vn in LS); S += rng.random(S.shape, dtype=np.float32) * 1e-3   # random tie-break
        k = np.argpartition(-S, K_NEW, axis=1)[:, :K_NEW]
        C.append(pd.DataFrame({"cust": np.repeat(custs[i:i + 4000], K_NEW), "art": new[k].ravel(), "src_newc": 1}))
    cand = pd.concat(C, ignore_index=True).reindex(columns=["cust", "art"] + ALL_SRC).fillna(0)
    cand = cand.groupby(["cust", "art"], as_index=False)[ALL_SRC].max()
    bought = tw[tw.cust.isin(custs)][["cust", "art"]].drop_duplicates().assign(label=1)
    cand = cand.merge(bought, on=["cust", "art"], how="left").fillna({"label": 0})
    isnew_b = bought.art.isin(new).values; isnew_c = (cand.label.values == 1) & np.isin(cand.art.values, new)
    stats = {"Week": name, "Returning customers": len(custs), "New or lapsed buyers": len(cold), "New launches (with photo)": len(new),
             "Candidates per customer": len(cand) / len(custs), "Purchases found among candidates": cand.label.sum() / len(bought),
             "Share of purchases that are launches": isnew_b.mean(), "Launch purchases found among candidates": isnew_c.sum() / max(isnew_b.sum(), 1)}
    if neg_ratio:                                    # training weeks: keep every purchase, sample 4 non-purchases per purchase
        pos = cand[cand.label == 1]; neg = cand[cand.label == 0]
        cand = pd.concat([pos, neg.sample(n=min(neg_ratio * len(pos), len(neg)), random_state=0)]).sort_values(["cust", "art"]).reset_index(drop=True)
    # --- features (as 04) ---
    Aa = cand.art.values; h28a = hist[hist.day >= ws - 28]
    cand["item_price"] = by_art(h28a.groupby("art").price.mean())[Aa]
    cand["pop7"] = by_art(pop7, 0)[Aa]; cand["pop28"] = by_art(h28a.art.value_counts(), 0)[Aa]
    cand["pop_trend"] = cand.pop7 / (cand.pop28 / 4 + 1)
    cand["item_age"] = np.maximum(ws - FS[Aa], 0)          # launches get 0: their launch day inside the week is not used
    cand["is_new"] = (FS[Aa] >= ws).astype(np.float32)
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
    # --- new: customer table (churn risk at the start of the week, age-band popularity) ---
    ct = churn_table(ws); risk = pd.Series(churn.predict_proba(ct)[:, 1], index=ct.index)
    cand["churn_risk"] = risk.reindex(cand.cust.values).values
    cand["seg_pop7"] = cand[["cust", "art"]].assign(ageb=AGEB[cand.cust.values]).merge(
        seg7[["ageb", "art", "sh"]], on=["ageb", "art"], how="left").sh.fillna(0).values
    # --- new: photo attribute taste (07) and photo-read product type; description version kept for comparison ---
    for pre in ("pt", "tt"): taste_block(pre, hist, custs, loc, cand)
    sp_ = share_feature(hist, custs, PTYPE[Aa], PTYPE, "share_ptype", cand); cand["share_ptype"] = np.where(PTYPE[Aa] >= 0, sp_, np.nan)
    assert (cand.art.values == Aa).all()
    for c in cand.columns:
        if c not in ("cust", "art") and cand[c].dtype.kind in "fi" and c != "label": cand[c] = cand[c].astype(np.float32)
    log(f"{name}: {len(custs):,} returning customers, {len(cold):,} new/lapsed | {len(new):,} launches | "
        f"{stats['Candidates per customer']:.0f} candidates/customer, {stats['Purchases found among candidates']:.1%} of purchases found "
        f"({stats['Launch purchases found among candidates']:.1%} of launch purchases) | {time.time()-t:.0f}s")
    return {"pairs": cand, "custs": custs, "actual": actual, "cold": cold, "cold_actual": cold_actual, "pop": list(top),
            "new": set(new.tolist()), "ws": ws, "stats": stats, "risk": risk}

W = {"train1": build_week("train1", N_TRAIN_CUST, NEG_RATIO), "train2": build_week("train2", N_TRAIN_CUST, NEG_RATIO),
     "val": build_week("val", N_VAL_CUST), "test": build_week("test")}
pd.DataFrame([w["stats"] for w in W.values()]).round(4).to_csv(os.path.join(RES, "H_candidates.csv"), index=False)
TR = pd.concat([W["train1"]["pairs"], W["train2"]["pairs"]], ignore_index=True); VA, TE = W["val"]["pairs"], W["test"]["pairs"]
log(f"training pairs {len(TR):,} ({TR.label.mean():.0%} bought) | validation {len(VA):,} | test {len(TE):,}")

# ---------------- feature sets ----------------
FEATS_B = ["src_pop", "src_rep", "src_rule", "src_emb", "item_price", "pop7", "pop28", "pop_trend", "item_age",
           "c_type", "c_group", "c_colour", "c_pattern", "c_index", "c_garment", "recency", "frequency", "n_visits",
           "spend", "avg_price", "online_share", "n_types"] + IG + [
           "fav_group", "age", "club", "fnf", "fn", "active", "n_bought", "days_since_bought", "share_type",
           "share_colour", "share_pattern", "share_index", "share_group", "rule_lift", "cos", "price_ratio"]      # Part B (04)
TASTE = ["match"] + [SLUG[f] for f in FAM_NAMES] + ["season_item", "season_gap", "price_item", "price_gap"]
PHOTO_TASTE = [f"pt_{x}" for x in TASTE] + ["share_ptype"]; TEXT_TASTE = [f"tt_{x}" for x in TASTE]
PHOTO_ALL = ["cos", "src_emb", "src_newp"] + PHOTO_TASTE
TAB = ["age", "club", "fnf", "fn", "active", "churn_risk", "seg_pop7", "src_seg"]
FULL = FEATS_B + ["src_seg", "src_newp", "src_newc", "is_new", "seg_pop7", "churn_risk"] + PHOTO_TASTE
CAT = ["c_type", "c_group", "c_colour", "c_pattern", "c_index", "c_garment", "fav_group", "club", "fnf"]
def minus(fs, drop): return [f for f in fs if f not in drop]
ABL = [  # (label, kind, features, candidate sources removed)
    ("No photos at all", "photo", minus(FULL, PHOTO_ALL), ("src_emb", "src_newp")),
    ("No style fingerprint (02): photo look-alikes and photo similarity", "photo", minus(FULL, ["cos", "src_emb"]), ("src_emb",)),
    ("No photo attribute taste (07 attribute bank)", "photo", minus(FULL, PHOTO_TASTE), ()),
    ("Photo attributes swapped for written-description attributes", "swap", minus(FULL, PHOTO_TASTE) + TEXT_TASTE, ()),
    ("No customer table (age, club, news, churn risk, age-band best-sellers)", "tab", minus(FULL, TAB), ("src_seg",)),
    ("No churn-risk score", "tab", minus(FULL, ["churn_risk"]), ()),
    ("No new-launch candidates", "launch", minus(FULL, ["src_newp", "src_newc", "is_new"]), ("src_newp", "src_newc")),
    ("Part B recommender (04 features and candidates)", "partb", FEATS_B, ("src_seg", "src_newp", "src_newc"))]

def keep(df, drop_src):
    if not drop_src: return np.ones(len(df), bool)
    return df[[s for s in ALL_SRC if s not in drop_src]].values.max(1) > 0

def fit(feats, p, drop_src=()):
    ktr, kva = keep(TR, drop_src), keep(VA, drop_src); t = time.time()
    m = lgb.LGBMClassifier(n_estimators=1500, learning_rate=p["lr"], num_leaves=p["leaves"], min_child_samples=100,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, is_unbalance=True, cat_smooth=50,
                           min_data_per_group=200, cat_l2=10, verbose=-1, random_state=0, n_jobs=10, metric="auc")
    m.fit(TR.loc[ktr, feats], TR.label.values[ktr], eval_set=[(VA.loc[kva, feats], VA.label.values[kva])],
          categorical_feature=[c for c in CAT if c in feats] if p["cat"] else "auto", callbacks=[lgb.early_stopping(50, verbose=False)])
    m.secs_ = time.time() - t; return m

def topk(cust, art, s, k=12):
    o = np.lexsort((-s, cust)); c, a = cust[o], art[o]
    start = np.maximum.accumulate(np.where(np.r_[True, c[1:] != c[:-1]], np.arange(len(c)), 0)); kp = np.arange(len(c)) - start < k
    return pd.Series(a[kp]).groupby(c[kp]).agg(list).to_dict()

def score_lists(recs, custs, actual, fill, newset, k=12):
    ap = np.zeros(len(custs)); hit = np.zeros(len(custs), bool); nh = np.full(len(custs), np.nan); slots = 0
    for i, c in enumerate(custs):
        r = recs.get(c, [])
        if len(r) < k: r = r + [x for x in fill if x not in r][: k - len(r)]
        a = actual[c]; ap[i] = apk(a, r, k); hit[i] = not a.isdisjoint(r)
        rn = [x for x in r if x in newset]; slots += len(rn)
        if not a.isdisjoint(newset): nh[i] = not a.isdisjoint(rn)
    return {"ap": ap, "hit": hit, "newhit": nh, "new_slots": slots / (len(custs) * k)}

def run(name, m, feats, drop_src=()):
    df, w = W[name]["pairs"], W[name]; kp = keep(df, drop_src); s = m.predict_proba(df.loc[kp, feats])[:, 1]
    return score_lists(topk(df.cust.values[kp], df.art.values[kp], s), w["custs"], w["actual"], w["pop"], w["new"])

# ---------------- tune the full system on the validation week ----------------
GRID = [{"lr": 0.05, "leaves": 63, "cat": True}, {"lr": 0.05, "leaves": 31, "cat": True}, {"lr": 0.05, "leaves": 63, "cat": False}]
tuning, best = [], None
for p in GRID:
    m = fit(FULL, p); r = run("val", m, FULL)
    tuning.append({"Params": json.dumps(p), "Trees": m.best_iteration_, "Val MAP@12": r["ap"].mean(), "Val hit@12": r["hit"].mean(),
                   "Train time (s)": m.secs_})
    log(f"  full system {p}: {m.best_iteration_} trees, val MAP@12 {r['ap'].mean():.4f} ({m.secs_:.0f}s)")
    if best is None or r["ap"].mean() > best[0]: best = (r["ap"].mean(), p, m)
pd.DataFrame(tuning).round(5).to_csv(os.path.join(RES, "H_tuning.csv"), index=False)
BEST_P, FULL_M = best[1], best[2]; log(f"picked on validation: {BEST_P}")

# ---------------- new / lapsed customers: segment best-sellers, segmentation picked on validation ----------------
CLUB = B["cust_club"].astype(np.int32) + 1; FNc = B["cust_fn"].astype(np.int32)
SEGS = {"one list for everyone": np.zeros(len(AGEB), np.int32), "age band": AGEB, "age band x fashion-news flag": AGEB * 2 + FNc,
        "age band x club status": AGEB * 10 + CLUB}
def cold_ap(w, key, k=12):
    l7 = TX[(TX.day >= w["ws"] - 7) & (TX.day < w["ws"])]; glob = list(l7.art.value_counts().index.values[:2 * k])
    t = pd.DataFrame({"s": key[l7.cust.values], "art": l7.art.values}).value_counts().reset_index(name="n")
    lists = t.sort_values("n", ascending=False).groupby("s").head(k).groupby("s").art.agg(list).to_dict()
    out = []
    for c in w["cold"]:
        r = list(lists.get(key[c], [])); r += [x for x in glob if x not in r][: k - len(r)]
        out.append(apk(w["cold_actual"][c], r, k))
    return np.array(out)
seg_rows = [{"Segmentation": s, "Val MAP@12": cold_ap(W["val"], key).mean(), "Test MAP@12": cold_ap(W["test"], key).mean()} for s, key in SEGS.items()]
seg_tab = pd.DataFrame(seg_rows); BEST_SEG = seg_tab.loc[seg_tab["Val MAP@12"].idxmax(), "Segmentation"]
seg_tab.round(5).to_csv(os.path.join(RES, "H_cold_segments.csv"), index=False)
log(f"new/lapsed customers ({len(W['test']['cold']):,} in the test week), best-sellers by segment:\n" + seg_tab.round(4).to_string(index=False)
    + f"\npicked on validation: {BEST_SEG}")
COLD = {"global": cold_ap(W["test"], SEGS["one list for everyone"]), "seg": cold_ap(W["test"], SEGS[BEST_SEG])}

# ---------------- test week: full system, baseline, ablations ----------------
T = W["test"]; tc = T["custs"]; N_ALL = len(tc) + len(T["cold"])
RES_ = {"Full system": (run("test", FULL_M, FULL), "seg", "full", FULL_M)}
RES_["Last week's best-sellers (everyone)"] = (score_lists({}, tc, T["actual"], T["pop"], T["new"]), "global", "base", None)
for lab, kind, feats, drop in ABL:
    m = fit(feats, BEST_P, drop); RES_[lab] = (run("test", m, feats, drop), "global" if kind in ("tab", "partb") and lab != "No churn-risk score" else "seg", kind, m)
    log(f"  test {lab}: MAP@12 {RES_[lab][0]['ap'].mean():.4f} ({m.best_iteration_} trees)")
rows = []
for lab, (r, cold_key, kind, _) in RES_.items():
    ap_all = np.concatenate([r["ap"], COLD[cold_key]])
    rows.append({"System": lab, "Kind": kind, "MAP@12 all buyers": ap_all.mean(), "MAP@12 returning customers": r["ap"].mean(),
                 "Hit@12 returning customers": r["hit"].mean(), "MAP@12 new or lapsed customers": COLD[cold_key].mean(),
                 "Launch hit rate (customers who bought a launch)": np.nanmean(r["newhit"]), "Share of top-12 slots given to launches": r["new_slots"]})
res = pd.DataFrame(rows); res.round(5).to_csv(os.path.join(RES, "H_system_results.csv"), index=False)
log(f"\nTEST WEEK: {len(tc):,} returning + {len(T['cold']):,} new/lapsed = {N_ALL:,} buyers\n" + res.drop(columns="Kind").round(4).to_string(index=False))

# paired bootstrap (customers resampled), full system vs each other system
full_ret, full_all = RES_["Full system"][0]["ap"], np.concatenate([RES_["Full system"][0]["ap"], COLD["seg"]])
others = [k for k in RES_ if k != "Full system"]
D_ret = np.column_stack([full_ret - RES_[k][0]["ap"] for k in others])
D_all = np.column_stack([full_all - np.concatenate([RES_[k][0]["ap"], COLD[RES_[k][1]]]) for k in others])
br = np.random.default_rng(0); bs_r, bs_a = [], []
for _ in range(1000):
    bs_r.append(D_ret[br.integers(0, len(D_ret), len(D_ret))].mean(0)); bs_a.append(D_all[br.integers(0, len(D_all), len(D_all))].mean(0))
bs_r, bs_a = np.array(bs_r), np.array(bs_a)
boot = pd.DataFrame({"Full system minus": others, "Kind": [RES_[k][2] for k in others],
                     "Returning: MAP@12 difference": D_ret.mean(0), "Returning: 95% CI low": np.percentile(bs_r, 2.5, 0),
                     "Returning: 95% CI high": np.percentile(bs_r, 97.5, 0), "Returning: % of full-system MAP": D_ret.mean(0) / full_ret.mean() * 100,
                     "All buyers: MAP@12 difference": D_all.mean(0), "All buyers: 95% CI low": np.percentile(bs_a, 2.5, 0),
                     "All buyers: 95% CI high": np.percentile(bs_a, 97.5, 0)})
boot.round(5).to_csv(os.path.join(RES, "H_bootstrap.csv"), index=False)
log("\nfull system minus each alternative (paired bootstrap, 1000 resamples):\n" + boot.drop(columns="Kind").round(4).to_string(index=False))

# results by churn-risk quartile (risk measured at the start of the test week; all of these customers did buy)
q = pd.qcut(T["risk"].reindex(tc).values, 4, labels=["Q1 lowest risk", "Q2", "Q3", "Q4 highest risk"])
at = pd.DataFrame({"Churn-risk quartile": q, "Last week's best-sellers": RES_["Last week's best-sellers (everyone)"][0]["ap"],
                   "Part B recommender": RES_["Part B recommender (04 features and candidates)"][0]["ap"], "Full system": full_ret})
at = at.groupby("Churn-risk quartile", observed=True).agg(["mean", "size"])
at = pd.DataFrame({"Customers": at[("Full system", "size")], **{k: at[(k, "mean")] for k in ["Last week's best-sellers", "Part B recommender", "Full system"]}})
at["Full vs Part B (%)"] = (at["Full system"] / at["Part B recommender"] - 1) * 100
at.round(5).to_csv(os.path.join(RES, "H_at_risk.csv")); log("\nMAP@12 by churn-risk quartile:\n" + at.round(4).to_string())

# feature importance (gain) of the full system, by input family
FAMILY = {"photo": "Product photos (deep learning)", "tab": "Customer table (tabular)", "cat": "Catalog labels", "hist": "Purchase history"}
def family(f):
    if f in PHOTO_ALL: return FAMILY["photo"]
    if f in TAB: return FAMILY["tab"]
    if f.startswith(("c_", "share_")) or f in ("fav_group", "rule_lift", "src_rule", "src_newc", "n_types"): return FAMILY["cat"]
    return FAMILY["hist"]
imp = pd.Series(FULL_M.booster_.feature_importance("gain"), index=FULL); imp = (imp / imp.sum() * 100).sort_values(ascending=False)
imp_t = pd.DataFrame({"Feature": imp.index, "Input family": [family(f) for f in imp.index], "Importance (%)": imp.values})
imp_t.round(3).to_csv(os.path.join(RES, "H_feature_importance.csv"), index=False)
fam_imp = imp_t.groupby("Input family")["Importance (%)"].sum().sort_values(ascending=False)
fam_imp.round(2).to_csv(os.path.join(RES, "H_input_importance.csv")); log("\nshare of the full system's feature importance:\n" + fam_imp.round(1).to_string())
log("top 15 features:\n" + imp_t.head(15).round(2).to_string(index=False))
pd.DataFrame({"cust": tc, **{f"ap_{k}": v[0]["ap"] for k, v in RES_.items()}}).to_parquet(os.path.join(DATA, "H_test_customer_ap.parquet"), index=False)

# ---------------- reserved launch slots: a business setting for new arrivals ----------------
# Launches have no sales history, so the ranker rarely puts one in the top 12 on merit. A store can instead reserve
# the last n of the 12 slots for launches. Which rule fills those slots is picked on the validation week.
SHARES = ["share_type", "share_colour", "share_pattern", "share_index", "share_group"]
LAUNCH_RANK = {"photo similarity (02 fingerprint)": lambda d, sc: d.cos.values,
               "photo attribute match (07)": lambda d, sc: d.pt_match.values,
               "description attribute match": lambda d, sc: d.tt_match.values,
               "catalog-label match": lambda d, sc: sum(np.log(d[c].values + 0.01) for c in SHARES),
               "full-system score": lambda d, sc: sc}
SCORE = {n: FULL_M.predict_proba(W[n]["pairs"][FULL])[:, 1] for n in ("val", "test")}
MAIN = {(n, k): topk(W[n]["pairs"].cust.values, W[n]["pairs"].art.values, SCORE[n], 12 - k) for n in ("val", "test") for k in range(4)}
def launch_lists(n, how):
    d = W[n]["pairs"]; ln = d.is_new.values == 1; key = np.nan_to_num(LAUNCH_RANK[how](d, SCORE[n])[ln], nan=-1e9)
    return topk(d.cust.values[ln], d.art.values[ln], key, 12)
slot_rows, NH = [], {}
for n in ("val", "test"):
    w = W[n]; r0 = score_lists(MAIN[(n, 0)], w["custs"], w["actual"], w["pop"], w["new"])
    for how in LAUNCH_RANK:
        ex = launch_lists(n, how)
        for k in range(4):
            if k == 0: r = r0
            else:
                recs = {}
                for c in w["custs"]:
                    lst = list(MAIN[(n, k)].get(c, [])); lst += [x for x in ex.get(c, []) if x not in lst][:k]; recs[c] = lst
                r = score_lists(recs, w["custs"], w["actual"], w["pop"], w["new"])
            NH[(n, how, k)] = r["newhit"]
            slot_rows.append({"Week": n, "Launch slots": k, "Launches ranked by": how, "MAP@12 returning customers": r["ap"].mean(),
                              "Hit@12 returning customers": r["hit"].mean(), "Launch hit rate (customers who bought a launch)": np.nanmean(r["newhit"]),
                              "Customers who bought a launch": int((~np.isnan(r["newhit"])).sum())})
slot_tab = pd.DataFrame(slot_rows); slot_tab.round(5).to_csv(os.path.join(RES, "H_launch_slots.csv"), index=False)
v2 = slot_tab[(slot_tab.Week == "val") & (slot_tab["Launch slots"] == 2)].set_index("Launches ranked by")
BEST_LAUNCH = v2["Launch hit rate (customers who bought a launch)"].idxmax()
br2 = np.random.default_rng(1); lb = []
for n in ("val", "test"):
    for a_, b_ in [("description attribute match", "catalog-label match"), ("photo similarity (02 fingerprint)", "catalog-label match"),
                   ("photo attribute match (07)", "catalog-label match"), ("description attribute match", "photo similarity (02 fingerprint)")]:
        x, y = NH[(n, a_, 2)], NH[(n, b_, 2)]; m = ~np.isnan(x); d = (x[m] - y[m]).astype(float)
        bm = np.array([d[br2.integers(0, len(d), len(d))].mean() for _ in range(2000)])
        lb.append({"Week": n, "Comparison (2 launch slots)": f"{a_} minus {b_}", "Launch buyers": int(m.sum()),
                   "Launch hit rate difference (points)": d.mean() * 100, "95% CI low": np.percentile(bm, 2.5) * 100,
                   "95% CI high": np.percentile(bm, 97.5) * 100})
lb = pd.DataFrame(lb); lb.round(3).to_csv(os.path.join(RES, "H_launch_slot_bootstrap.csv"), index=False)
log("\nlaunch-slot rules compared (percentage points of launch buyers, paired bootstrap):\n" + lb.round(2).to_string(index=False))
log("\nreserved launch slots (test week):\n" + slot_tab[slot_tab.Week == "test"].drop(columns=["Week", "Customers who bought a launch"]).round(4).to_string(index=False)
    + f"\nlaunch-slot rule picked on validation (2 slots): {BEST_LAUNCH}")

# ---------------- charts ----------------
plt = style()
from matplotlib.patches import Patch
def R(lab, col): return res.loc[res.System == lab, col].item()
SYS = [("Last week's best-sellers (everyone)", "Last week's best-sellers", GRAYB), ("Part B recommender (04 features and candidates)", "Part B recommender", BLUE),
       ("Full system", "Full system", ORANGE)]
GR = [("MAP@12 all buyers", f"All {N_ALL:,} buyers"), ("MAP@12 returning customers", f"Returning customers ({len(tc):,})"),
      ("MAP@12 new or lapsed customers", f"New or lapsed customers ({len(T['cold']):,})")]
fig, ax = plt.subplots(figsize=(9, 4.4)); hh = 0.26; mx = max(R(s, g) for s, _, _ in SYS for g, _ in GR)
for j, (s, nm, col) in enumerate(SYS):
    y = np.arange(len(GR)) + (j - 1) * hh; v = [R(s, g) for g, _ in GR]
    ax.barh(y, v, height=hh, color=col, label=nm)
    for yy, vv in zip(y, v): ax.text(vv + mx * 0.01, yy, f"{vv:.4f}", va="center", fontsize=8.5, color=INK)
ax.set_yticks(range(len(GR))); ax.set_yticklabels([g for _, g in GR]); ax.invert_yaxis(); ax.set_xlim(0, mx * 1.18)
ax.grid(axis="y", visible=False); ax.set_xlabel("MAP@12 on the test week (Sep 16–22, 2020)"); ax.legend(loc="lower right", fontsize=8.5)
save_fig(plt, "H_system_map.png", f"Full system: MAP@12 {R('Full system', 'MAP@12 all buyers'):.4f} for all buyers, "
         f"{R('Full system', 'MAP@12 all buyers') / R(SYS[0][0], 'MAP@12 all buyers'):.1f}x best-sellers")

b = boot[boot.Kind.isin(["photo", "swap", "tab", "launch"])].copy()
b["pct"] = -b["Returning: % of full-system MAP"]; b["lo"] = -b["Returning: 95% CI high"] / full_ret.mean() * 100
b["hi"] = -b["Returning: 95% CI low"] / full_ret.mean() * 100; b = b.sort_values("pct")
KC = {"photo": (ORANGE, "photo input"), "tab": (AQUA, "customer-table input"), "launch": (BLUE, "new-launch candidates"), "swap": (GRAYB, "description attributes instead of photo")}
fig, ax = plt.subplots(figsize=(9.5, 0.5 * len(b) + 1.5)); yy = np.arange(len(b))
ax.barh(yy, b.pct, color=[KC[k][0] for k in b.Kind], height=0.6)
ax.errorbar(b.pct, yy, xerr=[b.pct - b.lo, b.hi - b.pct], fmt="none", ecolor=INK, elinewidth=1, capsize=3)
for y_, v, hi_ in zip(yy, b.pct, b.hi): ax.text(max(hi_, 0) + 0.3, y_, f"{v:+.1f}%", va="center", fontsize=8.5, color=INK)
import textwrap
ax.set_yticks(yy); ax.set_yticklabels(["\n".join(textwrap.wrap(s, 44)) for s in b["Full system minus"]], fontsize=8.5)
ax.axvline(0, color=INK, lw=0.8); ax.grid(axis="y", visible=False)
ax.set_xlim(min(b.lo.min(), 0) - 1.5, b.hi.max() + 3.5)
ax.set_xlabel("Change in MAP@12 vs the full system, returning customers (%, 95% CI)")
ax.legend(handles=[Patch(color=c, label=l) for k, (c, l) in KC.items() if k in set(b.Kind)], loc="upper left", fontsize=8.5)
save_fig(plt, "H_ablation.png", "What each input is worth: MAP@12 change when it is removed")

fig, ax = plt.subplots(figsize=(8, 2.9)); fi = fam_imp.sort_values()
ax.barh(fi.index, fi.values, color=[ORANGE if "photo" in i else AQUA if "Customer" in i else BLUE if "history" in i else GRAYB for i in fi.index], height=0.6)
for y_, v in enumerate(fi.values): ax.text(v + 0.6, y_, f"{v:.1f}%", va="center", fontsize=9, color=INK)
ax.set_xlim(0, fi.max() * 1.15); ax.grid(axis="y", visible=False); ax.set_xlabel("Share of the full system's feature importance (gain, %)")
save_fig(plt, "H_input_importance.png", "Where the full system's ranking signal comes from")

fig, ax = plt.subplots(figsize=(9, 3.8)); xs = np.arange(len(at)); w_ = 0.26
for j, (k, col) in enumerate([("Last week's best-sellers", GRAYB), ("Part B recommender", BLUE), ("Full system", ORANGE)]):
    ax.bar(xs + (j - 1) * w_, at[k].values, width=w_, color=col, label=k)
ax.set_xticks(xs); ax.set_xticklabels([f"{i}\n({n:,} customers)" for i, n in zip(at.index, at.Customers)], fontsize=8.5)
ax.set_ylabel("MAP@12 (test week)"); ax.grid(axis="x", visible=False); ax.legend(fontsize=8.5, loc="upper right")
save_fig(plt, "H_at_risk.png", "The recommender works for customers the churn model flags as at risk")

st = slot_tab[slot_tab.Week == "test"]
LC = {"catalog-label match": BLUE, "photo similarity (02 fingerprint)": ORANGE, "photo attribute match (07)": AQUA,
      "description attribute match": YELLOW, "full-system score": MAGENTA}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
base = st.loc[st["Launch slots"] == 0, "MAP@12 returning customers"].iloc[0]
for how, col in LC.items():
    t = st[st["Launches ranked by"] == how].sort_values("Launch slots")
    axes[0].plot(t["Launch slots"], t["Launch hit rate (customers who bought a launch)"] * 100, marker="o", color=col, lw=1.8, label=how)
    axes[1].plot(t["Launch slots"], (t["MAP@12 returning customers"] / base - 1) * 100, marker="o", color=col, lw=1.8, label=how)
n_lb = int(st["Customers who bought a launch"].iloc[0])
axes[0].set_ylabel("% of launch buyers shown a launch they bought", fontsize=9)
axes[1].set_ylabel("MAP@12 change vs no reserved slots (%)", fontsize=9)
for ax in axes: ax.set_xticks(range(4)); ax.set_xlabel("Slots of 12 reserved for new launches")
axes[0].legend(fontsize=8, loc="upper left"); axes[0].set_title(f"{n_lb:,} returning customers bought a launch", fontsize=9.5, loc="left", color=MUTED)
cost2 = (st.loc[st["Launch slots"] == 2, "MAP@12 returning customers"].mean() / base - 1) * 100
save_fig(plt, "H_launch_slots.png", f"Reserving 2 of 12 slots for new launches costs {abs(cost2):.1f}% of MAP@12")
log("done")
