"""
Link 1, step 4: turn product embeddings into customer-level features.

A product "description" is a vector per product. Three are used:
  cnn  - team CNN, 128 numbers learned from the photo        (step 3)
  rn   - ResNet-50, 2048 numbers from the photo               (step 2)
  cat  - H&M's own catalog labels, one-hot encoded (control):
         product type, colour, colour value, colour family, pattern,
         garment group, index and section. Same recipe, but no pixels.

For every description, each customer gets the same three feature families,
computed only from purchases in the observation window:
  {p}_taste_1..16   Visual taste profile: average of the customer's purchases,
                    compressed to 16 numbers with PCA (fitted on products only).
  {p}_style_spread  Style consistency: 1 - |mean of unit vectors|. 0 = every
                    item looks the same; closer to 1 = jumps between styles.
  {p}_taste_drift   Taste drift: 1 - cosine(last shopping day, all earlier days).
                    Empty when the customer shopped on only one day.

Output: final_data/link1/customer_features.parquet (row order = churn table)
"""
import os, glob, time, json
import numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.decomposition import PCA

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
L1 = os.path.join(ROOT, "final_data", "link1")
K = 16
t0 = time.time()

n_cust = len(pd.read_csv(os.path.join(ROOT, "final_data", "tabular_customer_churn.csv"), usecols=["customer_id"]))
tx = pd.read_parquet(os.path.join(L1, "purchases.parquet"))
is_last = (tx["day"] == tx.groupby("cust")["day"].transform("max")).values


def unit(E):
    E = E.astype(np.float32)
    return E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-8)


def customer_features(U, art_ids, p):
    row = pd.Series(np.arange(len(art_ids)), index=art_ids)
    r = tx["art"].map(row).values
    ok = ~np.isnan(r)
    c, a, last = tx["cust"].values[ok], r[ok].astype(np.int64), is_last[ok]
    shape = (n_cust, len(art_ids))
    A = sp.csr_matrix((np.ones(len(c), np.float32), (c, a)), shape=shape)
    A_last = sp.csr_matrix((np.ones(last.sum(), np.float32), (c[last], a[last])), shape=shape)
    A_early = (A - A_last).tocsr()
    cnt = np.asarray(A.sum(1)).ravel()

    pca = PCA(K, random_state=42).fit(U[np.unique(a)])
    with np.errstate(invalid="ignore", divide="ignore"):
        taste = np.asarray(A @ pca.transform(U).astype(np.float32)) / cnt[:, None]

    sq, dot, nl, ne = (np.zeros(n_cust) for _ in range(4))
    for j in range(0, U.shape[1], 256):
        Uc = np.ascontiguousarray(U[:, j:j + 256])
        S, L, E = A @ Uc, A_last @ Uc, A_early @ Uc
        sq += (S ** 2).sum(1); dot += (L * E).sum(1); nl += (L ** 2).sum(1); ne += (E ** 2).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        spread = np.clip(1 - np.sqrt(sq) / cnt, 0, 1)
        drift = np.where((nl > 0) & (ne > 0), 1 - dot / np.sqrt(nl * ne), np.nan)

    f = pd.DataFrame(taste, columns=[f"{p}_taste_{i+1}" for i in range(K)])
    f[f"{p}_style_spread"] = spread
    f[f"{p}_taste_drift"] = drift
    info = {"dims": int(U.shape[1]), "purchases_covered": float(ok.mean()),
            "pca_variance_kept": float(pca.explained_variance_ratio_.sum())}
    print(f"  {p}: {U.shape[1]} dims -> {f.shape[1]} features | purchases covered {ok.mean():.2%} | "
          f"PCA keeps {info['pca_variance_kept']:.0%} of variance | {time.time()-t0:.0f}s", flush=True)
    return f, info, pca


ids = np.load(os.path.join(L1, "img_ids.npy"))
feats, info = [], {}
f, info["cnn"], _ = customer_features(unit(np.load(os.path.join(L1, "cnn.npy"))), ids, "cnn"); feats.append(f)
f, info["rn"], pca_rn = customer_features(unit(np.load(os.path.join(L1, "resnet.npy"))), ids, "rn"); feats.append(f)

# Control: H&M catalog labels, one block per attribute, scaled so each row has length 1.
art_zip = sorted(glob.glob(os.path.join(ROOT, "articles.csv*")))[0]
arts = pd.read_csv(art_zip, dtype={"article_id": np.int64})
arts = arts[arts["article_id"].isin(tx["art"].unique())].reset_index(drop=True)
cols = ["product_type_name", "colour_group_name", "perceived_colour_value_name", "perceived_colour_master_name",
        "graphical_appearance_name", "garment_group_name", "index_name", "section_name"]
onehot = pd.get_dummies(arts[cols].astype(str), dtype=np.float32).values / np.sqrt(len(cols))
f, info["cat"], _ = customer_features(onehot, arts["article_id"].values, "cat"); feats.append(f)

out = pd.concat(feats, axis=1)
out.to_parquet(os.path.join(L1, "customer_features.parquet"), index=False)
json.dump(info, open(os.path.join(L1, "feature_info.json"), "w"), indent=1)

# For the explainer figure: products at the two ends of ResNet taste axis 1.
rn_proj = pca_rn.transform(unit(np.load(os.path.join(L1, "resnet.npy"))))[:, 0]
bought = np.isin(ids, tx["art"].unique())
order = np.argsort(rn_proj[bought]); b_ids = ids[bought]
np.save(os.path.join(L1, "axis1_ends.npy"), np.stack([b_ids[order[:8]], b_ids[order[-8:]]]))
print(f"saved {out.shape[1]} features for {len(out):,} customers in {time.time()-t0:.0f}s")
