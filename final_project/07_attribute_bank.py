"""
07 - Attribute bank: everything the photo model can read about a product, for every product with a photo.

Builds on 06 (which tested 32 targets). Here the list is extended to ~85 detail attributes from H&M's written
descriptions (fit, length, neckline, sleeves, closures, details, fabric, texture, warmth), every product type with at
least 100 photos (not just the 30 the network was trained on), and three continuous measures from sales:
season (summer share minus winter share), price level within the product type, and launch strength within the type.

Method: linear (ridge) probes on the ResNet-18's 512-number fingerprint, 5-fold cross-validation grouped by design
(product_code), scored only on products the network never saw. Every product gets an out-of-fold photo score, so the
recommender (08) can use photo-read attributes even for brand-new products.

Leakage control: season, price and launch strength are computed from sales BEFORE 2020-08-26 (the first target week).

Outputs: final_data/fp/attr_bank.parquet (art, true values, photo scores), results/G_attribute_probe.csv,
G_fine_types.csv, G_continuous.csv, G_attribute_families.png, G_fine_types.png
"""
import os, json, time
import numpy as np, pandas as pd
import pyarrow.csv as pacsv, pyarrow.compute as pc
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from common import *

rng = np.random.default_rng(0)
A = pd.read_parquet(os.path.join(DATA, "articles.parquet"))
emb = pd.read_parquet(os.path.join(DATA, "cnn_embeddings.parquet"))
P = A.set_index("art").loc[emb.art.values].reset_index()
E = emb.drop(columns="art").values.astype(np.float32); pa_ = P.art.values
split = pd.read_parquet(os.path.join(DATA, "img_dataset.parquet"), columns=["art", "split"]).set_index("art").split
seen = P.art.map(split).isin(["train", "val"]).values; EVAL = ~seen
CAT = np.column_stack([pd.get_dummies(P[c].astype(str)).values for c in
                       ["product_type_name", "product_group_name", "colour_group_name", "graphical_appearance_name", "index_group_name"]]).astype(np.float32)
log(f"{len(P):,} products with photos; scored on {EVAL.sum():,} never seen by the network")

# ---------------- ~85 detail attributes from the written descriptions ----------------
d = P.detail_desc.fillna("").str.lower()
FAMILIES = {
 "Fit & shape": {"Oversized / loose": r"oversized|\bloose", "Relaxed fit": r"relaxed", "Slim fit": r"\bslim", "Fitted": r"\bfitted",
                 "Skinny": r"skinny", "Regular fit": r"regular fit", "Straight cut": r"straight", "Wide": r"\bwide",
                 "Flared": r"flare", "Tapered": r"tapered", "Cropped": r"cropped|\bcrop\b", "Boxy": r"boxy", "A-line": r"a-line",
                 "High waist": r"high waist", "Regular / low waist": r"regular waist|low waist|mid waist"},
 "Length": {"Mini": r"\bmini", "Knee-length": r"knee-length|knee length", "Calf-length / midi": r"calf-length|\bmidi",
            "Ankle-length": r"ankle-length|ankle length", "Maxi": r"\bmaxi", "Long": r"\blong\b(?! sleeve)"},
 "Neckline & collar": {"V-neck": r"v-neck", "Round neck": r"round neck", "Turtle / polo neck": r"turtle|polo-neck|polo neck",
                       "Off-the-shoulder": r"off-the-shoulder|off-shoulder", "Square neck": r"square neck", "Collar": r"collar",
                       "Lapels": r"lapel", "Hood": r"\bhood", "Stand-up collar": r"stand-up collar"},
 "Sleeves & straps": {"Sleeveless": r"sleeveless", "Short sleeves": r"short sleeve|short-sleeve", "Long sleeves": r"long sleeve",
                      "3/4 sleeves": r"3/4", "Puff / balloon sleeves": r"puff|balloon", "Raglan sleeves": r"raglan",
                      "Dropped shoulders": r"dropped shoulder", "Shoulder straps": r"shoulder strap", "Adjustable straps": r"adjustable"},
 "Closures": {"Zip": r"\bzip", "Buttons": r"\bbutton", "Press-studs": r"press-stud", "Drawstring": r"drawstring",
              "Elasticated waist": r"elasticated waist|elastication at the waist|elastic waist", "Tie / ties": r"\btie\b|\bties\b|tie belt",
              "Hook-and-eye": r"hook-and-eye", "Hook and loop (velcro)": r"hook and loop|hook-and-loop|velcro", "Lacing / laces": r"\blaces\b|lacing"},
 "Details": {"Pockets": r"pocket", "Belt": r"\bbelt", "Flounces / frills": r"flounce|frill|ruffle", "Pleats": r"pleat",
             "Slit": r"\bslit", "Embroidery": r"embroider", "Sequins / glitter": r"sequin|glitter|lurex|metallic",
             "Text / logo print": r"text print|\blogo", "Ribbing": r"ribbing|ribbed|\brib\b", "Smocking": r"smock",
             "Cut-out": r"cut-out|cutout", "Wrap style": r"wrapover|wrap-over|\bwrap\b", "Distressed / ripped": r"distressed|ripped|worn",
             "Washed": r"washed", "Underwired": r"underwire", "Padded cups": r"padded cup|moulded|molded", "Unlined": r"unlined",
             "Fully lined": r"\blined\b(?!.*unlined)"},
 "Fabric & texture": {"Cotton": r"cotton", "Organic cotton": r"organic cotton", "Recycled material": r"recycled", "Wool": r"\bwool",
                      "Cashmere": r"cashmere", "Linen": r"\blinen", "Denim": r"denim", "Jersey": r"jersey", "Knitted": r"\bknit",
                      "Fine-knit": r"fine-knit|fine knit", "Chunky / cable knit": r"chunky|cable", "Sweatshirt fabric": r"sweatshirt",
                      "Fleece": r"fleece", "Teddy / pile": r"teddy|\bpile", "Faux fur": r"faux fur", "Satin": r"satin", "Chiffon": r"chiffon",
                      "Crepe": r"cr[eê]pe", "Viscose": r"viscose", "Lyocell": r"lyocell", "Mesh": r"\bmesh", "Velour / velvet": r"velour|velvet",
                      "Corduroy": r"corduroy", "Imitation leather / leather": r"leather", "Suede": r"suede", "Lace": r"\blace\b",
                      "Waffle": r"waffle", "Terry": r"terry", "Twill": r"twill", "Poplin": r"poplin", "Stretch": r"stretch|elastane",
                      "Soft": r"\bsoft", "Glossy / shiny": r"glossy|shiny|sheen"},
 "Warmth": {"Padded": r"padded(?! cup)", "Quilted": r"quilted", "Warm (any: padded, quilted, fleece, teddy, faux fur, wadding)":
            r"padded(?! cup)|quilted|fleece|teddy|faux fur|wadding|thermal"},
}
ATTR, FAM = [], []
cols = {}
for fam, items in FAMILIES.items():
    for name, rx in items.items():
        y = d.str.contains(rx, regex=True).values.astype(np.float32)
        if y.sum() >= 300 and y.mean() >= 0.005: ATTR.append(name); FAM.append(fam); cols[name] = y
log(f"{len(ATTR)} detail attributes with at least 300 products (of {sum(len(v) for v in FAMILIES.values())} defined)")

# ---------------- sales before the first target week: season, price level, launch strength ----------------
CUT = day(WEEKS["train1"][0])                                             # 2020-08-26
tbl = pacsv.read_csv(os.path.join(ROOT, "transactions_train.csv"),
                     convert_options=pacsv.ConvertOptions(include_columns=["t_dat", "article_id", "price"]))
dayn = (tbl["t_dat"].cast("int32").to_numpy() - 18262).astype(np.int32); month = pc.month(tbl["t_dat"]).to_numpy()
amap = pd.Series(A.art.values, index=A.article_id.astype(np.int64).values)
art = amap.reindex(tbl["article_id"].to_numpy()).values.astype(np.int64); price = tbl["price"].to_numpy(); del tbl
keep = dayn < CUT; art, dayn, month, price = art[keep], dayn[keep], month[keep], price[keep]
n_all = np.bincount(art, minlength=len(A))
summer = np.bincount(art, weights=np.isin(month, [5, 6, 7, 8]), minlength=len(A)) / np.maximum(n_all, 1)
winter = np.bincount(art, weights=np.isin(month, [11, 12, 1, 2]), minlength=len(A)) / np.maximum(n_all, 1)
logp = np.bincount(art, weights=np.log(price), minlength=len(A)) / np.maximum(n_all, 1)
first = pd.Series(dayn).groupby(art).min().reindex(range(len(A))).values
first28 = np.bincount(art[dayn - first[art] < 28], minlength=len(A))
ptype = P.product_type_name.values
def within_type(v, ok):
    s = pd.Series(np.where(ok, v, np.nan)); return (s - s.groupby(ptype).transform("median")).values
season = np.where(n_all[pa_] >= 30, summer[pa_] - winter[pa_], np.nan)                       # +1 summer only, -1 winter only
price_level = within_type(logp[pa_], n_all[pa_] >= 10)                                        # log price vs type median
launched = (first[pa_] >= -365) & (first[pa_] <= CUT - 29)
launch_strength = within_type(np.log1p(first28[pa_]).astype(float), launched)                 # first-4-week sales vs type median
CONT = {"Season (summer share - winter share)": season, "Price level within type": price_level,
        "Launch strength within type (first 4 weeks)": launch_strength}

# ---------------- fine product types: every type with >= 100 photos ----------------
vc = P.product_type_name.value_counts(); TYPES = list(vc.index[vc >= 100])
heads = json.load(open(os.path.join(DATA, "cnn_classes.json")))["product_type"]
Ytype = (P.product_type_name.values[:, None] == np.array(TYPES)[None, :]).astype(np.float32)
Ytype[~np.isin(P.product_type_name.values, TYPES)] = np.nan
log(f"{len(TYPES)} product types with >= 100 photos ({sum(t in heads for t in TYPES)} of them were among the network's 30 classes)")

# ---------------- probes ----------------
folds = list(GroupKFold(5).split(E, groups=P.product_code.values))
def ridge_oof(X, Y, lams):
    X = ((X - X.mean(0)) / (X.std(0) + 1e-6)).astype(np.float64); I = np.eye(X.shape[1])
    out = {lam: np.full(Y.shape, np.nan) for lam in lams}; full = ~np.isnan(Y).any(0)
    for tr, te in folds:
        Xt = X[tr]; G = Xt.T @ Xt
        if full.any():
            fi = np.flatnonzero(full); Yf = Y[np.ix_(tr, fi)]; mu = Yf.mean(0); R = Xt.T @ (Yf - mu)
            for lam in lams: out[lam][np.ix_(te, fi)] = X[te] @ np.linalg.solve(G + lam * I, R) + mu
        sub = [j for j in np.flatnonzero(~full)]
        if sub:                                                            # targets on a common subset of rows share one solve
            pattern = {}
            for j in sub: pattern.setdefault(tuple(np.isnan(Y[tr, j])), []).append(j)
            for miss, js in pattern.items():
                ok = ~np.array(miss); Xo = Xt[ok]; Yo = Y[tr][ok][:, js]; mu = Yo.mean(0); Go = Xo.T @ Xo; R = Xo.T @ (Yo - mu)
                for lam in lams: out[lam][np.ix_(te, js)] = X[te] @ np.linalg.solve(Go + lam * I, R) + mu
    return out

Ybin = np.column_stack([cols[a] for a in ATTR]); Ycont = np.column_stack(list(CONT.values()))
Y = np.hstack([Ybin, Ycont, Ytype])
FEATS = {"photo": E, "catalog": CAT, "both": np.hstack([E, CAT])}
OOF = {}
for k, X in FEATS.items():
    t = time.time(); outs = ridge_oof(X, Y, (100.0, 1000.0, 3000.0))
    sc = {lam: np.mean([roc_auc_score(Ybin[seen, j], o[seen, j]) for j in range(len(ATTR))]) for lam, o in outs.items()}
    lam = max(sc, key=sc.get); OOF[k] = outs[lam]; log(f"probe on {k}: lambda {lam:g} ({time.time()-t:.0f}s)")

# binary attributes
rows = []
for j, a in enumerate(ATTR):
    m = EVAL; y = Ybin[m, j]; s = {k: OOF[k][m, j] for k in FEATS}
    idx = rng.integers(0, m.sum(), (100, m.sum()))
    bs = [roc_auc_score(y[i], s["photo"][i]) for i in idx]
    rows.append({"Attribute": a, "Family": FAM[j], "Products (scored)": int(m.sum()), "Share with attribute": y.mean(),
                 "AUC photo fingerprint": roc_auc_score(y, s["photo"]), "Photo 95% CI low": np.percentile(bs, 2.5),
                 "Photo 95% CI high": np.percentile(bs, 97.5), "AUC catalog labels": roc_auc_score(y, s["catalog"]),
                 "AUC photo + catalog": roc_auc_score(y, s["both"])})
res = pd.DataFrame(rows); res["Photo adds to catalog"] = res["AUC photo + catalog"] - res["AUC catalog labels"]
res.round(4).to_csv(os.path.join(RES, "G_attribute_probe.csv"), index=False)
fam = res.groupby("Family").agg(attributes=("Attribute", "size"), photo_median=("AUC photo fingerprint", "median"),
                                photo_min=("AUC photo fingerprint", "min"), photo_max=("AUC photo fingerprint", "max"),
                                catalog_median=("AUC catalog labels", "median"))
fam["photo beats catalog"] = res.assign(w=res["AUC photo fingerprint"] > res["AUC catalog labels"]).groupby("Family").w.sum()
fam = fam.sort_values("photo_median", ascending=False)
fam.round(3).to_csv(os.path.join(RES, "G_attribute_families.csv"))
log(f"\n{len(ATTR)} attributes: median AUC photo {res['AUC photo fingerprint'].median():.3f} "
    f"(catalog {res['AUC catalog labels'].median():.3f}); photo beats catalog on {(res['AUC photo fingerprint'] > res['AUC catalog labels']).sum()}; "
    f"photo improves catalog on {(res['Photo adds to catalog'] > 0).sum()}\n" + fam.round(3).to_string())

# continuous
crow = []
for j, k in enumerate(CONT):
    jj = len(ATTR) + j; m = EVAL & ~np.isnan(Ycont[:, j])
    crow.append({"Measure": k, "Products (scored)": int(m.sum()),
                 **{f"Spearman {f}": spearmanr(Ycont[m, j], OOF[f][m, jj]).correlation for f in FEATS}})
crow = pd.DataFrame(crow); crow.round(4).to_csv(os.path.join(RES, "G_continuous.csv"), index=False)
log("\n" + crow.round(3).to_string(index=False))

# fine types. A plain argmax over ridge scores always favours common types (coats get swallowed by jackets), so each
# type's score is put on a common scale first, using statistics from the SEEN products only (no evaluation rows).
o = len(ATTR) + len(CONT); hasT = ~np.isnan(Ytype[:, 0]); m = EVAL & hasT; yt = Ytype[m].argmax(1)
def type_scores(f):
    s = OOF[f][:, o:]; ref = s[seen & hasT]; return (s - ref.mean(0)) / ref.std(0)
TS = {f: type_scores(f) for f in FEATS}
tr = {}
for f in ["photo"]:                                  # catalog labels contain the type itself, so only photo is scored
    raw = OOF[f][m, o:].argmax(1); sc = TS[f][m]; top = np.argsort(-sc, 1)
    rec = [(top[yt == i, 0] == i).mean() for i in range(len(TYPES))]
    tr[f] = {"top-1 (plain argmax)": (raw == yt).mean(), "top-1": (top[:, 0] == yt).mean(),
             "top-3": (top[:, :3] == yt[:, None]).any(1).mean(), "balanced (mean recall)": np.mean(rec)}
maj = pd.Series(yt).value_counts(normalize=True).iloc[0]
pred = TS["photo"][m].argmax(1)
ftab = pd.DataFrame({"Type": TYPES, "Products (scored)": np.bincount(yt, minlength=len(TYPES)),
                     "Recall from photo fingerprint": [(pred[yt == i] == i).mean() for i in range(len(TYPES))],
                     "AUC one-vs-rest (photo)": [roc_auc_score(yt == i, TS["photo"][m, i]) for i in range(len(TYPES))],
                     "Among the network's 30 trained types": [t in heads for t in TYPES]}).sort_values("Recall from photo fingerprint", ascending=False)
ftab.round(3).to_csv(os.path.join(RES, "G_fine_types.csv"), index=False)
pd.DataFrame(tr).T.round(4).rename_axis("Features").to_csv(os.path.join(RES, "G_fine_types_summary.csv"))
untrained = ftab[~ftab["Among the network's 30 trained types"]]
log(f"\n{len(TYPES)} types (biggest type alone = {maj:.1%}):\n" + pd.DataFrame(tr).T.round(3).to_string() +
    f"\ntypes the network was never trained on: {len(untrained)}, median recall {untrained['Recall from photo fingerprint'].median():.0%}, "
    f"median one-vs-rest AUC {untrained['AUC one-vs-rest (photo)'].median():.3f}")

# ---------------- save the bank ----------------
bank = pd.DataFrame({"art": pa_})
for j, a in enumerate(ATTR):
    bank[f"t::{a}"] = Ybin[:, j].astype(np.int8); bank[f"p::{a}"] = OOF["photo"][:, j].astype(np.float32)
for j, k in enumerate(CONT):
    bank[f"t::{k}"] = Ycont[:, j].astype(np.float32); bank[f"p::{k}"] = OOF["photo"][:, len(ATTR) + j].astype(np.float32)
bank["p::type"] = np.array(TYPES)[TS["photo"].argmax(1)]
bank.to_parquet(os.path.join(DATA, "attr_bank.parquet"), index=False)
json.dump({"attributes": ATTR, "families": FAM, "continuous": list(CONT), "types": TYPES}, open(os.path.join(DATA, "attr_bank.json"), "w"))
log(f"saved attribute bank: {len(bank):,} products x ({len(ATTR)} attributes + {len(CONT)} measures + type)")

# ---------------- charts ----------------
plt = style()
order = fam.index.tolist(); fig, ax = plt.subplots(figsize=(9, 4.6))
for i, f_ in enumerate(order):
    r = res[res.Family == f_]
    ax.scatter(r["AUC photo fingerprint"], np.full(len(r), i) + rng.uniform(-0.15, 0.15, len(r)), s=14, color=ORANGE, alpha=0.75, lw=0)
    ax.plot([r["AUC catalog labels"].median()] * 2, [i - 0.32, i + 0.32], color=BLUE, lw=2.5)
    ax.plot([r["AUC photo fingerprint"].median()] * 2, [i - 0.32, i + 0.32], color=INK, lw=2.5)
ax.set_yticks(range(len(order))); ax.set_yticklabels([f"{f_} ({int(fam.loc[f_, 'attributes'])})" for f_ in order]); ax.invert_yaxis()
ax.set_xlim(0.5, 1.0); ax.grid(axis="y", visible=False); ax.set_xlabel("AUC on products the network never saw (0.5 = coin flip)")
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], marker="o", lw=0, color=ORANGE, label="one attribute, photo fingerprint"),
                   Line2D([], [], color=INK, lw=2.5, label="median, photo fingerprint"),
                   Line2D([], [], color=BLUE, lw=2.5, label="median, H&M catalog labels")], loc="lower left", fontsize=8.5)
save_fig(plt, "G_attribute_families.png", f"{len(ATTR)} product details read from photos, by family")
show = ftab[ftab.Type.isin(["Hoodie", "Sweater", "Cardigan", "Blazer", "Coat", "Jacket", "Scarf", "Hat/beanie", "Shirt", "Blouse",
                            "T-shirt", "Top", "Vest top", "Polo shirt", "Trousers", "Shorts", "Skirt", "Dress", "Jumpsuit/Playsuit",
                            "Leggings/Tights", "Boots", "Sneakers", "Sandals", "Bag", "Earring", "Necklace", "Sunglasses", "Gloves"])]
show = show.sort_values("Recall from photo fingerprint")
fig, ax = plt.subplots(figsize=(8.5, 0.3 * len(show) + 1.4)); yy = np.arange(len(show))
ax.barh(yy, show["Recall from photo fingerprint"], color=[ORANGE if not h else BLUE for h in show["Among the network's 30 trained types"]], height=0.65)
for y_, v in zip(yy, show["Recall from photo fingerprint"]): ax.text(v + 0.01, y_, f"{v:.0%}", va="center", fontsize=8.5, color=INK)
ax.set_yticks(yy); ax.set_yticklabels(show.Type, fontsize=8.5); ax.set_xlim(0, 1.1); ax.grid(axis="y", visible=False)
ax.set_xlabel(f"Share recognised correctly among all {len(TYPES)} types (never-seen products)")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=BLUE, label="type the network was trained on"), Patch(color=ORANGE, label="type it never learned (was 'Other')")],
          loc="lower right", fontsize=8.5)
save_fig(plt, "G_fine_types.png", f"Photos alone name the product type {tr['photo']['top-1']:.0%} of the time across {len(TYPES)} types")
log("done")
