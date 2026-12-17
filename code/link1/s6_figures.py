"""
Link 1, step 6: charts for the write-up (reads the CSVs from step 5; no retraining).

  figures/link1/link1_auc_gain.png      AUC change from adding photo features, every model, with 95% CIs
  figures/link1/link1_control.png       Photos vs H&M catalog labels (gradient boosted trees)
  figures/link1/link1_families.png      What each photo feature family adds on its own (from s5b)
  figures/link1/link1_spread_drift.png  Return rate by style spread / taste drift, within shopping-day groups
  figures/link1/link1_taste_axis.png    What one "taste axis" looks like in actual products
"""
import os, io, zipfile
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
L1 = os.path.join(ROOT, "final_data", "link1"); FIG = os.path.join(ROOT, "figures", "link1")
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID, SURF = "#0b0b0b", "#5f5e5a", "#e1e0d9", "#fcfcfb"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "axes.edgecolor": GRID, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "axes.titleweight": "bold", "axes.titlesize": 13, "axes.titlecolor": INK,
                     "axes.titlelocation": "left", "legend.frameon": False})
def save(n): plt.tight_layout(); plt.savefig(os.path.join(FIG, n), dpi=200, facecolor=SURF); plt.close()

g = pd.read_csv(os.path.join(FIG, "link1_gains.csv"))
PTS = 100  # AUC shown as a percentage, so gains read as "points"

# 1 --- photo features vs baseline, every model
MODELS = ["Logistic Regression", "Decision Tree", "Random Forest", "Gradient Boosted Trees", "Neural Network (MLP)"]
fig, ax = plt.subplots(figsize=(9, 4.6))
for k, (to, col, lab) in enumerate([("+ Team CNN photos", BLUE, "Team CNN (128 numbers per photo)"),
                                    ("+ ResNet-50 photos", ORANGE, "ResNet-50 (2,048 numbers per photo)")]):
    d = g[(g.From == "Baseline") & (g.To == to)].set_index("Model").loc[MODELS]
    yy = np.arange(len(MODELS)) + (k - 0.5) * 0.28
    ax.errorbar(d["AUC gain"] * PTS, yy, xerr=[(d["AUC gain"] - d["AUC gain 95% CI low"]) * PTS,
                                                (d["AUC gain 95% CI high"] - d["AUC gain"]) * PTS],
                fmt="o", color=col, ms=6, lw=1.4, capsize=3, label=lab)
ax.axvline(0, color=MUTED, lw=1)
ax.set_yticks(range(len(MODELS))); ax.set_yticklabels([m.replace(" (MLP)", "") for m in MODELS])
ax.invert_yaxis(); ax.grid(axis="y", visible=False)
ax.set_xlabel("Change in AUC from adding photo features (percentage points, 95% CI)")
best = g[(g.From == "Baseline") & g.To.str.contains("photos")]["AUC gain"].max() * PTS
ax.set_title(f"Photo features change churn AUC by at most {best:.2f} points")
ax.legend(loc="lower left", fontsize=9.5)
save("link1_auc_gain.png")

# 2 --- control: are photos telling us anything the catalog labels don't?
ctrl = [("Baseline", "+ Catalog labels", "Catalog labels vs baseline"),
        ("+ Catalog labels", "+ Catalog + Team CNN", "+ Team CNN photos, on top of catalog labels"),
        ("+ Catalog labels", "+ Catalog + ResNet-50", "+ ResNet-50 photos, on top of catalog labels"),
        ("Baseline", "+ ResNet-50 photos", "ResNet-50 photos vs baseline (for reference)")]
d = pd.concat([g[(g.Model == "Gradient Boosted Trees") & (g.From == a) & (g.To == b)].assign(label=l) for a, b, l in ctrl])
fig, ax = plt.subplots(figsize=(9, 3.6))
yy = np.arange(len(d))
ax.errorbar(d["AUC gain"] * PTS, yy, xerr=[(d["AUC gain"] - d["AUC gain 95% CI low"]) * PTS,
                                            (d["AUC gain 95% CI high"] - d["AUC gain"]) * PTS],
            fmt="o", color=BLUE, ms=6, lw=1.4, capsize=3)
for y_, v in zip(yy, d["AUC gain"] * PTS):
    ax.annotate(f"{v:+.2f}", (v, y_), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9, color=INK)
ax.axvline(0, color=MUTED, lw=1); ax.set_yticks(yy); ax.set_yticklabels(d["label"]); ax.invert_yaxis()
ax.grid(axis="y", visible=False); ax.set_xlabel("Change in AUC (points, 95% CI), gradient boosted trees")
fig.suptitle("Photos add almost nothing beyond H&M's own catalog labels", x=0.01, ha="left", fontweight="bold", fontsize=13, color=INK)
save("link1_control.png")

# 3 --- what each feature family adds on its own (retrained, from s5b)
fam = pd.read_csv(os.path.join(FIG, "link1_feature_families.csv"))
fams = ["Taste profile (16)", "Style spread", "Taste drift", "All three"]
fig, ax = plt.subplots(figsize=(9, 3.8))
for k, (pm, col) in enumerate([("Team CNN", BLUE), ("ResNet-50", ORANGE)]):
    v = fam[fam["Photo model"] == pm].set_index("Feature family").loc[fams]
    yy = np.arange(len(fams)) + (k - 0.5) * 0.3
    ax.errorbar(v["AUC gain"] * PTS, yy, xerr=[(v["AUC gain"] - v["AUC gain 95% CI low"]) * PTS,
                                                (v["AUC gain 95% CI high"] - v["AUC gain"]) * PTS],
                fmt="o", color=col, ms=6, lw=1.4, capsize=3, label=pm)
ax.axvline(0, color=MUTED, lw=1); ax.set_yticks(range(len(fams))); ax.set_yticklabels(fams); ax.invert_yaxis()
ax.grid(axis="y", visible=False); ax.legend(fontsize=9.5, loc="center right")
ax.set_xlabel("Change in AUC when added alone to the baseline (points, 95% CI)")
ax.set_title("Only the taste profile adds anything (gradient boosted trees)")
save("link1_families.png")

# 4 --- return rate by style spread and taste drift, holding shopping days fixed
df = pd.read_csv(os.path.join(ROOT, "final_data", "tabular_customer_churn.csv"), usecols=["n_visits", "buys_again_30d"])
cf = pd.read_parquet(os.path.join(L1, "customer_features.parquet"), columns=["rn_style_spread", "rn_taste_drift"])
d = pd.concat([df, cf], axis=1)
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, col, lab in [(axes[0], "rn_style_spread", "Style spread, fifths (low = sticks to one look)"),
                     (axes[1], "rn_taste_drift", "Taste drift, fifths (low = last trip looked like the rest)")]:
    for v, c in [(2, BLUE), (3, ORANGE), (4, AQUA)]:
        s_ = d[d.n_visits == v]
        r = s_.groupby(pd.qcut(s_[col], 5, labels=False, duplicates="drop"), observed=True)["buys_again_30d"].mean() * 100
        ax.plot(np.arange(len(r)), r.values, color=c, lw=2, marker="o", ms=5, label=f"{v} shopping days")
    ax.set_xticks(range(5)); ax.set_xticklabels(["Lowest", "2", "3", "4", "Highest"]); ax.set_xlabel(lab)
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("Bought again in next 30 days (%)"); axes[0].set_ylim(0, 50)
axes[1].legend(fontsize=9.5, loc="lower left")
fig.suptitle("How often someone shops matters far more than how varied their style is", x=0.01, ha="left",
             fontweight="bold", fontsize=13, color=INK)
save("link1_spread_drift.png")

# 5 --- what taste axis 1 looks like
ends = np.load(os.path.join(L1, "axis1_ends.npy"))
zf = zipfile.ZipFile(os.path.join(ROOT, "h-and-m-personalized-fashion-recommendations.zip"))
fig, axes = plt.subplots(2, 8, figsize=(13, 4.4))
for r, row in enumerate(ends):
    for c, a in enumerate(row):
        s = f"{a:010d}"; im = Image.open(io.BytesIO(zf.read(f"images/{s[:3]}/{s}.jpg"))); im.draft("RGB", (300, 300))
        axes[r, c].imshow(im.convert("RGB")); axes[r, c].axis("off")
    axes[r, 0].set_title(["One end of taste axis 1", "Other end of taste axis 1"][r], fontsize=11, loc="left",
                         fontweight="bold", color=INK)
plt.suptitle("ResNet-50's main taste axis, learned from pixels alone: shoes at one end, tops and dresses at the other", x=0.01, ha="left",
             fontweight="bold", fontsize=13, color=INK)
save("link1_taste_axis.png")
print("figures written to", FIG)
