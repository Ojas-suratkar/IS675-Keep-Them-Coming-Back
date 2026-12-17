"""
Link 2, step 4: charts (reads step 3 outputs; no retraining).

  figures/link2/link2_hit12.png     How often 12 picks contain something the customer bought, by method
  figures/link2/link2_gains.png     What photos add, with 95% CIs, for all vs at-risk customers
  figures/link2/link2_examples.png  Random customers: past purchases and photo picks among brand-new products
"""
import os, io, json, zipfile
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
L2 = os.path.join(ROOT, "final_data", "link2"); FIG = os.path.join(ROOT, "figures", "link2")
BLUE, GRAYB = "#2a78d6", "#b9b8b1"
INK, MUTED, GRID, SURF = "#0b0b0b", "#5f5e5a", "#e1e0d9", "#fcfcfb"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "axes.edgecolor": GRID, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlecolor": INK,
                     "axes.titlelocation": "left", "legend.frameon": False})
def save(n): plt.tight_layout(); plt.savefig(os.path.join(FIG, n), dpi=200, facecolor=SURF); plt.close()

res = pd.read_csv(os.path.join(FIG, "link2_results.csv"))
LABEL = {"Random picks": "Random picks", "Best-sellers": "Last week's best-sellers",
         "Catalog labels only": "Catalog labels only", "Team CNN photos only": "Team CNN photos only",
         "ResNet-50 photos only": "ResNet-50 photos only",
         "Best-sellers + history + labels": "Full model, no photos",
         "... + team CNN photos": "Full model + team CNN photos", "... + ResNet-50 photos": "Full model + ResNet-50 photos"}
ORDER = list(LABEL)
PHOTO = {"Team CNN photos only", "ResNet-50 photos only", "... + team CNN photos", "... + ResNet-50 photos"}

# 1 --- Hit@12 by method
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
for ax, subset, ttl in [(axes[0], "All products", "All ~29,000 products on sale"),
                        (axes[1], "Brand-new products", "Brand-new products only")]:
    d = res[(res.Group == "All returning customers") & (res.Products == subset)].set_index("Method")
    d = d.loc[[m for m in ORDER if m in d.index]]
    yy = np.arange(len(d))
    ax.barh(yy, d["Hit@12"] * 100, color=[BLUE if m in PHOTO else GRAYB for m in d.index], height=0.62)
    for y_, v in zip(yy, d["Hit@12"] * 100):
        ax.text(v + d["Hit@12"].max() * 100 * 0.01, y_, f"{v:.1f}%", va="center", fontsize=9.5, color=INK)
    ax.set_yticks(yy); ax.set_yticklabels([LABEL[m] for m in d.index]); ax.invert_yaxis()
    ax.set_xlim(0, d["Hit@12"].max() * 100 * 1.18); ax.grid(axis="y", visible=False); ax.set_title(ttl)
    ax.set_xlabel("Bought at least one of the 12 picks (%)")
from matplotlib.patches import Patch
axes[1].legend(handles=[Patch(color=BLUE, label="Uses photos"), Patch(color=GRAYB, label="No photos")],
               loc="center right", fontsize=9.5)
fig.suptitle("If we emailed each returning customer 12 products, how often would they buy one?",
             x=0.01, ha="left", fontweight="bold", fontsize=13, color=INK)
save("link2_hit12.png")

# 2 --- gains with CIs
g = pd.read_csv(os.path.join(FIG, "link2_gains.csv")); g = g[g.Metric == "Hit@12"]
rows = [("Catalog labels only", "ResNet-50 photos only", "Photos alone vs labels alone"),
        ("Best-sellers + history + labels", "... + ResNet-50 photos", "Adding photos to the full model")]
fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), sharey=True)
for ax, subset in zip(axes, ["All products", "Brand-new products"]):
    labels = []
    for k, (a, b, lab) in enumerate(rows):
        for j, (grp, col) in enumerate([("All returning customers", BLUE), ("Customers the churn model flagged at risk", "#eb6834")]):
            r = g[(g.Group == grp) & (g.Products == subset) & (g.From == a) & (g.To == b)].iloc[0]
            y_ = k + (j - 0.5) * 0.3
            ax.errorbar(r.Gain * 100, y_, xerr=[[(r.Gain - r["95% CI low"]) * 100], [(r["95% CI high"] - r.Gain) * 100]],
                        fmt="o", color=col, ms=6, lw=1.4, capsize=3,
                        label=("All returning customers" if j == 0 else "Flagged at risk by churn model") if k == 0 else None)
            ax.annotate(f"{r.Gain*100:+.1f}", (r.Gain * 100, y_), xytext=(0, 7), textcoords="offset points",
                        ha="center", fontsize=9, color=INK)
        labels.append(lab)
    ax.axvline(0, color=MUTED, lw=1); ax.set_yticks(range(len(rows))); ax.set_yticklabels(labels); ax.invert_yaxis()
    ax.grid(axis="y", visible=False); ax.set_title(subset); ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.set_xlabel("Change in Hit@12 (percentage points, 95% CI)")
axes[0].legend(fontsize=9.5, loc="lower right")
fig.suptitle("What the photos add when picking products", x=0.01, ha="left", fontweight="bold", fontsize=13, color=INK)
save("link2_gains.png")

# 3 --- examples
ex = json.load(open(os.path.join(L2, "examples.json")))
zf = zipfile.ZipFile(os.path.join(ROOT, "h-and-m-personalized-fashion-recommendations.zip"))
def img(a):
    s = f"{a:010d}"; im = Image.open(io.BytesIO(zf.read(f"images/{s[:3]}/{s}.jpg"))); im.draft("RGB", (240, 240))
    return im.convert("RGB")
nrow = 3 * len(ex)
fig, axes = plt.subplots(nrow, 6, figsize=(11, 2.15 * nrow))
for e_i, e in enumerate(ex):
    for r_i, (key, title) in enumerate([("past", "Bought before (Feb–Aug)"),
                                        ("recs", "Photo model's top picks among brand-new products"),
                                        ("bought_new", "Brand-new products they actually bought next")]):
        row = 3 * e_i + r_i
        for c in range(6):
            ax = axes[row, c]; ax.axis("off")
            if c < len(e[key]):
                ax.imshow(img(e[key][c]))
                if key == "recs" and e["rec_hits"][c]:
                    ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, ec=BLUE, lw=4))
                    ax.text(0.5, -0.08, "bought", transform=ax.transAxes, ha="center", va="top", fontsize=9,
                            color=INK, fontweight="bold")
        axes[row, 0].set_title(f"Customer {e_i+1}: {title}" if r_i == 0 else title, fontsize=10.5, loc="left",
                               fontweight="bold", color=INK)
fig.suptitle("Photo picks match the look but not who it is for: adult buyers get toddler shoes and kids' dresses\n"
             "(three randomly chosen returning customers; a blue box would mark a pick they bought)",
             x=0.01, ha="left", fontweight="bold", fontsize=12.5, color=INK)
save("link2_examples.png")
print("figures written to", FIG)
