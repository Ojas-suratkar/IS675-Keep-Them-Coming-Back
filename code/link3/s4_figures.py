"""
Link 3, step 4: charts.
  figures/link3/link3_results.png     How well each kind of information forecasts new-product sales
  figures/link3/link3_robustness.png  The photo's gain on three different test periods (95% CIs)
"""
import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIG = os.path.join(ROOT, "figures", "link3")
BLUE, GRAYB = "#2a78d6", "#b9b8b1"
INK, MUTED, GRID, SURF = "#0b0b0b", "#5f5e5a", "#e1e0d9", "#fcfcfb"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "axes.edgecolor": GRID, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "legend.frameon": False})
def save(n): plt.tight_layout(); plt.savefig(os.path.join(FIG, n), dpi=200, facecolor=SURF); plt.close()

res = pd.read_csv(os.path.join(FIG, "link3_results.csv")).set_index("Features")
order = [("Team CNN photo only", "Team CNN photo only"), ("ResNet-50 photo only", "ResNet-50 photo only"),
         ("Catalog labels only", "Catalog labels only"), ("Catalog labels + ResNet-50 photo", "Catalog labels + photo"),
         ("Everything known at launch (no photo)", "Everything known at launch, no photo"),
         ("Everything + ResNet-50 photo", "Everything known at launch + photo")]
fig, ax = plt.subplots(figsize=(9, 3.9))
v = [res.loc[k, "R2"] * 100 for k, _ in order]; yy = np.arange(len(order))
ax.barh(yy, v, color=[BLUE if "photo" in lab.lower() and "no photo" not in lab.lower() else GRAYB for _, lab in order],
        height=0.62)
for y_, x in zip(yy, v): ax.text(x + 0.8, y_, f"{x:.1f}%", va="center", fontsize=10, color=INK)
ax.set_yticks(yy); ax.set_yticklabels([lab for _, lab in order]); ax.invert_yaxis(); ax.set_xlim(0, 75)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Sales differences explained (R², products launched Jul–Aug 2020)")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=BLUE, label="Uses the photo"), Patch(color=GRAYB, label="No photo")], loc="upper right", fontsize=9.5)
fig.suptitle("Forecasting a new product's first-month sales before it launches", x=0.01, ha="left",
             fontweight="bold", fontsize=13, color=INK)
save("link3_results.png")

rb = pd.read_csv(os.path.join(FIG, "link3_robustness.csv"))
fig, ax = plt.subplots(figsize=(8, 2.9)); yy = np.arange(len(rb))
ax.errorbar(rb["R2 gain"] * 100, yy, xerr=[(rb["R2 gain"] - rb["R2 gain CI low"]) * 100, (rb["R2 gain CI high"] - rb["R2 gain"]) * 100],
            fmt="o", color=BLUE, ms=6, lw=1.4, capsize=3)
for y_, x in zip(yy, rb["R2 gain"] * 100):
    ax.annotate(f"{x:+.1f}", (x, y_), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9.5, color=INK)
ax.axvline(0, color=MUTED, lw=1); ax.set_yticks(yy)
ax.set_yticklabels([f"{s} ({n:,} launches)" for s, n in zip(rb.Split, rb["Test launches"])]); ax.invert_yaxis()
ax.set_ylim(len(rb) - 0.4, -0.7); ax.grid(axis="y", visible=False)
ax.set_xlabel("Gain from adding the photo (points of R², 95% CI)")
fig.suptitle("The photo's gain is small: above zero in every period, statistically clear in two", x=0.01, ha="left", fontweight="bold",
             fontsize=13, color=INK)
save("link3_robustness.png")
print("figures written to", FIG)
