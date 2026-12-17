"""Shared paths, time windows, metrics, plotting style and photo loading for the final project scripts."""
import os, io, time, zipfile
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "final_data", "fp")              # processed data (derived from Kaggle files: not committed)
RES = os.path.join(ROOT, "final_project", "results")        # result tables (CSV) and charts (PNG)
ZIP = os.path.join(ROOT, "h-and-m-personalized-fashion-recommendations.zip")
os.makedirs(DATA, exist_ok=True); os.makedirs(RES, exist_ok=True)

# ---------------- time windows (no target-week information may leak into features) ----------------
D0 = pd.Timestamp("2020-01-01")                             # day numbers count from here
def day(s): return (pd.Timestamp(s) - D0).days
TX_START = "2020-05-01"                                     # transactions kept for features
WEEKS = {"train1": ("2020-08-26", "2020-09-01"),            # training target weeks
         "train2": ("2020-09-02", "2020-09-08"),
         "val":    ("2020-09-09", "2020-09-15"),            # tuning / early stopping
         "test":   ("2020-09-16", "2020-09-22")}            # final test week
NEW_CUTOFF = "2020-08-26"     # articles first sold on/after this date are "new products": never used to train the CNN
RULES_WINDOW = ("2020-06-02", "2020-08-25")                 # basket rules mined before every target week
ATTRS = ["product_group", "product_type", "colour", "pattern", "index_group"]   # CNN targets
RAW = {"product_group": "product_group_name", "product_type": "product_type_name", "colour": "colour_group_name",
       "pattern": "graphical_appearance_name", "index_group": "index_group_name"}

T0 = time.time()
def log(*a): print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)

# ---------------- metrics ----------------
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             confusion_matrix)

def clf_metrics(y, proba, n_classes=None):
    """Accuracy, macro precision/recall/F1 and ROC-AUC (one-vs-rest macro for multi-class)."""
    proba = np.asarray(proba)
    if proba.ndim == 1:                                     # binary: proba of class 1
        pred = (proba >= 0.5).astype(int); auc = roc_auc_score(y, proba); avg = "binary"
    else:
        pred = proba.argmax(1); avg = "macro"
        present = np.unique(y)
        try:
            auc = roc_auc_score(y, proba[:, present] / proba[:, present].sum(1, keepdims=True),
                                multi_class="ovr", average="macro", labels=present)
        except ValueError:
            auc = np.nan
    return {"Accuracy": accuracy_score(y, pred), "Precision": precision_score(y, pred, average=avg, zero_division=0),
            "Recall": recall_score(y, pred, average=avg, zero_division=0),
            "F1": f1_score(y, pred, average=avg, zero_division=0), "ROC-AUC": auc}

def apk(actual, predicted, k=12):
    """Average precision at k (Kaggle H&M definition)."""
    if not actual: return 0.0
    score, hits = 0.0, 0
    for i, p in enumerate(predicted[:k]):
        if p in actual and p not in predicted[:i]:
            hits += 1; score += hits / (i + 1)
    return score / min(len(actual), k)

def map_hit(recs, actual, k=12):
    """MAP@k and hit rate@k over customers. recs: list of lists; actual: list of sets."""
    ap = [apk(a, r, k) for r, a in zip(recs, actual)]
    hit = [len(set(r[:k]) & a) > 0 for r, a in zip(recs, actual)]
    return float(np.mean(ap)), float(np.mean(hit))

# ---------------- charts ----------------
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100",
                                                           "#e87ba4", "#008300", "#6250d6", "#e34948")
SERIES = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]
GRAYB, INK, MUTED, GRID, SURF = "#b9b8b1", "#0b0b0b", "#5f5e5a", "#e1e0d9", "#fcfcfb"
SEQ = ["#cde2fb", "#86b6ef", "#2a78d6", "#104281"]

def style():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "figure.facecolor": SURF,
                         "axes.facecolor": SURF, "axes.edgecolor": GRID, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                         "axes.axisbelow": True, "axes.titleweight": "bold", "axes.titlesize": 12,
                         "axes.titlecolor": INK, "axes.titlelocation": "left", "legend.frameon": False})
    return plt

def save_fig(plt, name, title=None):
    if title: plt.gcf().suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=13, color=INK)
    plt.tight_layout(); plt.savefig(os.path.join(RES, name), dpi=180, facecolor=SURF); plt.close()

def plot_cm(plt, cm, labels, title, name, max_labels=40):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", ["#fcfcfb"] + SEQ)
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    n = len(labels); size = max(5.5, min(11, 0.32 * n + 2.5))
    fig, ax = plt.subplots(figsize=(size, size * 0.9)); ax.imshow(cmn, cmap=cmap, vmin=0, vmax=1); ax.grid(False)
    if n <= 14:
        for (i, j), v in np.ndenumerate(cmn):
            if v >= 0.02: ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                                  color="white" if v > 0.6 else INK)
    short = [str(l)[:22] for l in labels]
    ax.set_xticks(range(n)); ax.set_xticklabels(short, rotation=60, ha="right", fontsize=7 if n > 14 else 8.5)
    ax.set_yticks(range(n)); ax.set_yticklabels(short, fontsize=7 if n > 14 else 8.5)
    import textwrap                                   # wrap the title to the figure width so it is never clipped
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title("\n".join(textwrap.wrap(title, int(size * 7), break_on_hyphens=False)), loc="left", fontsize=11)
    save_fig(plt, name)

# ---------------- photos ----------------
_zf = None
def _init_zip():
    global _zf
    _zf = zipfile.ZipFile(ZIP)

def load_square(article_id, size=128):
    """Product photo as a size x size RGB array, centred on a white square (aspect ratio kept)."""
    from PIL import Image
    s = f"{int(article_id):010d}"
    im = Image.open(io.BytesIO(_zf.read(f"images/{s[:3]}/{s}.jpg"))); im.draft("RGB", (size * 2, size * 2))
    im = im.convert("RGB"); im.thumbnail((size, size))
    canvas = Image.new("RGB", (size, size), (255, 255, 255))
    canvas.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    return np.asarray(canvas, dtype=np.uint8)

def photo_ids():
    with zipfile.ZipFile(ZIP) as zf:
        return {int(n.split("/")[-1][:-4]) for n in zf.namelist() if n.startswith("images/") and n.endswith(".jpg")}
