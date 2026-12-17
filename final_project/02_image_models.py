"""
02 - Image models (Part A): read product attributes from photos.

Targets (multi-task): product_group (9), product_type (top 30 + Other), colour (top 12 + Other),
pattern (top 8 + Other), index_group (5; who the product is for).
Splits: 70/15/15 train/val/test stratified by product group; "test_new" = products first sold on or
after 2020-08-26, never used for training or tuning (the cold-start products of Part C).

Models
  Classic ML on hand-crafted features (HSV colour histograms of the product pixels, HOG, 16x16 thumbnail):
    Logistic Regression (baseline), Decision Tree, Random Forest, Gradient Boosted Trees (LightGBM).
    Tree hyperparameters tuned on product_group (val macro-F1), then reused for the other attributes.
  PyTorch:
    Small CNN from scratch, 64x64, one head per attribute; random search over optimizer (SGD/Adam),
    learning rate, batch size, depth, dropout (short runs), then full training with early stopping.
    ResNet-18 (ImageNet weights) at 128x128, shared backbone + 5 heads, loss = sum of cross-entropies,
    augmentation (flip, small rotation/scale/shift; no colour jitter because colour is a target),
    AdamW + cosine schedule + early stopping; learning rate tuned with short runs.
Exports: tags + 512-d "style fingerprint" for every cached product (final_data/fp/cnn_tags.parquet,
cnn_embeddings.parquet).
"""
import os, json, time, pickle
import numpy as np, pandas as pd
import lightgbm as lgb   # import before torch: on macOS the reverse order crashes (two OpenMP runtimes)
import torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)   # GPU does the heavy work; multi-threaded CPU torch ops deadlock when LightGBM's OpenMP is loaded
from matplotlib.colors import rgb_to_hsv
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from common import *
try:                       # python.org Python on macOS ships without CA certificates: use certifi's for the weight download
    import certifi; os.environ.setdefault("SSL_CERT_FILE", certifi.where())
except ImportError:
    pass

dev = "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(0); np.random.seed(0)

ds = pd.read_parquet(os.path.join(DATA, "img_dataset.parquet"))
row = pd.read_parquet(os.path.join(DATA, "img_index.parquet")).set_index("art")["row"]
cache = np.load(os.path.join(DATA, "img_cache_128.npy"), mmap_mode="r")
X = cache[np.sort(row[ds.art].values)]; X = X[np.argsort(np.argsort(row[ds.art].values))]   # in ds order
split = ds.split.values; TR, VA, TE, TN = (np.flatnonzero(split == s) for s in ("train", "val", "test", "test_new"))
CLASSES = {a: sorted(ds.loc[split == "train", a].unique()) for a in ATTRS}
Y = {a: ds[a].map({c: i for i, c in enumerate(CLASSES[a])}).fillna(-1).astype(int).values for a in ATTRS}
log(f"device {dev} | images {len(ds):,} | classes " + ", ".join(f"{a} {len(CLASSES[a])}" for a in ATTRS))
results, cms = [], {}

def record(model, a, proba, secs, extra=None):
    for name, idx in [("test", TE), ("test_new", TN)]:
        ok = Y[a][idx] >= 0
        m = clf_metrics(Y[a][idx][ok], proba[name][ok])
        results.append({"Model": model, "Attribute": a, "Split": name, **m, "Train time (s)": secs, **(extra or {})})
        cms[(model, a, name)] = confusion_matrix(Y[a][idx][ok], proba[name][ok].argmax(1), labels=range(len(CLASSES[a])))

# =============== classic ML on hand-crafted features ===============
def handcrafted(X128, chunk=2000):
    out = []
    for i in range(0, len(X128), chunk):
        x = X128[i:i + chunk].astype(np.float32).reshape(-1, 64, 2, 64, 2, 3).mean((2, 4)) / 255.0
        n = len(x); g = x.mean(-1); obj = (g < 0.92).astype(np.float32)          # product pixels (not background)
        hsv = rgb_to_hsv(x)
        hists = []
        for ch, nb in [(0, 18), (1, 8), (2, 8)]:                                 # colour of the product pixels
            b = np.minimum((hsv[..., ch] * nb).astype(int), nb - 1).reshape(n, -1)
            h = np.bincount((b + nb * np.arange(n)[:, None]).ravel(), weights=obj.reshape(n, -1).ravel(),
                            minlength=n * nb).reshape(n, nb)
            hists.append(h / np.maximum(h.sum(1, keepdims=True), 1))
        gx, gy = np.gradient(g, axis=2), np.gradient(g, axis=1)
        mag, ori = np.hypot(gx, gy), np.minimum((np.arctan2(gy, gx) % np.pi / np.pi * 9).astype(int), 8)
        cell = (np.arange(64)[:, None] // 16) * 4 + (np.arange(64)[None, :] // 16)   # 4x4 cells
        hb = (cell[None] * 9 + ori).reshape(n, -1) + 144 * np.arange(n)[:, None]
        hog = np.bincount(hb.ravel(), weights=mag.reshape(n, -1).ravel(), minlength=n * 144).reshape(n, 144)
        hog /= np.maximum(hog.reshape(n, 16, 9).sum(2).repeat(9, 1), 1e-6)
        thumb = g.reshape(n, 16, 4, 16, 4).mean((2, 4)).reshape(n, -1)
        objn = np.maximum(obj.sum((1, 2)), 1)[:, None]
        mean_rgb = (x * obj[..., None]).sum((1, 2)) / objn
        out.append(np.hstack(hists + [hog, thumb, obj.mean((1, 2))[:, None], mean_rgb]))
    return np.vstack(out).astype(np.float32)

t = time.time(); Fx = handcrafted(X); log(f"hand-crafted features {Fx.shape} in {time.time()-t:.0f}s")
sc = StandardScaler().fit(Fx[TR]); Fs = sc.transform(Fx)

def fit_classic(kind, params, a, tr=TR):
    y = Y[a]
    if kind == "Logistic Regression": m = LogisticRegression(max_iter=400, **params); Xf = Fs
    elif kind == "Decision Tree": m = DecisionTreeClassifier(random_state=0, **params); Xf = Fx
    elif kind == "Random Forest": m = RandomForestClassifier(n_jobs=-1, random_state=0, **params); Xf = Fx
    else:
        m = lgb.LGBMClassifier(n_estimators=600, verbose=-1, random_state=0, n_jobs=10, **params); Xf = Fx
        t = time.time(); m.fit(Xf[tr], y[tr], eval_set=[(Xf[VA], y[VA])], callbacks=[lgb.early_stopping(30, verbose=False)])
        return m, Xf, time.time() - t
    t = time.time(); m.fit(Xf[tr], y[tr]); return m, Xf, time.time() - t

def full_proba(m, Xf, a, idx):
    p = np.zeros((len(idx), len(CLASSES[a])), np.float32); p[:, m.classes_] = m.predict_proba(Xf[idx]); return p

GRID = {"Logistic Regression": [{"C": 0.1}, {"C": 1.0}],
        "Decision Tree": [{"max_depth": d, "min_samples_leaf": l} for d in (10, 16, None) for l in (5, 20)],
        "Random Forest": [{"n_estimators": 200, "max_depth": None, "max_features": "sqrt"},
                          {"n_estimators": 300, "max_depth": 25, "max_features": "sqrt"},
                          {"n_estimators": 200, "max_depth": None, "max_features": 0.1}],
        "Gradient Boosted Trees": [{"learning_rate": lr, "num_leaves": nl, "colsample_bytree": 0.5}
                                   for lr in (0.05, 0.1) for nl in (15, 31)]}
tuning, BEST = [], {}
for kind, grid in GRID.items():                      # tune on product_group, pick by validation macro-F1
    best = None
    for params in grid:
        m, Xf, secs = fit_classic(kind, params, "product_group")
        f1 = clf_metrics(Y["product_group"][VA], full_proba(m, Xf, "product_group", VA))["F1"]
        tuning.append({"Model": kind, "Params": json.dumps(params), "Val macro-F1 (product_group)": f1, "Secs": secs})
        if best is None or f1 > best[0]: best = (f1, params)
    BEST[kind] = best[1]; log(f"tuned {kind}: {best[1]} (val F1 {best[0]:.3f})")
for kind in GRID:
    for a in ATTRS:
        m, Xf, secs = fit_classic(kind, BEST[kind], a)
        record(kind, a, {"test": full_proba(m, Xf, a, TE), "test_new": full_proba(m, Xf, a, TN)}, secs,
               {"Params": json.dumps(BEST[kind])})
    log(f"{kind}: " + ", ".join(f"{r['Attribute']} F1 {r['F1']:.3f}" for r in results[-2 * len(ATTRS)::2]))

# =============== PyTorch ===============
Xd = torch.from_numpy(X).to(dev)                                  # uint8 (N,128,128,3) on the GPU
Yd = {a: torch.from_numpy(Y[a]).to(dev) for a in ATTRS}

class Heads(nn.Module):
    def __init__(s, d, drop):
        super().__init__(); s.drop = nn.Dropout(drop)
        s.h = nn.ModuleDict({a: nn.Linear(d, len(CLASSES[a])) for a in ATTRS})
    def forward(s, z): z = s.drop(z); return {a: s.h[a](z) for a in ATTRS}

class SmallCNN(nn.Module):
    def __init__(s, blocks=3, drop=0.3):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                            nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        w = [3, 32, 64, 128, 256][:blocks + 1]
        s.f = nn.Sequential(*[blk(w[i], w[i + 1]) for i in range(blocks)], nn.AdaptiveAvgPool2d(1), nn.Flatten())
        s.heads = Heads(w[-1], drop); s.size = 64
        s.mean = nn.Parameter(torch.tensor([0.80, 0.78, 0.77]).view(1, 3, 1, 1), requires_grad=False)
        s.std = nn.Parameter(torch.tensor([0.27, 0.28, 0.28]).view(1, 3, 1, 1), requires_grad=False)
    def embed(s, x): return s.f((x - s.mean) / s.std)
    def forward(s, x): return s.heads(s.embed(x))

class ResNetMT(nn.Module):
    def __init__(s, drop=0.2):
        super().__init__()
        import torchvision
        s.f = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        s.f.fc = nn.Identity(); s.heads = Heads(512, drop); s.size = 128
        s.mean = nn.Parameter(torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), requires_grad=False)
        s.std = nn.Parameter(torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), requires_grad=False)
    def embed(s, x): return s.f((x - s.mean) / s.std)
    def forward(s, x): return s.heads(s.embed(x))

def batch(idx, size, aug=False):
    x = Xd[idx].permute(0, 3, 1, 2).float().div_(255)
    if size != 128: x = F.avg_pool2d(x, 128 // size)
    if aug:                                                        # flip, rotate +-10 deg, scale 0.9-1.1, shift +-6%
        n = len(idx); ang = (torch.rand(n, device=dev) - 0.5) * (20 * np.pi / 180)
        sc_ = 0.9 + 0.2 * torch.rand(n, device=dev); fl = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
        th = torch.zeros(n, 2, 3, device=dev)
        th[:, 0, 0] = fl * torch.cos(ang) / sc_; th[:, 0, 1] = -torch.sin(ang) / sc_
        th[:, 1, 0] = fl * torch.sin(ang) / sc_; th[:, 1, 1] = torch.cos(ang) / sc_
        th[:, :, 2] = (torch.rand(n, 2, device=dev) - 0.5) * 0.12
        x = F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), padding_mode="border", align_corners=False)
    return x

@torch.no_grad()
def predict(model, idx, bs=512, emb=False):
    model.eval(); P = {a: [] for a in ATTRS}; E = []
    for i in range(0, len(idx), bs):
        x = batch(torch.as_tensor(idx[i:i + bs], device=dev), model.size)
        z = model.embed(x); out = model.heads(z)
        for a in ATTRS: P[a].append(F.softmax(out[a], 1).cpu())
        if emb: E.append(z.cpu())
    P = {a: torch.cat(P[a]).numpy() for a in ATTRS}
    return (P, torch.cat(E).numpy()) if emb else P

def val_score(model, idx=VA):
    P = predict(model, idx); return float(np.mean([(P[a].argmax(1) == Y[a][idx]).mean() for a in ATTRS]))

def train(model, cfg, tr_idx, epochs, patience=None, tag=""):
    model = model.to(dev); params = [p for p in model.parameters() if p.requires_grad]
    opt = (torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=1e-4) if cfg["opt"] == "adam"
           else torch.optim.SGD(params, lr=cfg["lr"], momentum=0.9, nesterov=True, weight_decay=1e-4))
    steps = epochs * int(np.ceil(len(tr_idx) / cfg["bs"]))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=steps, pct_start=0.15)
    tr_t = torch.as_tensor(tr_idx, device=dev); hist, best, best_state, bad = [], -1, None, 0; t0 = time.time()
    for ep in range(epochs):
        model.train(); perm = tr_t[torch.randperm(len(tr_t), device=dev)]
        for i in range(0, len(perm), cfg["bs"]):
            b = perm[i:i + cfg["bs"]]; out = model(batch(b, model.size, aug=True))
            loss = sum(F.cross_entropy(out[a], Yd[a][b], ignore_index=-1, label_smoothing=0.05) for a in ATTRS)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        v = val_score(model); hist.append(v)
        log(f"  {tag} epoch {ep+1}/{epochs} val mean accuracy {v:.3f} ({time.time()-t0:.0f}s)")
        if v > best: best, bad = v, 0; best_state = {k: x.detach().clone() for k, x in model.state_dict().items()}
        else:
            bad += 1
            if patience and bad >= patience: log(f"  {tag} early stop"); break
    model.load_state_dict(best_state); return model, hist, time.time() - t0

half = np.random.RandomState(0).permutation(TR)[: len(TR) // 2]   # tuning runs use half the training images
nn_tuning, curves = [], {}

# ---- small CNN from scratch: random search, then full training ----
CNN_GRID = [{"opt": "adam", "lr": 2e-3, "bs": 256, "drop": 0.3, "blocks": 3},
            {"opt": "adam", "lr": 2e-3, "bs": 128, "drop": 0.3, "blocks": 4},
            {"opt": "sgd", "lr": 0.05, "bs": 256, "drop": 0.3, "blocks": 4},
            {"opt": "adam", "lr": 5e-3, "bs": 256, "drop": 0.5, "blocks": 4}]
for cfg in CNN_GRID:
    torch.manual_seed(0); m, h, secs = train(SmallCNN(cfg["blocks"], cfg["drop"]), cfg, half, 3, tag="tune small CNN")
    nn_tuning.append({"Model": "Small CNN", "Config": json.dumps(cfg), "Val mean accuracy (3 epochs, half data)": h[-1], "Secs": secs})
best_cnn = max(nn_tuning, key=lambda r: r["Val mean accuracy (3 epochs, half data)"]); cfg = json.loads(best_cnn["Config"])
log(f"small CNN best config {cfg}")
torch.manual_seed(0); cnn, h, secs = train(SmallCNN(cfg["blocks"], cfg["drop"]), cfg, TR, 14, patience=3, tag="small CNN")
curves["Small CNN (64px, from scratch)"] = h
P = {"test": None, "test_new": None}; P["test"], P["test_new"] = predict(cnn, TE), predict(cnn, TN)
for a in ATTRS: record("Small CNN (PyTorch)", a, {k: P[k][a] for k in P}, secs, {"Params": json.dumps(cfg)})

# ---- ResNet-18 transfer learning: tune learning rate, then full training ----
for lr in (3e-4, 1e-3):
    torch.manual_seed(0); m, h, secs = train(ResNetMT(), {"opt": "adam", "lr": lr, "bs": 128}, half, 2, tag=f"tune ResNet lr={lr}")
    nn_tuning.append({"Model": "ResNet-18", "Config": json.dumps({"opt": "adamw", "lr": lr, "bs": 128}),
                      "Val mean accuracy (2 epochs, half data)": h[-1], "Secs": secs})
rn_rows = [r for r in nn_tuning if r["Model"] == "ResNet-18"]
lr = json.loads(max(rn_rows, key=lambda r: r["Val mean accuracy (2 epochs, half data)"])["Config"])["lr"]
log(f"ResNet-18 best lr {lr}")
torch.manual_seed(0); rn, h, secs = train(ResNetMT(), {"opt": "adam", "lr": lr, "bs": 128}, TR, 8, patience=2, tag="ResNet-18")
curves["ResNet-18 (128px, ImageNet pretrained)"] = h
P["test"], P["test_new"] = predict(rn, TE), predict(rn, TN)
for a in ATTRS: record("ResNet-18 multi-task (PyTorch)", a, {k: P[k][a] for k in P}, secs,
                       {"Params": json.dumps({"opt": "adamw", "lr": lr, "bs": 128, "epochs_max": 8})})
torch.save(rn.state_dict(), os.path.join(DATA, "resnet18_multitask.pt"))
pickle.dump({"results": results, "tuning": tuning, "nn_tuning": nn_tuning, "cms": cms, "curves": curves, "P": P},
            open(os.path.join(DATA, "A_checkpoint.pkl"), "wb"))   # lets the tables/charts/export below be re-run alone

# =============== results tables ===============
res = pd.DataFrame(results); res.round(4).to_csv(os.path.join(RES, "A_image_results.csv"), index=False)
pd.DataFrame(tuning).round(4).to_csv(os.path.join(RES, "A_classic_tuning.csv"), index=False)
pd.DataFrame(nn_tuning).round(4).to_csv(os.path.join(RES, "A_nn_tuning.csv"), index=False)
MODELS = list(dict.fromkeys(res.Model))
tab = res[res.Split == "test"].pivot(index="Model", columns="Attribute", values="F1").loc[MODELS, ATTRS]
tab["Train time (s), all attributes"] = res[res.Split == "test"].groupby("Model")["Train time (s)"].apply(
    lambda s: s.sum() if s.nunique() > 1 else s.iloc[0]).loc[MODELS]
tab.round(3).to_csv(os.path.join(RES, "A_image_f1_table.csv"))
log("\nTest macro-F1 by model and attribute:\n" + tab.round(3).to_string())
tabn = res[res.Split == "test_new"].pivot(index="Model", columns="Attribute", values="Accuracy").loc[MODELS, ATTRS]
log("\nAccuracy on NEW products (never seen in training):\n" + tabn.round(3).to_string())
for (mname, a, sp), cm in cms.items():
    pd.DataFrame(cm, index=CLASSES[a], columns=CLASSES[a]).to_csv(
        os.path.join(DATA, f"cm_{mname.split(' (')[0].replace(' ', '_')}_{a}_{sp}.csv"))
best = "ResNet-18 multi-task (PyTorch)"
rec = []
for a in ATTRS:
    cm = cms[(best, a, "test")]
    for i, c in enumerate(CLASSES[a]):
        rec.append({"Attribute": a, "Class": c, "Test images": int(cm[i].sum()), "Recall": cm[i, i] / max(cm[i].sum(), 1)})
pd.DataFrame(rec).round(3).to_csv(os.path.join(RES, "A_resnet_per_class_recall.csv"), index=False)

# =============== charts ===============
plt = style()
fig, ax = plt.subplots(figsize=(11, 4.2)); w = 0.8 / len(MODELS)
for i, mname in enumerate(MODELS):
    ax.bar(np.arange(len(ATTRS)) + (i - (len(MODELS) - 1) / 2) * w, tab.loc[mname, ATTRS].values, w,
           color=SERIES[i], label=mname.replace(" (PyTorch)", ""))
ax.set_xticks(range(len(ATTRS))); ax.set_xticklabels([a.replace("_", " ") for a in ATTRS]); ax.set_ylim(0, 1)
ax.set_ylabel("Test macro-F1"); ax.grid(axis="x", visible=False)
ax.legend(ncol=3, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.12))
save_fig(plt, "A_model_comparison.png", "Reading product attributes from photos: transfer learning wins on every attribute")
for a in ATTRS:
    plot_cm(plt, cms[(best, a, "test")], CLASSES[a], f"ResNet-18: {a.replace('_', ' ')} (row-normalised)", f"A_cm_resnet_{a}.png")
fig, ax = plt.subplots(figsize=(7, 3.6))
for i, (k, h) in enumerate(curves.items()): ax.plot(range(1, len(h) + 1), h, marker="o", color=SERIES[i], lw=2, label=k)
ax.set_xlabel("Epoch"); ax.set_ylabel("Validation accuracy (mean of 5 attributes)"); ax.legend(fontsize=9)
save_fig(plt, "A_learning_curves.png", "Learning curves (best checkpoint kept)")

# sample predictions: 8 fully correct and 8 with a mistake (product type or colour)
pt, pc = P["test"]["product_type"].argmax(1), P["test"]["colour"].argmax(1)
ok = (pt == Y["product_type"][TE]) & (pc == Y["colour"][TE]); rs = np.random.RandomState(1)
pick = list(rs.choice(np.flatnonzero(ok), 8, replace=False)) + list(rs.choice(np.flatnonzero(~ok), 8, replace=False))
fig, axes = plt.subplots(2, 8, figsize=(16, 5.4))
for ax, k in zip(axes.ravel(), pick):
    i = TE[k]; ax.imshow(X[i]); ax.axis("off")
    mark = "correct" if ok[k] else "WRONG"
    ax.set_title(f"{mark}\ntrue: {ds.product_type[i][:14]}, {ds.colour[i][:12]}\npred: "
                 f"{CLASSES['product_type'][pt[k]][:14]}, {CLASSES['colour'][pc[k]][:12]}", fontsize=7.5,
                 fontweight="bold" if not ok[k] else "normal", color=INK, loc="left")
save_fig(plt, "A_sample_predictions.png", "ResNet-18 on test photos: top row correct, bottom row has a mistake")

# =============== export tags + embeddings for every cached product ===============
all_art = pd.read_parquet(os.path.join(DATA, "img_index.parquet")).sort_values("row")
Xd = torch.from_numpy(np.asarray(cache)).to(dev)              # replace dataset tensor with the full cache
Pall, E = predict(rn, np.arange(len(all_art)), emb=True)
tags = pd.DataFrame({"art": all_art.art.values})
for a in ATTRS:
    tags[f"pred_{a}"] = np.array(CLASSES[a])[Pall[a].argmax(1)]; tags[f"conf_{a}"] = Pall[a].max(1).astype(np.float32)
tags.to_parquet(os.path.join(DATA, "cnn_tags.parquet"), index=False)
emb = pd.DataFrame(E.astype(np.float32), columns=[f"e{i}" for i in range(E.shape[1])]); emb.insert(0, "art", all_art.art.values)
emb.to_parquet(os.path.join(DATA, "cnn_embeddings.parquet"), index=False)
json.dump(CLASSES, open(os.path.join(DATA, "cnn_classes.json"), "w"))
log(f"exported tags + {E.shape[1]}-d embeddings for {len(tags):,} products | done")
