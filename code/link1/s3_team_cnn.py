"""
Link 1, step 3: retrain the team CNN and read out what it learned.

Same architecture, split, augmentation and schedule as code/image_analysis.py
(3 conv blocks -> 128 channels -> global average pool -> 9 product groups).
The original run did not save its weights, so it is retrained here (on the
Apple GPU if available) and its accuracy is checked against the original 0.860.

Then every photo from step 2 is passed through the trained network and the
128 numbers just before the final classification layer are kept: the CNN's
"embedding" of that product.

Outputs (final_data/link1/): cnn.npy float32 (N, 128), cnn_weights.pt
"""
import os, time, json
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
L1 = os.path.join(ROOT, "final_data", "link1")
dev = "mps" if torch.backends.mps.is_available() else "cpu"

ids = np.load(os.path.join(L1, "img_ids.npy"))
img64 = np.load(os.path.join(L1, "img64.npy"))
row = pd.Series(np.arange(len(ids)), index=ids)

m = pd.read_csv(os.path.join(ROOT, "final_data", "image_product_manifest.csv"), dtype={"article_id": str})
X = img64[row[m["article_id"].astype(np.int64)].values]
classes = sorted(m["label"].unique()); y = m["label"].map({c: i for i, c in enumerate(classes)}).values
tr, te = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=42)

torch.manual_seed(42)
def to_t(a): return torch.tensor(a, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
Xt = to_t(X)
mean, std = Xt[tr].mean((0, 2, 3), keepdim=True), Xt[tr].std((0, 2, 3), keepdim=True)
Xt = ((Xt - mean) / std).to(dev); yt = torch.tensor(y).to(dev)

class CNN(nn.Module):
    def __init__(s, k):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                            nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        s.f = nn.Sequential(blk(3, 32), blk(32, 64), blk(64, 128))
        s.h = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, k))
    def forward(s, x): return s.h(s.f(x))
    def embed(s, x): return s.h[1](s.h[0](s.f(x)))   # 128 numbers before dropout + final layer

net = CNN(len(classes)).to(dev); EP = 12
opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=EP * int(np.ceil(len(tr) / 128)))
trt = torch.tensor(tr); t0 = time.time()
for ep in range(EP):
    net.train(); perm = trt[torch.randperm(len(trt))]
    for i in range(0, len(perm), 128):
        b = perm[i:i + 128].to(dev); xb = Xt[b].clone()
        flip = torch.rand(len(b), device=dev) < 0.5; xb[flip] = xb[flip].flip(3)
        opt.zero_grad(); F.cross_entropy(net(xb), yt[b], label_smoothing=0.05).backward(); opt.step(); sched.step()
    net.eval()
    with torch.no_grad():
        pv = torch.cat([net(Xt[torch.tensor(te[i:i + 1024])]).argmax(1).cpu() for i in range(0, len(te), 1024)]).numpy()
    print(f"epoch {ep+1:2d}  test accuracy {accuracy_score(y[te], pv):.3f}  {time.time()-t0:.0f}s", flush=True)

acc, f1 = accuracy_score(y[te], pv), f1_score(y[te], pv, average="macro")
print(f"retrained CNN: accuracy {acc:.3f}, macro F1 {f1:.3f}  (original run: 0.860 / 0.856)")

# Embed every photo (purchased products + training set) with the trained network.
emb = np.zeros((len(ids), 128), np.float32)
with torch.no_grad():
    for i in range(0, len(ids), 2048):
        xb = ((to_t(img64[i:i + 2048]) - mean) / std).to(dev)
        emb[i:i + 2048] = net.embed(xb).cpu().numpy()
np.save(os.path.join(L1, "cnn.npy"), emb)
torch.save({"state": net.state_dict(), "mean": mean, "std": std, "classes": classes},
           os.path.join(L1, "cnn_weights.pt"))
json.dump({"accuracy": acc, "macro_f1": f1, "train_secs": time.time() - t0},
          open(os.path.join(L1, "cnn_check.json"), "w"), indent=1)
print(f"saved {emb.shape} embeddings")
