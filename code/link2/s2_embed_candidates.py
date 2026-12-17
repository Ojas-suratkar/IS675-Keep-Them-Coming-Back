"""
Link 2, step 2: photo embeddings for every candidate product.

Link 1 already embedded every product bought in the observation window. Products
first sold later (mostly brand-new ones) are read from the Kaggle zip here and
passed through the same two networks: ResNet-50 (2048 numbers) and the trained
team CNN (128 numbers, weights from Link 1 step 3).

Output (final_data/link2/): new_ids.npy, new_resnet.npy (float16), new_cnn.npy (float32)
"""
import os, sys, time, zipfile
import numpy as np, pandas as pd
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "code", "link1"))
from s2_images import load, _init, ZIP          # same photo preprocessing as Link 1

L1 = os.path.join(ROOT, "final_data", "link1"); L2 = os.path.join(ROOT, "final_data", "link2")

if __name__ == "__main__":
    import torch, torch.nn as nn, torchvision
    t0 = time.time()
    prod = pd.read_parquet(os.path.join(L2, "products.parquet"))
    have = set(np.load(os.path.join(L1, "img_ids.npy")).tolist())
    with zipfile.ZipFile(ZIP) as zf:
        in_zip = {int(n.split("/")[-1][:-4]) for n in zf.namelist() if n.startswith("images/") and n.endswith(".jpg")}
    cand = prod.loc[prod.sold_in_window, "art"].values
    ids = np.array(sorted(set(cand) - have & in_zip), dtype=np.int64)
    print(f"candidates {len(cand):,} | already embedded {len(set(cand) & have):,} | "
          f"to embed now {len(ids):,} | no photo {len(set(cand) - have - in_zip):,}")

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    rn = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
    rn.fc = nn.Identity(); rn = rn.eval().to(dev)
    m = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    s = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    class CNN(nn.Module):  # identical to code/link1/s3_team_cnn.py
        def __init__(s_, k):
            super().__init__()
            def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                                nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
            s_.f = nn.Sequential(blk(3, 32), blk(32, 64), blk(64, 128))
            s_.h = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, k))
        def embed(s_, x): return s_.h[1](s_.h[0](s_.f(x)))
    ck = torch.load(os.path.join(L1, "cnn_weights.pt"), map_location=dev)
    cnn = CNN(len(ck["classes"])).to(dev); cnn.load_state_dict(ck["state"]); cnn.eval()
    cm, cs = ck["mean"].to(dev), ck["std"].to(dev)

    e_rn = np.zeros((len(ids), 2048), np.float16); e_cnn = np.zeros((len(ids), 128), np.float32)
    b64, b224, start = [], [], 0
    def flush():
        global start
        with torch.no_grad():
            x = torch.from_numpy(np.stack(b224)).to(dev).permute(0, 3, 1, 2).float().div_(255)
            e_rn[start:start + len(b224)] = rn((x - m) / s).cpu().numpy().astype(np.float16)
            x = torch.from_numpy(np.stack(b64)).to(dev).permute(0, 3, 1, 2).float().div_(255)
            e_cnn[start:start + len(b64)] = cnn.embed((x - cm) / cs).cpu().numpy()
        start += len(b224); b64.clear(); b224.clear()
    with Pool(8, initializer=_init) as pool:
        for a64, a224 in pool.imap(load, ids.tolist(), chunksize=32):
            b64.append(a64); b224.append(a224)
            if len(b224) == 128: flush()
    if b224: flush()
    np.save(os.path.join(L2, "new_ids.npy"), ids)
    np.save(os.path.join(L2, "new_resnet.npy"), e_rn); np.save(os.path.join(L2, "new_cnn.npy"), e_cnn)
    print(f"embedded {len(ids):,} photos in {time.time()-t0:.0f}s on {dev}")
