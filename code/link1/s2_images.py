"""
Link 1, step 2: read every needed product photo once.

Needed = every product bought in the observation window (from step 1) plus
the 25,329 products the team CNN is trained on (image_product_manifest.csv).
Photos are read straight from the Kaggle competition zip.

For each photo it saves:
  * a 64x64 copy on a white square canvas (same preprocessing as .work/resize.py),
    used to train and run the team CNN in step 3;
  * a 2048-number ResNet-50 embedding (ImageNet weights, final pooling layer),
    a stronger off-the-shelf "eye" to compare the team CNN against.

Outputs (final_data/link1/):
  img_ids.npy    int64   article_id for each row
  img64.npy      uint8   (N, 64, 64, 3)
  resnet.npy     float16 (N, 2048)
"""
import os, time, zipfile, io
import numpy as np, pandas as pd
from multiprocessing import Pool
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
L1 = os.path.join(ROOT, "final_data", "link1")
ZIP = os.path.join(ROOT, "h-and-m-personalized-fashion-recommendations.zip")
BATCH = 128

_zf = None
def _init():
    global _zf
    _zf = zipfile.ZipFile(ZIP)

def _square(im, size):
    im = im.copy(); im.thumbnail((size, size))
    canvas = Image.new("RGB", (size, size), (255, 255, 255))
    canvas.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    return np.asarray(canvas, dtype=np.uint8)

def load(a):
    s = f"{a:010d}"
    im = Image.open(io.BytesIO(_zf.read(f"images/{s[:3]}/{s}.jpg")))
    im.draft("RGB", (448, 448)); im = im.convert("RGB")
    return _square(im, 64), _square(im, 224)

if __name__ == "__main__":
    import torch, torchvision
    t0 = time.time()
    with zipfile.ZipFile(ZIP) as zf:
        in_zip = {int(n.split("/")[-1][:-4]) for n in zf.namelist()
                  if n.startswith("images/") and n.endswith(".jpg")}
    bought = pd.read_parquet(os.path.join(L1, "purchases.parquet"), columns=["art"])["art"].unique()
    manifest = pd.read_csv(os.path.join(ROOT, "final_data", "image_product_manifest.csv"),
                           dtype={"article_id": str})["article_id"].astype(np.int64).values
    ids = np.array(sorted((set(bought) | set(manifest)) & in_zip), dtype=np.int64)
    print(f"{len(ids):,} photos to process")

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    net = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
    net.fc = torch.nn.Identity(); net = net.eval().to(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    img64 = np.zeros((len(ids), 64, 64, 3), np.uint8)
    emb = np.zeros((len(ids), 2048), np.float16)

    def run(buf, start):
        x = torch.from_numpy(np.stack(buf)).to(dev).permute(0, 3, 1, 2).float().div_(255)
        with torch.no_grad():
            emb[start:start + len(buf)] = net((x - mean) / std).cpu().numpy().astype(np.float16)

    buf, start = [], 0
    with Pool(8, initializer=_init) as pool:
        for i, (a64, a224) in enumerate(pool.imap(load, ids.tolist(), chunksize=32)):
            img64[i] = a64; buf.append(a224)
            if len(buf) == BATCH:
                run(buf, start); start += BATCH; buf = []
            if (i + 1) % 10000 == 0:
                print(f"  {i+1:,} photos  {time.time()-t0:.0f}s", flush=True)
    if buf: run(buf, start)

    np.save(os.path.join(L1, "img_ids.npy"), ids)
    np.save(os.path.join(L1, "img64.npy"), img64)
    np.save(os.path.join(L1, "resnet.npy"), emb)
    print(f"done: {len(ids):,} photos in {time.time()-t0:.0f}s on {dev}")
