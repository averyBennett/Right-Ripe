"""Shared helpers: data loading, models, metrics."""
import csv, os
import numpy as np
import torch
from PIL import Image

CLASSES = ["underripe", "ripe", "overripe", "spoiled"]
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS = {  # pretrained ImageNet weights (timm releases on GitHub)
    "mobilenetv3_large_100": "https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-weights/mobilenetv3_large_100_ra-f55367f5.pth",
    "efficientnet_b0": "https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-weights/efficientnet_b0_ra-3dd342df.pth",
}


def load_manifest(data_dir=os.path.join(ROOT, "data")):
    rows = list(csv.DictReader(open(os.path.join(data_dir, "manifest.csv"))))
    for r in rows:
        r["label_idx"] = int(r["label_idx"]); r["fold"] = int(r["fold"])
    imgs = [np.array(Image.open(os.path.join(data_dir, "cache", r["filename"])).convert("RGB"))
            for r in rows]
    return rows, imgs


def present_classes(rows):
    """Classes that actually occur (spoiled has no photos yet) -> contiguous ids."""
    present = sorted({r["label_idx"] for r in rows})
    remap = {c: i for i, c in enumerate(present)}
    names = [CLASSES[c] for c in present]
    y = np.array([remap[r["label_idx"]] for r in rows])
    return y, names, present


def build_model(name, n_classes, weights_dir=os.path.join(ROOT, "weights")):
    import timm
    m = timm.create_model(name, pretrained=False)
    path = os.path.join(weights_dir, os.path.basename(WEIGHTS[name]))
    if not os.path.exists(path):
        os.makedirs(weights_dir, exist_ok=True)
        torch.hub.download_url_to_file(WEIGHTS[name], path)
    m.load_state_dict(torch.load(path, map_location="cpu"))
    m.reset_classifier(n_classes)
    return m


def to_tensor(img_uint8):
    t = torch.from_numpy(img_uint8).permute(2, 0, 1).float() / 255.0
    return t


def normalize(t):
    return (t - IMAGENET_MEAN) / IMAGENET_STD


# ---------------- metrics ----------------
def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    from sklearn.metrics import f1_score
    dist = np.abs(y - p)
    return dict(acc=float((y == p).mean()),
                macro_f1=float(f1_score(y, p, average="macro")),
                off_by_1=float((dist == 1).mean()),
                severe=float((dist >= 2).mean()))  # 2+ ordinal stages wrong


def bootstrap_ci(y, p, fn, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        vals.append(fn(y[i], p[i]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def mcnemar(y, pa, pb):
    """Exact McNemar test on paired correctness of two models."""
    from scipy.stats import binomtest
    a, b = (np.asarray(pa) == y), (np.asarray(pb) == y)
    n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
    if n01 + n10 == 0:
        return n01, n10, 1.0
    return n01, n10, float(binomtest(n01, n01 + n10, 0.5).pvalue)
