"""Proposed approach: ImageNet-pretrained CNNs adapted to ripeness classification.

Variants (all evaluated on exactly the same cross-validation folds as the baseline):
  probe_<arch>        frozen backbone features + logistic regression (C by inner CV)
  ft_<arch>_noaug     full fine-tuning, no data augmentation
  ft_<arch>_aug       full fine-tuning with augmentation (crop/flip/rotate/brightness/contrast;
                      NO hue jitter, because hue is the main ripeness signal)

Usage:
  python src/train_cnn.py --protocol random  --variants probe_mnv3 ft_mnv3_aug ... --seeds 0 1 2
  python src/train_cnn.py --protocol session --variants ...
  python src/train_cnn.py --final ft_mnv3_aug      # train on ALL photos -> models/rightripe.pt
"""
import argparse, json, os, time
import numpy as np
import torch, torch.nn as nn
import torchvision.transforms.v2 as T
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from common import ROOT, load_manifest, present_classes, build_model, normalize, metrics

torch.set_num_threads(max(1, os.cpu_count() or 1))
ARCH = {"mnv3": "mobilenetv3_large_100", "effb0": "efficientnet_b0"}
IMG = 224
HP = dict(epochs=15, batch=16, lr_head=1e-3, lr_backbone=1e-4, wd=1e-4, label_smoothing=0.1)

EVAL_TF = T.Compose([T.Resize((IMG, IMG), antialias=True), T.ToDtype(torch.float32, scale=True)])
AUG_TF = T.Compose([
    T.RandomResizedCrop(IMG, scale=(0.5, 1.0), ratio=(0.5, 2.0), antialias=True),
    T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
    T.RandomRotation(20),
    T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.1, hue=0.0),
    T.ToDtype(torch.float32, scale=True)])


def to_uint8_tensors(imgs):
    return [torch.from_numpy(i).permute(2, 0, 1).contiguous() for i in imgs]


def batchify(ts, tf):
    return torch.stack([normalize(tf(t)) for t in ts])


@torch.no_grad()
def predict_proba(model, ts):
    model.eval()
    out = []
    for i in range(0, len(ts), 32):
        out.append(torch.softmax(model(batchify(ts[i:i + 32], EVAL_TF)), 1))
    return torch.cat(out).numpy()


def freeze_bn(model):
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()


def finetune(arch, ts, y, n_classes, augment, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    model = build_model(ARCH[arch], n_classes)
    head = list(model.get_classifier().parameters())
    head_ids = {id(p) for p in head}
    body = [p for p in model.parameters() if id(p) not in head_ids]
    opt = torch.optim.AdamW([{"params": body, "lr": HP["lr_backbone"]},
                             {"params": head, "lr": HP["lr_head"]}], weight_decay=HP["wd"])
    steps = HP["epochs"] * int(np.ceil(len(ts) / HP["batch"]))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[HP["lr_backbone"], HP["lr_head"]], total_steps=steps, pct_start=0.15)
    counts = np.bincount(y, minlength=n_classes).astype(float)
    w = torch.tensor(len(y) / (n_classes * np.maximum(counts, 1)), dtype=torch.float32)
    lossf = nn.CrossEntropyLoss(weight=w, label_smoothing=HP["label_smoothing"])
    tf = AUG_TF if augment else EVAL_TF
    yt = torch.tensor(y)
    g = torch.Generator().manual_seed(seed)
    for ep in range(HP["epochs"]):
        model.train(); freeze_bn(model)  # tiny batches -> keep ImageNet BN statistics
        perm = torch.randperm(len(ts), generator=g)
        for i in range(0, len(ts), HP["batch"]):
            idx = perm[i:i + HP["batch"]]
            xb = batchify([ts[j] for j in idx], tf)
            loss = lossf(model(xb), yt[idx])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return model


_feat_cache = {}


def features(arch, ts):
    if arch not in _feat_cache:
        m = build_model(ARCH[arch], 0).eval()  # num_classes=0 -> pooled features
        with torch.no_grad():
            _feat_cache[arch] = torch.cat([m(batchify(ts[i:i + 32], EVAL_TF))
                                           for i in range(0, len(ts), 32)]).numpy()
    return _feat_cache[arch]


def run_variant(variant, ts, y, folds, n_classes, seed):
    kind, arch = variant.split("_")[0], variant.split("_")[1]
    probs = np.zeros((len(y), n_classes))
    if kind == "probe":
        F = features(arch, ts)
        for f in np.unique(folds):
            tr, te = folds != f, folds == f
            gs = GridSearchCV(LogisticRegression(max_iter=5000, class_weight="balanced"),
                              {"C": [0.01, 0.1, 1, 10]},
                              cv=StratifiedKFold(3, shuffle=True, random_state=seed))
            gs.fit(F[tr], y[tr])
            p = gs.predict_proba(F[te])
            probs[np.ix_(te, gs.classes_)] = p
    else:
        augment = variant.endswith("_aug")
        for f in np.unique(folds):
            tr = np.where(folds != f)[0]; te = np.where(folds == f)[0]
            model = finetune(arch, [ts[i] for i in tr], y[tr], n_classes, augment, seed * 100 + int(f))
            probs[te] = predict_proba(model, [ts[i] for i in te])
    return probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=["random", "session"], default="random")
    ap.add_argument("--variants", nargs="+", default=["probe_mnv3", "probe_effb0", "ft_mnv3_noaug",
                                                       "ft_mnv3_aug", "ft_effb0_aug"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--final", help="train this variant on all photos and save the app model")
    args = ap.parse_args()

    rows, imgs = load_manifest()
    ts = to_uint8_tensors(imgs)
    y, names, present = present_classes(rows)
    out = os.path.join(ROOT, "results"); os.makedirs(out, exist_ok=True)

    if args.final:
        arch = args.final.split("_")[1]
        model = finetune(arch, ts, y, len(names), args.final.endswith("_aug"), seed=0)
        os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
        torch.save(dict(state_dict=model.state_dict(), arch=ARCH[arch], classes=names, img=IMG),
                   os.path.join(ROOT, "models", "rightripe.pt"))
        print("saved models/rightripe.pt with classes", names)
        return

    if args.protocol == "random":
        folds = np.array([r["fold"] for r in rows])
    else:
        sess = sorted({r["session"] for r in rows})
        folds = np.array([sess.index(r["session"]) for r in rows])

    for v in args.variants:
        for s in args.seeds:
            t0 = time.time()
            probs = run_variant(v, ts, y, folds, len(names), s)
            pred = probs.argmax(1)
            m = metrics(y, pred)
            tag = f"{args.protocol}_{v}_s{s}"
            np.save(os.path.join(out, f"probs_{tag}.npy"), probs)
            json.dump(dict(variant=v, seed=s, protocol=args.protocol, classes=names, hp=HP,
                           metrics=m, seconds=time.time() - t0),
                      open(os.path.join(out, f"{tag}.json"), "w"), indent=1)
            print(f"{tag:32s} acc={m['acc']:.3f} f1={m['macro_f1']:.3f} "
                  f"severe={m['severe']:.3f}  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
