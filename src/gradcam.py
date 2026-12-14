"""Where does the fine-tuned CNN look?  Grad-CAM on held-out photos.

Trains MobileNetV3 (fine-tune + aug) on folds 1-4, then draws Grad-CAM heat maps
for fold-0 photos the model never saw. Heat on the fruit = good; heat on the
counter / store shelf = the model is using background shortcuts.
"""
import os
import numpy as np, torch, torch.nn.functional as F
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import ROOT, load_manifest, present_classes, normalize
from train_cnn import finetune, to_uint8_tensors, EVAL_TF


def gradcam(model, t_uint8):
    model.eval()
    x = normalize(EVAL_TF(t_uint8)).unsqueeze(0)
    feats = model.forward_features(x); feats.retain_grad()
    logits = model.forward_head(feats)
    c = int(logits.argmax())
    logits[0, c].backward()
    w = feats.grad.mean((2, 3), keepdim=True)
    cam = F.relu((w * feats).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=t_uint8.shape[1:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.detach().numpy(), c, torch.softmax(logits, 1)[0, c].item()


def main():
    rows, imgs = load_manifest()
    ts = to_uint8_tensors(imgs)
    y, names, _ = present_classes(rows)
    folds = np.array([r["fold"] for r in rows])
    tr = np.where(folds != 0)[0]; te = np.where(folds == 0)[0]
    model = finetune("mnv3", [ts[i] for i in tr], y[tr], len(names), True, seed=0)
    # 2 per (fruit, class) where available
    pick, seen = [], {}
    for i in te:
        k = (rows[i]["fruit"], y[i])
        if seen.get(k, 0) < 2:
            pick.append(i); seen[k] = seen.get(k, 0) + 1
    pick = pick[:10]
    fig, axes = plt.subplots(2, len(pick), figsize=(1.9 * len(pick), 5.2))
    for j, i in enumerate(pick):
        cam, c, conf = gradcam(model, ts[i])
        axes[0, j].imshow(imgs[i]); axes[1, j].imshow(imgs[i]); axes[1, j].imshow(cam, cmap="jet", alpha=0.45)
        ok = "OK" if c == y[i] else "WRONG"
        axes[0, j].set_title(f"true: {names[y[i]]}", fontsize=8)
        axes[1, j].set_title(f"pred: {names[c]} {conf:.0%} ({ok})", fontsize=8)
        for a in axes[:, j]:
            a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(ROOT, "figures", "fig_gradcam.png"), dpi=170)
    print("saved figures/fig_gradcam.png for", [rows[i]["filename"] for i in pick])


if __name__ == "__main__":
    main()
