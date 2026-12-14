"""Collect every experiment, compute CIs / significance tests, draw the figures."""
import glob, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from common import ROOT, load_manifest, present_classes, metrics, bootstrap_ci, mcnemar

R, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)
BLUE, ORANGE, GRAY, INK, INK2 = "#257de0", "#f47230", "#9c9c9c", "#191919", "#666666"
NICE = {"knn_hist": "k-NN, colour histogram (baseline)",
        "probe_mnv3": "MobileNetV3, frozen + logistic reg.",
        "probe_effb0": "EfficientNet-B0, frozen + logistic reg.",
        "ft_mnv3_noaug": "MobileNetV3, fine-tuned, no aug.",
        "ft_mnv3_aug": "MobileNetV3, fine-tuned + aug.",
        "ft_effb0_aug": "EfficientNet-B0, fine-tuned + aug."}
ORDER = list(NICE)
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRAY, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False})

rows, _ = load_manifest()
y, names, _ = present_classes(rows)
fruit = np.array([r["fruit"] for r in rows])


def preds(protocol, variant, seed=0):
    if variant == "knn_hist":
        import csv
        return np.array([int(r["pred"]) for r in csv.DictReader(
            open(os.path.join(R, f"preds_{protocol}_knn_hist.csv")))])
    return np.load(os.path.join(R, f"probs_{protocol}_{variant}_s{seed}.npy")).argmax(1)


table, P = [], {}
for protocol in ["random", "session"]:
    for v in ORDER:
        seeds = sorted(int(f.split("_s")[-1][:-4]) for f in
                       glob.glob(os.path.join(R, f"probs_{protocol}_{v}_s*.npy"))) if v != "knn_hist" else [0]
        if v != "knn_hist" and not seeds:
            continue
        accs = [metrics(y, preds(protocol, v, s))["acc"] for s in seeds]
        p0 = preds(protocol, v, seeds[0]); P[(protocol, v)] = p0
        m = metrics(y, p0)
        lo, hi = bootstrap_ci(y, p0, lambda a, b: (a == b).mean())
        per_fruit = {f: float((p0[fruit == f] == y[fruit == f]).mean()) for f in ["banana", "orange"]}
        table.append(dict(protocol=protocol, variant=v, name=NICE[v], n_seeds=len(seeds),
                          acc_mean=float(np.mean(accs)), acc_std=float(np.std(accs)),
                          acc_seed0=m["acc"], ci_lo=lo, ci_hi=hi, macro_f1=m["macro_f1"],
                          off_by_1=m["off_by_1"], severe=m["severe"], **{f"acc_{k}": v2 for k, v2 in per_fruit.items()}))

# significance: every CNN variant vs baseline, and best CNN vs each other CNN (seed 0, paired)
sig = []
for protocol in ["random", "session"]:
    cnn = [t for t in table if t["protocol"] == protocol and t["variant"] != "knn_hist"]
    if not cnn:
        continue
    best = max(cnn, key=lambda t: t["acc_mean"])["variant"]
    for t in cnn:
        a_only, b_only, p = mcnemar(y, P[(protocol, t["variant"])], P[(protocol, "knn_hist")])
        sig.append(dict(protocol=protocol, a=t["variant"], b="knn_hist", a_right_b_wrong=a_only,
                        b_right_a_wrong=b_only, p=p))
        if t["variant"] != best:
            a_only, b_only, p = mcnemar(y, P[(protocol, best)], P[(protocol, t["variant"])])
            sig.append(dict(protocol=protocol, a=best, b=t["variant"], a_right_b_wrong=a_only,
                            b_right_a_wrong=b_only, p=p))

# severe-error test: is model A's rate of 2+-stage errors lower than the baseline's? (paired, exact)
from scipy.stats import binomtest
severe_tests = []
for protocol in ["random", "session"]:
    sb = np.abs(P[(protocol, "knn_hist")] - y) >= 2
    for t in [t for t in table if t["protocol"] == protocol and t["variant"] != "knn_hist"]:
        sa = np.abs(P[(protocol, t["variant"])] - y) >= 2
        n_b, n_a = int((sb & ~sa).sum()), int((sa & ~sb).sum())
        p = 1.0 if n_a + n_b == 0 else float(binomtest(n_a, n_a + n_b, 0.5).pvalue)
        severe_tests.append(dict(protocol=protocol, model=t["variant"], severe_model=int(sa.sum()),
                                 severe_knn=int(sb.sum()), p=p))
# per held-out session accuracy
sess = np.array([r["session"] for r in rows])
per_session = {v: {s_: float((P[("session", v)][sess == s_] == y[sess == s_]).mean()) for s_ in sorted(set(sess))}
               for v in ORDER if ("session", v) in P}

json.dump(dict(table=table, significance=sig, severe_tests=severe_tests, per_session=per_session, classes=names, n=len(y)),
          open(os.path.join(R, "summary.json"), "w"), indent=1)

# ---------- markdown tables for the report ----------
with open(os.path.join(R, "summary.md"), "w") as fh:
    for protocol in ["random", "session"]:
        fh.write(f"\n### Protocol: {protocol}\n\n| Model | Acc (mean ± sd over seeds) | Acc seed 0 [95% CI] | Macro-F1 | Off by 1 | Off by 2 (severe) | Banana acc | Orange acc |\n|---|---|---|---|---|---|---|---|\n")
        for t in [t for t in table if t["protocol"] == protocol]:
            fh.write(f"| {t['name']} | {t['acc_mean']:.3f} ± {t['acc_std']:.3f} (n={t['n_seeds']}) | {t['acc_seed0']:.3f} [{t['ci_lo']:.2f}, {t['ci_hi']:.2f}] | {t['macro_f1']:.3f} | {t['off_by_1']:.3f} | {t['severe']:.3f} | {t['acc_banana']:.3f} | {t['acc_orange']:.3f} |\n")
    fh.write("\n### McNemar exact tests (paired, seed 0)\n\n| Protocol | Model A | Model B | A right / B wrong | B right / A wrong | p |\n|---|---|---|---|---|---|\n")
    for s in sig:
        fh.write(f"| {s['protocol']} | {NICE[s['a']]} | {NICE[s['b']]} | {s['a_right_b_wrong']} | {s['b_right_a_wrong']} | {s['p']:.3f} |\n")
    fh.write("\n### Severe (2+ stage) errors vs baseline (paired exact test, seed 0)\n\n| Protocol | Model | Severe errors (model) | Severe errors (k-NN) | p |\n|---|---|---|---|---|\n")
    for s_ in severe_tests:
        fh.write(f"| {s_['protocol']} | {NICE[s_['model']]} | {s_['severe_model']} | {s_['severe_knn']} | {s_['p']:.4f} |\n")
    fh.write("\n### Leave-one-trip-out: accuracy on each held-out session\n\n| Model | " + " | ".join(sorted(set(sess))) + " |\n|---|" + "---|" * len(set(sess)) + "\n")
    for v, d in per_session.items():
        fh.write(f"| {NICE[v]} | " + " | ".join(f"{d[k]:.2f}" for k in sorted(d)) + " |\n")
print(open(os.path.join(R, "summary.md")).read())

# ---------- figure 1: accuracy by model and protocol ----------
vs = [v for v in ORDER if any(t["variant"] == v for t in table)]
fig, ax = plt.subplots(figsize=(8, 4.6))
yy = np.arange(len(vs))[::-1]
for k, (protocol, col, lab) in enumerate([("random", BLUE, "Random 5-fold split"),
                                          ("session", ORANGE, "Leave-one-shopping-trip-out")]):
    for i, v in enumerate(vs):
        t = next((t for t in table if t["protocol"] == protocol and t["variant"] == v), None)
        if t is None:
            continue
        yp = yy[i] + (0.19 if k == 0 else -0.19)
        ax.barh(yp, t["acc_seed0"], height=0.34, color=col, label=lab if i == 0 else None)
        ax.errorbar(t["acc_seed0"], yp, xerr=[[t["acc_seed0"] - t["ci_lo"]], [t["ci_hi"] - t["acc_seed0"]]],
                    fmt="none", ecolor=INK2, elinewidth=1, capsize=2)
        ax.text(t["ci_hi"] + 0.01, yp, f"{t['acc_seed0']:.0%}", va="center", fontsize=8.5, color=INK)
ax.set_yticks(yy); ax.set_yticklabels([NICE[v] for v in vs])
ax.axvline(0.8, color=GRAY, ls="--", lw=1); ax.text(0.805, yy[0] + 0.48, "80% target", color=INK2, fontsize=8.5)
ax.set_xlim(0, 1.12); ax.set_xlabel("Accuracy on our own photos (bars: 95% bootstrap CI)")
ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.02), ncol=2, frameon=False, fontsize=8.5)
ax.xaxis.grid(True, color="#e6e6e6"); ax.set_axisbelow(True)
plt.tight_layout(); plt.savefig(os.path.join(FIG, "fig_accuracy.png"), dpi=200); plt.close()

# ---------- figure 2: confusion matrices ----------
best_r = "ft_mnv3_aug"  # deployed model (best under the leave-one-trip-out protocol)
panels = [("random", "knn_hist"), ("random", best_r), ("session", "knn_hist"), ("session", best_r)]
panels = [p for p in panels if p in P]
fig, axes = plt.subplots(1, len(panels), figsize=(3.1 * len(panels), 3.2))
for ax, (protocol, v) in zip(np.atleast_1d(axes), panels):
    cm = confusion_matrix(y, P[(protocol, v)], labels=range(len(names)))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() * 0.55 else INK, fontsize=10)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=30, fontsize=8)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    short = "k-NN baseline" if v == "knn_hist" else NICE[v].split(",")[0] + " FT+aug"
    ax.set_title(f"{short}\n{'random split' if protocol == 'random' else 'leave-trip-out'}", fontsize=9)
plt.tight_layout(); plt.savefig(os.path.join(FIG, "fig_confusion.png"), dpi=200); plt.close()

# ---------- figure 3: k-NN hyperparameter sweep ----------
sw = json.load(open(os.path.join(R, "random_knn_hist.json")))["sweep"]
fig, axes = plt.subplots(1, 3, figsize=(9, 2.9), sharey=True)
for ax, bins in zip(axes, [4, 8, 12]):
    for space, col in [("rgb", BLUE), ("hsv", ORANGE), ("lab", "#00b894")]:
        pts = sorted((s["k"], s["acc"]) for s in sw if s["space"] == space and s["bins"] == bins)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, lw=2, marker="o", ms=4,
                label=space.upper())
    ax.set_title(f"{bins} bins per channel", fontsize=9); ax.set_xlabel("k (neighbours)")
    ax.yaxis.grid(True, color="#e6e6e6"); ax.set_axisbelow(True)
axes[0].set_ylabel("5-fold accuracy"); axes[0].legend(frameon=False, fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(FIG, "fig_knn_sweep.png"), dpi=200); plt.close()
print("best random-split CNN:", best_r)
