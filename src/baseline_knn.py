"""Baseline: k-nearest neighbours on colour-histogram features.

Nested cross-validation: the outer 5 folds (from manifest.csv) give the test
predictions; inside each training fold a grid search (4-fold inner CV) picks
colour space, number of bins, k and neighbour weighting. No test image ever
influences hyperparameter choice.
"""
import json, os, time
import cv2
import numpy as np
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from common import ROOT, load_manifest, present_classes, metrics

FEAT_SIZE = 128


def color_hist(img, space, bins):
    im = cv2.resize(img, (FEAT_SIZE, FEAT_SIZE), interpolation=cv2.INTER_AREA)
    if space == "hsv":
        im = cv2.cvtColor(im, cv2.COLOR_RGB2HSV)
        ranges = [0, 180, 0, 256, 0, 256]
    elif space == "lab":
        im = cv2.cvtColor(im, cv2.COLOR_RGB2LAB)
        ranges = [0, 256, 0, 256, 0, 256]
    else:
        ranges = [0, 256, 0, 256, 0, 256]
    h = cv2.calcHist([im], [0, 1, 2], None, [bins] * 3, ranges).flatten()
    h /= h.sum()
    return np.sqrt(h)  # Hellinger mapping: Euclidean distance ~ Bhattacharyya


class HistKNN(BaseEstimator, ClassifierMixin):
    def __init__(self, space="hsv", bins=8, k=3, weights="uniform"):
        self.space, self.bins, self.k, self.weights = space, bins, k, weights

    def _f(self, X):
        return np.stack([color_hist(x, self.space, self.bins) for x in X])

    def fit(self, X, y):
        self.knn_ = KNeighborsClassifier(n_neighbors=self.k, weights=self.weights).fit(self._f(X), y)
        self.classes_ = self.knn_.classes_
        return self

    def predict(self, X):
        return self.knn_.predict(self._f(X))

    def predict_proba(self, X):
        return self.knn_.predict_proba(self._f(X))


GRID = dict(space=["rgb", "hsv", "lab"], bins=[4, 8, 12], k=[1, 3, 5, 7, 9],
            weights=["uniform", "distance"])


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=["random", "session"], default="random")
    args = ap.parse_args()
    rows, imgs = load_manifest()
    X = np.empty(len(imgs), dtype=object); X[:] = imgs
    y, names, _ = present_classes(rows)
    if args.protocol == "random":
        folds = np.array([r["fold"] for r in rows])
    else:
        sess = sorted({r["session"] for r in rows})
        folds = np.array([sess.index(r["session"]) for r in rows])
    pred = np.zeros(len(y), int); chosen = []
    t0 = time.time()
    for f in sorted(set(folds)):
        tr, te = folds != f, folds == f
        gs = GridSearchCV(HistKNN(), GRID, cv=StratifiedKFold(3, shuffle=True, random_state=int(f)),
                          scoring="accuracy", n_jobs=1)
        gs.fit(X[tr], y[tr])
        pred[te] = gs.predict(X[te])
        chosen.append(dict(fold=int(f), **gs.best_params_, inner_acc=round(gs.best_score_, 3)))
        print("fold", f, gs.best_params_, f"inner={gs.best_score_:.3f}",
              f"outer={(pred[te] == y[te]).mean():.3f}")

    # also log the full grid with plain 5-fold CV for the hyperparameter plot
    sweep = []
    for space in GRID["space"]:
        for bins in GRID["bins"]:
            for k in GRID["k"]:
                p = np.zeros(len(y), int)
                for f in sorted(set(folds)):
                    tr, te = folds != f, folds == f
                    p[te] = HistKNN(space, bins, k, "distance").fit(X[tr], y[tr]).predict(X[te])
                sweep.append(dict(space=space, bins=bins, k=k, acc=float((p == y).mean())))

    out = os.path.join(ROOT, "results")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"preds_{args.protocol}_knn_hist.csv"), "w") as fh:
        fh.write("filename,fruit,y,pred\n")
        for r, yy, pp in zip(rows, y, pred):
            fh.write(f"{r['filename']},{r['fruit']},{yy},{pp}\n")
    json.dump(dict(protocol=args.protocol, classes=names, chosen=chosen, sweep=sweep, metrics=metrics(y, pred),
                   seconds=time.time() - t0),
              open(os.path.join(out, f"{args.protocol}_knn_hist.json"), "w"), indent=1)
    print("nested-CV metrics:", metrics(y, pred))


if __name__ == "__main__":
    main()
