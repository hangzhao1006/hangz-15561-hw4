"""Step 2 - choose hyper-parameters using ONLY the training subjects.

Leave-one-subject-out cross-validation inside subjects {1,3,5,7}: train on
three subjects, validate on the fourth, rotate. The held-out test subjects
{2,4,6,8} are not loaded here at all.

Output: results/model_selection.json (all CV scores + the chosen configs).
"""

import argparse
import itertools
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from har import pipeline as P  # noqa: E402
from har.data import TRAIN_SUBJECTS, load_dataset, split  # noqa: E402


def loso_folds(recs):
    for s in TRAIN_SUBJECTS:
        yield s, [r for r in recs if r.subject != s], [r for r in recs if r.subject == s]


def cv_cnn(recs, cfg, seed=0):
    accs, curves = [], []
    for s, tr, va in loso_folds(recs):
        model, std, hist = P.fit_cnn(tr, cfg, seed=seed, val_recs=va)
        accs.append(hist[-1])          # accuracy of the FINAL epoch only
        curves.append(hist)
    return accs, np.mean(curves, axis=0).tolist()


def cv_rf(recs, cfg):
    accs = []
    for s, tr, va in loso_folds(recs):
        rf = P.fit_rf(tr, cfg)
        accs.append(float((P.predict_rf(rf, va).argmax(1) == P.labels(va)).mean()))
    return accs


def cv_dtw(recs, cfg):
    accs = []
    for s, tr, va in loso_folds(recs):
        S = P.dtw_scores(tr, va, cfg)
        accs.append(float((S.argmax(1) == P.labels(va)).mean()))
    return accs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="data/UTD-MHAD")
    ap.add_argument("--out", default="results/model_selection.json")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    recs = split(load_dataset(args.data_root), TRAIN_SUBJECTS)
    print(f"Development set: {len(recs)} recordings from subjects {TRAIN_SUBJECTS}")
    res = {"protocol": "leave-one-subject-out CV within training subjects 1,3,5,7",
           "cnn": [], "rf": [], "dtw": []}

    # ---- CNN
    for length_mode, aug, epochs in itertools.product(["crop", "resample"], [False, True], [40, 80]):
        cfg = {"length_mode": length_mode, "augment": aug, "epochs": epochs}
        t = time.time()
        accs, curve = cv_cnn(recs, cfg)
        res["cnn"].append({"config": cfg, "fold_acc": accs, "mean_acc": float(np.mean(accs)),
                           "mean_curve": curve})
        print(f"CNN {cfg}: {np.mean(accs):.3f} {np.round(accs, 3)} ({time.time()-t:.0f}s)")

    # ---- Random forest
    for mf, leaf in itertools.product(["sqrt", 0.2], [1, 3]):
        cfg = {"max_features": mf, "min_samples_leaf": leaf}
        accs = cv_rf(recs, cfg)
        res["rf"].append({"config": cfg, "fold_acc": accs, "mean_acc": float(np.mean(accs))})
        print(f"RF  {cfg}: {np.mean(accs):.3f} {np.round(accs, 3)}")

    # ---- DTW template matching
    for variant, window in itertools.product(["one_per_class", "all"], [0.05, 0.1, 0.2, None]):
        cfg = {"variant": variant, "window": window}
        t = time.time()
        accs = cv_dtw(recs, cfg)
        res["dtw"].append({"config": cfg, "fold_acc": accs, "mean_acc": float(np.mean(accs))})
        print(f"DTW {cfg}: {np.mean(accs):.3f} {np.round(accs, 3)} ({time.time()-t:.0f}s)")

    best = lambda lst: max(lst, key=lambda e: e["mean_acc"])["config"]  # noqa: E731
    res["selected"] = {
        "cnn": best(res["cnn"]),
        "rf": best(res["rf"]),
        "dtw_one_per_class": best([e for e in res["dtw"] if e["config"]["variant"] == "one_per_class"]),
        "dtw_all": best([e for e in res["dtw"] if e["config"]["variant"] == "all"]),
    }
    print("Selected:", json.dumps(res["selected"], indent=1))
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
