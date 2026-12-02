"""Step 2b - choose each model's "uncertain" threshold on training subjects only.

Collect out-of-fold probabilities (leave-one-subject-out within subjects
1,3,5,7) for the selected CNN and random-forest configurations. The threshold
is the confidence below which those out-of-fold predictions were wrong more
often than right. predict.py flags any prediction under its model's threshold
as UNCERTAIN.

Output: results/thresholds.json
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from har import pipeline as P  # noqa: E402
from har.data import TRAIN_SUBJECTS, load_dataset, split  # noqa: E402


def threshold(conf, correct):
    """Largest t such that predictions with confidence < t are correct < 50% of the time."""
    order = np.argsort(conf)
    c, ok = conf[order], correct[order]
    cum_acc = np.cumsum(ok) / np.arange(1, len(ok) + 1)
    below = np.where(cum_acc < 0.5)[0]
    return float(c[below[-1] + 1]) if len(below) and below[-1] + 1 < len(c) else float(c[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="data/UTD-MHAD")
    args = ap.parse_args()
    sel = json.load(open("results/model_selection.json"))["selected"]
    recs = split(load_dataset(args.data_root), TRAIN_SUBJECTS)
    oof = {"cnn": [], "random_forest": []}
    ys = []
    for s in TRAIN_SUBJECTS:
        tr = [r for r in recs if r.subject != s]
        va = [r for r in recs if r.subject == s]
        model, std, _ = P.fit_cnn(tr, sel["cnn"], seed=0)
        oof["cnn"].append(P.predict_cnn(model, std, va, sel["cnn"]))
        oof["random_forest"].append(P.predict_rf(P.fit_rf(tr, sel["rf"]), va))
        ys.append(P.labels(va))
    y = np.concatenate(ys)
    out = {}
    for k, v in oof.items():
        p = np.concatenate(v)
        conf, ok = p.max(1), p.argmax(1) == y
        t = threshold(conf, ok)
        out[k] = {"threshold": round(t, 3), "cv_fraction_flagged": float((conf < t).mean()),
                  "cv_acc_flagged": float(ok[conf < t].mean()) if (conf < t).any() else None,
                  "cv_acc_answered": float(ok[conf >= t].mean())}
        print(k, out[k])
    json.dump(out, open("results/thresholds.json", "w"), indent=1)


if __name__ == "__main__":
    main()
