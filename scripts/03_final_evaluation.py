"""Step 3 - one-time evaluation on the held-out test subjects {2,4,6,8}.

Each method is refit on ALL training subjects with the configuration chosen
in step 2 (results/model_selection.json), then scored on the test subjects
exactly once. Nothing in this script feeds back into model choices.

Outputs
    results/final_results.json      metrics for every method
    results/test_predictions.npz    per-recording scores (used for figures)
    models/cnn_seed0.pt             deployable CNN (+ standardizer + config)
    models/rf_seed0.joblib          deployable random forest
"""

import argparse
import json
import os
import sys
import time

import joblib
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from har import metrics as M  # noqa: E402
from har import pipeline as P  # noqa: E402
from har.data import ACTIONS, TEST_SUBJECTS, TRAIN_SUBJECTS, load_dataset, split  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="data/UTD-MHAD")
    ap.add_argument("--selection", default="results/model_selection.json")
    args = ap.parse_args()
    os.makedirs("results", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    sel = json.load(open(args.selection))["selected"]
    recs = load_dataset(args.data_root)
    train, test = split(recs, TRAIN_SUBJECTS), split(recs, TEST_SUBJECTS)
    y, subj = P.labels(test), P.subjects(test)
    print(f"train {len(train)} | test {len(test)}")
    out = {"selected_configs": sel, "actions": ACTIONS, "methods": {}}
    preds = {"y": y, "subject": subj}

    # ---- trivial reference: always predict the most frequent training class
    maj = np.bincount(P.labels(train), minlength=27).argmax()
    S = np.zeros((len(test), 27))
    S[:, maj] = 1
    out["methods"]["majority_class"] = M.summarize(y, S, subj)

    # ---- non-AI: DTW template matching
    for key in ("dtw_one_per_class", "dtw_all"):
        t = time.time()
        S = P.dtw_scores(train, test, sel[key])
        out["methods"][key] = M.summarize(y, S, subj)
        preds[key] = S
        print(f"{key}: acc {out['methods'][key]['accuracy']:.3f} ({time.time()-t:.0f}s)")

    # ---- classical ML: random forest on hand-crafted features
    rf_accs = []
    for seed in SEEDS:
        rf = P.fit_rf(train, sel["rf"], seed=seed)
        S = P.predict_rf(rf, test)
        rf_accs.append(float((S.argmax(1) == y).mean()))
        if seed == 0:
            out["methods"]["random_forest"] = M.summarize(y, S, subj)
            preds["random_forest"] = S
            imp = rf.feature_importances_
            joblib.dump({"model": rf, "config": sel["rf"], "actions": ACTIONS},
                        "models/rf_seed0.joblib", compress=3)
    from har.features import feature_names
    names = feature_names()
    top = np.argsort(-imp)[:15]
    out["methods"]["random_forest"]["seed_accuracies"] = rf_accs
    out["methods"]["random_forest"]["top_features"] = [[names[i], float(imp[i])] for i in top]
    print(f"random_forest: acc {np.mean(rf_accs):.3f} +- {np.std(rf_accs):.3f}")

    # ---- deep learning: 1-D CNN
    cfg = sel["cnn"]
    cnn_accs, f1s = [], []
    for seed in SEEDS:
        t = time.time()
        model, std, _ = P.fit_cnn(train, cfg, seed=seed)
        S = P.predict_cnn(model, std, test, cfg)
        s = M.summarize(y, S, subj)
        cnn_accs.append(s["accuracy"])
        f1s.append(s["macro_f1"])
        print(f"cnn seed {seed}: acc {s['accuracy']:.3f} ({time.time()-t:.0f}s)")
        if seed == 0:
            out["methods"]["cnn"] = s
            preds["cnn"] = S
            torch.save({"state_dict": model.state_dict(), "standardizer": std.state(),
                        "config": cfg, "actions": ACTIONS}, "models/cnn_seed0.pt")
    out["methods"]["cnn"]["seed_accuracies"] = cnn_accs
    out["methods"]["cnn"]["seed_macro_f1"] = f1s

    # ---- paired significance tests (seed-0 models, same test recordings)
    corr = {k: preds[k].argmax(1) == y for k in ("cnn", "random_forest", "dtw_all", "dtw_one_per_class")}
    out["mcnemar"] = {
        "cnn_vs_random_forest": M.mcnemar(corr["cnn"], corr["random_forest"]),
        "cnn_vs_dtw_all": M.mcnemar(corr["cnn"], corr["dtw_all"]),
        "random_forest_vs_dtw_all": M.mcnemar(corr["random_forest"], corr["dtw_all"]),
        "dtw_all_vs_dtw_one_per_class": M.mcnemar(corr["dtw_all"], corr["dtw_one_per_class"]),
    }
    # complementarity: how often at least one of CNN / RF is right
    out["oracle_cnn_or_rf"] = float((corr["cnn"] | corr["random_forest"]).mean())

    for k, v in out["methods"].items():
        print(f"{k:20s} acc {v['accuracy']:.3f}  CI {np.round(v['accuracy_ci95'], 3)}  "
              f"macroF1 {v['macro_f1']:.3f}  top3 {v['top3_accuracy']:.3f}")
    print(json.dumps(out["mcnemar"], indent=1))
    json.dump(out, open("results/final_results.json", "w"), indent=1)
    np.savez_compressed("results/test_predictions.npz", **preds)


if __name__ == "__main__":
    main()
