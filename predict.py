"""Classify one IMU recording.

    python predict.py path/to/a5_s2_t1_inertial.mat            # random forest (default)
    python predict.py path/to/a5_s2_t1_inertial.mat --method cnn
    python predict.py my_recording.csv     # CSV: T rows x 6 columns
                                           # (ax ay az [g], gx gy gz [deg/s])

The random forest is the default because it had the highest cross-validation
accuracy on the training subjects (the pre-specified selection rule). The CNN
is the better choice when the sensor is noisy (see webpage, robustness section).

Prints the top-3 actions. A prediction is flagged UNCERTAIN when its
probability is below the model's threshold from results/thresholds.json
(chosen by cross-validation on training subjects: below it, predictions were
wrong more often than right). Invalid input never crashes the program: it prints the
reason and exits with status 2.
"""

import argparse
import json
import os
import sys

import numpy as np

from har.data import InvalidIMUInput, load_mat, validate_signal

DEFAULT_THRESHOLD = 0.5


def load_threshold(method):
    key = {"rf": "random_forest", "cnn": "cnn"}[method]
    try:
        return json.load(open("results/thresholds.json"))[key]["threshold"]
    except (OSError, KeyError, ValueError):
        return DEFAULT_THRESHOLD


def load_any(path):
    low = path.lower()
    if low.endswith(".mat"):
        return load_mat(path)
    if low.endswith((".csv", ".txt")):
        if not os.path.isfile(path):
            raise InvalidIMUInput(f"File not found: {path}")
        try:
            arr = np.genfromtxt(path, delimiter="," if low.endswith(".csv") else None)
        except Exception as e:
            raise InvalidIMUInput(f"{path}: could not parse ({e})") from None
        if arr.ndim == 2 and len(arr) and np.isnan(arr[0]).all():   # header row
            arr = arr[1:]
        return validate_signal(arr, source=os.path.basename(path))
    raise InvalidIMUInput(f"Unsupported file type: {path} (use .mat or .csv)")


def probs_rf(x, path):
    import joblib
    from har.features import extract
    ck = joblib.load(path)
    return ck["model"].predict_proba(extract(x)[None])[0], ck["actions"]


def probs_cnn(x, path):
    import torch
    from har.cnn import IMUCNN, predict_proba
    from har.data import Standardizer, to_fixed_length
    ck = torch.load(path, weights_only=False)
    model = IMUCNN()
    model.load_state_dict(ck["state_dict"])
    std = Standardizer.from_state(ck["standardizer"])
    inp = std(to_fixed_length(x, 192, ck["config"]["length_mode"])).T[None].astype(np.float32)
    return predict_proba(model, inp)[0], ck["actions"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--method", choices=["rf", "cnn"], default="rf")
    args = ap.parse_args()
    try:
        x = load_any(args.path)
    except InvalidIMUInput as e:
        print(f"Cannot classify: {e}", file=sys.stderr)
        sys.exit(2)
    model_path = {"rf": "models/rf_seed0.joblib", "cnn": "models/cnn_seed0.pt"}[args.method]
    if not os.path.isfile(model_path):
        print(f"Model file {model_path} not found - run scripts/03_final_evaluation.py first",
              file=sys.stderr)
        sys.exit(1)
    p, actions = (probs_rf if args.method == "rf" else probs_cnn)(x, model_path)
    top = np.argsort(-p)[:3]
    flag = "" if p[top[0]] >= load_threshold(args.method) else "  [UNCERTAIN - low confidence]"
    print(f"Prediction ({args.method}): {actions[top[0]]} ({p[top[0]]:.0%}){flag}")
    for i in top[1:]:
        print(f"   also possible: {actions[i]} ({p[i]:.0%})")


if __name__ == "__main__":
    main()
