"""Step 5 - robustness and error handling.

(a) Perturbed-but-valid inputs: corrupt the TEST recordings in realistic ways
    and re-score all three approaches (models from step 3, unchanged).
(b) Invalid inputs: feed malformed recordings to the input validator and
    record what the system says.

Output: results/robustness.json
"""

import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from har import pipeline as P  # noqa: E402
from har.cnn import IMUCNN  # noqa: E402
from har.data import (TEST_SUBJECTS, TRAIN_SUBJECTS, InvalidIMUInput, Recording,  # noqa: E402
                      Standardizer, load_dataset, split, validate_signal)

RNG = np.random.default_rng(0)


def perturb(x, kind, level, ch_std):
    x = x.copy()
    if kind == "noise":            # additive sensor noise, sigma = level * channel std
        return x + RNG.normal(0, 1, x.shape).astype(np.float32) * level * ch_std
    if kind == "missing":          # random dropped samples -> NaN -> validator interpolates
        idx = RNG.choice(x.shape[0], int(level * x.shape[0]), replace=False)
        x[idx] = np.nan
        return validate_signal(x)
    if kind == "truncate":         # segmentation cut off the end of the action
        return x[: max(30, int(len(x) * (1 - level)))]
    if kind == "speed":            # same action performed faster (>1) or slower (<1)
        n = int(round(len(x) / level))
        src, dst = np.linspace(0, 1, len(x)), np.linspace(0, 1, n)
        return np.stack([np.interp(dst, src, x[:, c]) for c in range(6)], 1).astype(np.float32)
    if kind == "gyro_scale":       # mis-calibrated gyroscope gain
        x[:, 3:] *= level
        return x
    raise ValueError(kind)


SCENARIOS = [("clean", None)] + \
    [("noise", s) for s in (0.1, 0.25, 0.5)] + \
    [("missing", p) for p in (0.05, 0.10)] + \
    [("truncate", p) for p in (0.15, 0.30)] + \
    [("speed", f) for f in (0.8, 1.25)] + \
    [("gyro_scale", g) for g in (0.8, 1.2)]

INVALID_CASES = {
    "wrong number of channels (T x 3)": lambda: np.random.randn(150, 3),
    "too short (10 samples)": lambda: np.random.randn(10, 6),
    "too long (60 s continuous stream)": lambda: np.random.randn(3000, 6),
    "constant signal (sensor disconnected)": lambda: np.zeros((150, 6)),
    "contains +inf": lambda: np.where(np.arange(900).reshape(150, 6) == 7, np.inf, 0.1 * np.random.randn(150, 6)),
    "40% values missing": lambda: np.where(np.random.rand(150, 6) < 0.4, np.nan, np.random.randn(150, 6)),
    "wrong units (accel in m/s^2 ~ 9.8x)": lambda: np.c_[np.random.randn(150, 3) * 30, np.random.randn(150, 3)],
    "non-numeric": lambda: [["a"] * 6] * 150,
    "1-D array": lambda: np.random.randn(900),
    "transposed (6 x T) - accepted": lambda: np.c_[0.5 * np.random.randn(150, 3), 50 * np.random.randn(150, 3)].T,
    "3% missing - repaired": lambda: np.where(np.random.rand(150, 6) < 0.03, np.nan,
                                               np.c_[0.5 * np.random.randn(150, 3), 50 * np.random.randn(150, 3)]),
}


def main():
    sel = json.load(open("results/model_selection.json"))["selected"]
    recs = load_dataset("data/UTD-MHAD")
    train, test = split(recs, TRAIN_SUBJECTS), split(recs, TEST_SUBJECTS)
    y = P.labels(test)
    ch_std = Standardizer().fit([r.x for r in train]).std

    ck = torch.load("models/cnn_seed0.pt", weights_only=False)
    cnn = IMUCNN()
    cnn.load_state_dict(ck["state_dict"])
    cnn_std = Standardizer.from_state(ck["standardizer"])
    rf = P.fit_rf(train, sel["rf"], seed=0)

    res = {"scenarios": []}
    for kind, level in SCENARIOS:
        pert = test if kind == "clean" else [
            Recording(perturb(r.x, kind, level, ch_std), r.label, r.subject, r.trial, r.path) for r in test]
        row = {"kind": kind, "level": level}
        row["cnn"] = float((P.predict_cnn(cnn, cnn_std, pert, ck["config"]).argmax(1) == y).mean())
        row["random_forest"] = float((P.predict_rf(rf, pert).argmax(1) == y).mean())
        row["dtw_all"] = float((P.dtw_scores(train, pert, sel["dtw_all"]).argmax(1) == y).mean())
        res["scenarios"].append(row)
        print(f"{kind:10s} {str(level):5s}  CNN {row['cnn']:.3f}  RF {row['random_forest']:.3f}  "
              f"DTW {row['dtw_all']:.3f}")

    np.random.seed(0)
    res["invalid_inputs"] = []
    for name, make in INVALID_CASES.items():
        try:
            x = validate_signal(make(), source="input")
            outcome = f"accepted, shape {x.shape}"
            ok = True
        except InvalidIMUInput as e:
            outcome = str(e)
            ok = False
        res["invalid_inputs"].append({"case": name, "accepted": ok, "message": outcome})
        print(f"- {name}: {outcome}")
    json.dump(res, open("results/robustness.json", "w"), indent=1)


if __name__ == "__main__":
    main()
