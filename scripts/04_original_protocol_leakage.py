"""Step 4 - re-run the ORIGINAL project's IMU training protocol and measure
how much its reported number was inflated by test-set model selection.

Original PG-MoE `train_imu.py`: crop/zero-pad to 192 samples, no input
standardisation, no augmentation, no dropout, AdamW 1e-3, cosine schedule,
80 epochs - and after every epoch it evaluated on the TEST subjects and kept
the best epoch ("Best test accuracy: 82.33%").

Here we train exactly that way with 5 seeds and report both
    * best-epoch test accuracy   (what the original protocol reports - leaky)
    * final-epoch test accuracy  (what you would get with no peeking)

Output: results/original_protocol.json
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from har import cnn  # noqa: E402
from har import pipeline as P  # noqa: E402
from har.data import TEST_SUBJECTS, TRAIN_SUBJECTS, load_dataset, split, to_fixed_length  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]


def raw_arrays(recs):
    return np.stack([to_fixed_length(r.x, 192, "crop").T for r in recs]).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="data/UTD-MHAD")
    args = ap.parse_args()
    recs = load_dataset(args.data_root)
    train, test = split(recs, TRAIN_SUBJECTS), split(recs, TEST_SUBJECTS)
    Xtr, Xte = raw_arrays(train), raw_arrays(test)
    rows = []
    for seed in SEEDS:
        _, hist = cnn.train_cnn(Xtr, P.labels(train), epochs=80, seed=seed, augment_data=False,
                                dropout=0.0, X_val=Xte, y_val=P.labels(test))
        rows.append({"seed": seed, "best_epoch_acc": max(hist),
                     "best_epoch": int(np.argmax(hist)) + 1, "final_epoch_acc": hist[-1],
                     "curve": hist})
        print(f"seed {seed}: best-epoch {max(hist):.3f} (ep {np.argmax(hist)+1}) | final {hist[-1]:.3f}")
    best = [r["best_epoch_acc"] for r in rows]
    final = [r["final_epoch_acc"] for r in rows]
    out = {"reported_in_original_project": 0.8233, "runs": rows,
           "best_epoch_mean": float(np.mean(best)), "best_epoch_std": float(np.std(best)),
           "final_epoch_mean": float(np.mean(final)), "final_epoch_std": float(np.std(final))}
    print(f"best-epoch (leaky) {np.mean(best):.3f}+-{np.std(best):.3f} | "
          f"final-epoch {np.mean(final):.3f}+-{np.std(final):.3f}")
    os.makedirs("results", exist_ok=True)
    json.dump(out, open("results/original_protocol.json", "w"), indent=1)


if __name__ == "__main__":
    main()
