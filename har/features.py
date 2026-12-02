"""Hand-crafted statistical features for the classical-ML baseline (random forest).

Per channel (6 raw + accel magnitude + gyro magnitude = 8 signals), computed on
the whole recording and on its 3 equal-length thirds (start / middle / end) so
the model sees coarse temporal order:
    mean, std, min, max, 25/75 percentile, mean |first difference|
plus pairwise accel/gyro axis correlations and the recording duration.
"""

import numpy as np

_STATS = ("mean", "std", "min", "max", "p25", "p75", "mad")


def _signals(x):
    acc_mag = np.linalg.norm(x[:, :3], axis=1, keepdims=True)
    gyr_mag = np.linalg.norm(x[:, 3:], axis=1, keepdims=True)
    return np.concatenate([x, acc_mag, gyr_mag], axis=1)  # (T, 8)


def _stats(s):
    return np.concatenate([
        s.mean(0), s.std(0), s.min(0), s.max(0),
        np.percentile(s, 25, axis=0), np.percentile(s, 75, axis=0),
        np.abs(np.diff(s, axis=0)).mean(0),
    ])


def extract(x: np.ndarray) -> np.ndarray:
    """x: validated raw recording (T, 6) -> 1-D feature vector."""
    s = _signals(x)
    parts = [_stats(s)]
    for seg in np.array_split(s, 3):
        parts.append(_stats(seg))
    c = np.corrcoef(x.T)
    iu = np.triu_indices(6, 1)
    parts.append(np.nan_to_num(c[iu]))
    parts.append([len(x) / 50.0])
    return np.concatenate(parts).astype(np.float32)


def feature_names():
    sig = ["ax", "ay", "az", "gx", "gy", "gz", "|a|", "|g|"]
    names = []
    for seg in ("all", "1st", "2nd", "3rd"):
        for st in _STATS:
            names += [f"{seg}:{st}:{c}" for c in sig]
    iu = np.triu_indices(6, 1)
    names += [f"corr:{sig[i]}-{sig[j]}" for i, j in zip(*iu)]
    names.append("duration_s")
    return names
