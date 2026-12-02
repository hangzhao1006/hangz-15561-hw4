"""UTD-MHAD inertial data: loading, validation and preprocessing.

Each recording is a MATLAB file ``aA_sS_tT_inertial.mat`` holding a ``d_iner``
array of shape (T, 6): 3-axis accelerometer (g) + 3-axis gyroscope (deg/s),
sampled at 50 Hz by a wearable sensor on the right wrist (or right thigh for
actions 22-27).

Split (standard UTD-MHAD cross-subject protocol, same as the original project):
    train / development : subjects 1, 3, 5, 7
    held-out test       : subjects 2, 4, 6, 8
The test subjects are never touched during model selection.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

import numpy as np
import scipy.io as sio

NUM_CLASSES = 27
NUM_CHANNELS = 6
SAMPLE_RATE_HZ = 50
TRAIN_SUBJECTS = (1, 3, 5, 7)
TEST_SUBJECTS = (2, 4, 6, 8)

# Recordings shorter than this (< 0.6 s) or longer than this (> 20 s) are
# outside anything seen in UTD-MHAD (107..326 samples) and are rejected.
MIN_LEN = 30
MAX_LEN = 1000

ACTIONS = [
    "right arm swipe left", "right arm swipe right", "right hand wave",
    "two hand front clap", "right arm throw", "cross arms in chest",
    "basketball shoot", "right hand draw X", "right hand draw circle (CW)",
    "right hand draw circle (CCW)", "draw triangle", "bowling",
    "front boxing", "baseball swing", "tennis forehand", "arm curl",
    "tennis serve", "two hand push", "right hand knock", "right hand catch",
    "pickup and throw", "jogging", "walking", "sit to stand", "stand to sit",
    "forward lunge", "squat",
]

_FNAME_RE = re.compile(r"^a(\d+)_s(\d+)_t(\d+)_inertial\.mat$")


class InvalidIMUInput(ValueError):
    """Raised when a recording cannot be used as model input."""


@dataclass
class Recording:
    x: np.ndarray  # (T, 6) float32, raw units
    label: int     # 0-based action index
    subject: int
    trial: int
    path: str


def parse_filename(fname: str) -> tuple[int, int, int]:
    m = _FNAME_RE.match(os.path.basename(fname))
    if m is None:
        raise InvalidIMUInput(
            f"Unexpected file name '{fname}'; expected aA_sS_tT_inertial.mat")
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def validate_signal(x, *, source: str = "input") -> np.ndarray:
    """Check a raw IMU array and return it as float32 (T, 6).

    Accepts (T, 6) or (6, T). Repairs short runs of missing values (NaN) by
    linear interpolation; rejects anything it cannot safely repair.
    """
    try:
        x = np.asarray(x, dtype=np.float64)
    except (TypeError, ValueError) as e:
        raise InvalidIMUInput(f"{source}: not numeric ({e})") from None
    if x.ndim != 2:
        raise InvalidIMUInput(f"{source}: expected a 2-D array (time x 6), got shape {x.shape}")
    if x.shape[1] != NUM_CHANNELS and x.shape[0] == NUM_CHANNELS:
        x = x.T
    if x.shape[1] != NUM_CHANNELS:
        raise InvalidIMUInput(
            f"{source}: expected 6 channels (3 accel + 3 gyro), got shape {x.shape}")
    T = x.shape[0]
    if T < MIN_LEN:
        raise InvalidIMUInput(f"{source}: only {T} samples (< {MIN_LEN}, i.e. < 0.6 s at 50 Hz)")
    if T > MAX_LEN:
        raise InvalidIMUInput(
            f"{source}: {T} samples (> {MAX_LEN}); segment the stream into single actions first")
    if np.isinf(x).any():
        raise InvalidIMUInput(f"{source}: contains infinite values")
    nan = np.isnan(x)
    if nan.any():
        frac = nan.mean()
        if frac > 0.10:
            raise InvalidIMUInput(f"{source}: {frac:.0%} of values missing (limit 10%)")
        t = np.arange(T)
        for c in range(NUM_CHANNELS):
            m = nan[:, c]
            if m.all():
                raise InvalidIMUInput(f"{source}: channel {c} is entirely missing")
            if m.any():
                x[m, c] = np.interp(t[m], t[~m], x[~m, c])
    if np.allclose(x.std(axis=0), 0):
        raise InvalidIMUInput(f"{source}: signal is constant (sensor disconnected?)")
    # Physical plausibility: the UTD-MHAD sensor range is +-8 g / +-1000 deg/s.
    if np.abs(x[:, :3]).max() > 16 or np.abs(x[:, 3:]).max() > 2000:
        raise InvalidIMUInput(
            f"{source}: values outside sensor range (accel in g, gyro in deg/s expected)")
    return x.astype(np.float32)


def load_mat(path: str) -> np.ndarray:
    if not os.path.isfile(path):
        raise InvalidIMUInput(f"File not found: {path}")
    try:
        mat = sio.loadmat(path)
    except Exception as e:  # corrupt / not a .mat file
        raise InvalidIMUInput(f"{path}: could not read MATLAB file ({e})") from None
    if "d_iner" not in mat:
        raise InvalidIMUInput(f"{path}: no 'd_iner' variable in file")
    return validate_signal(mat["d_iner"], source=os.path.basename(path))


def load_dataset(data_root: str) -> list[Recording]:
    folder = os.path.join(data_root, "Inertial")
    if not os.path.isdir(folder):
        folder = data_root
    files = sorted(f for f in os.listdir(folder) if f.endswith("_inertial.mat"))
    if not files:
        raise FileNotFoundError(
            f"No *_inertial.mat files under {data_root}. See README for download instructions.")
    recs = []
    for f in files:
        a, s, t = parse_filename(f)
        p = os.path.join(folder, f)
        recs.append(Recording(load_mat(p), a - 1, s, t, p))
    return recs


def split(recs, subjects):
    subjects = set(subjects)
    return [r for r in recs if r.subject in subjects]


# ---------------------------------------------------------------- preprocessing

def to_fixed_length(x: np.ndarray, length: int = 192, mode: str = "resample") -> np.ndarray:
    """(T, 6) -> (length, 6).

    mode='crop'     : original project behaviour - keep first `length` samples,
                      zero-pad short ones (drops the end of 31% of recordings).
    mode='resample' : stretch/squeeze the whole recording to `length` samples.
    """
    if mode == "crop":
        out = np.zeros((length, x.shape[1]), np.float32)
        n = min(length, len(x))
        out[:n] = x[:n]
        return out
    if mode == "resample":
        # linear interpolation (FFT resampling rings at the edges)
        src = np.linspace(0, 1, len(x))
        dst = np.linspace(0, 1, length)
        return np.stack([np.interp(dst, src, x[:, c]) for c in range(x.shape[1])],
                        axis=1).astype(np.float32)
    raise ValueError(f"unknown mode {mode}")


class Standardizer:
    """Per-channel z-score, statistics fitted on training recordings only."""

    def fit(self, signals):
        cat = np.concatenate(signals, axis=0)
        self.mean = cat.mean(0).astype(np.float32)
        self.std = (cat.std(0) + 1e-6).astype(np.float32)
        return self

    def __call__(self, x):
        return (x - self.mean) / self.std

    def state(self):
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_state(cls, s):
        o = cls()
        o.mean = np.asarray(s["mean"], np.float32)
        o.std = np.asarray(s["std"], np.float32)
        return o
