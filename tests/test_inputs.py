"""Unit tests for input validation and preprocessing. Run: python -m pytest -q"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from har import features  # noqa: E402
from har.data import InvalidIMUInput, load_mat, parse_filename, to_fixed_length, validate_signal  # noqa: E402


def good(T=150):
    rng = np.random.default_rng(0)
    return np.c_[0.5 * rng.standard_normal((T, 3)), 50 * rng.standard_normal((T, 3))]


def test_valid_passes():
    x = validate_signal(good())
    assert x.shape == (150, 6) and x.dtype == np.float32


def test_transposed_is_fixed():
    assert validate_signal(good().T).shape == (150, 6)


@pytest.mark.parametrize("bad", [
    np.zeros((150, 6)),                 # constant
    np.random.randn(150, 3),            # 3 channels
    np.random.randn(10, 6),             # too short
    np.random.randn(5000, 6),           # too long
    np.random.randn(900),               # 1-D
    [["x"] * 6] * 100,                  # non-numeric
])
def test_rejected(bad):
    with pytest.raises(InvalidIMUInput):
        validate_signal(bad)


def test_inf_rejected():
    x = good()
    x[3, 2] = np.inf
    with pytest.raises(InvalidIMUInput):
        validate_signal(x)


def test_few_nans_interpolated():
    x = good()
    x[10:13, 0] = np.nan
    out = validate_signal(x)
    assert np.isfinite(out).all()
    assert np.isclose(out[11, 0], (x[9, 0] + x[13, 0]) / 2, atol=1e-4)


def test_many_nans_rejected():
    x = good()
    x[:40] = np.nan
    with pytest.raises(InvalidIMUInput):
        validate_signal(x)


def test_out_of_range_units_rejected():
    x = good()
    x[:, :3] *= 40
    with pytest.raises(InvalidIMUInput):
        validate_signal(x)


def test_missing_file():
    with pytest.raises(InvalidIMUInput):
        load_mat("does/not/exist.mat")


def test_bad_filename():
    with pytest.raises(InvalidIMUInput):
        parse_filename("walking_01.mat")
    assert parse_filename("a27_s8_t4_inertial.mat") == (27, 8, 4)


@pytest.mark.parametrize("mode", ["crop", "resample"])
@pytest.mark.parametrize("T", [107, 192, 326])
def test_fixed_length(mode, T):
    assert to_fixed_length(good(T).astype(np.float32), 192, mode).shape == (192, 6)


def test_features_finite_and_sized():
    f = features.extract(validate_signal(good()))
    assert np.isfinite(f).all() and len(f) == len(features.feature_names())
