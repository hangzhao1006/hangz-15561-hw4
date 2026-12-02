"""Glue code shared by the scripts: turn recordings into model inputs and
fit / predict each of the three approaches."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from . import cnn, features, templates
from .data import Standardizer, to_fixed_length


def labels(recs):
    return np.array([r.label for r in recs])


def subjects(recs):
    return np.array([r.subject for r in recs])


# ---------------------------------------------------------------- CNN

def cnn_arrays(recs, std: Standardizer, length_mode: str, length=192):
    X = np.stack([std(to_fixed_length(r.x, length, length_mode)).T for r in recs])
    return X.astype(np.float32)


def fit_cnn(train_recs, cfg, seed, val_recs=None):
    std = Standardizer().fit([r.x for r in train_recs])
    X = cnn_arrays(train_recs, std, cfg["length_mode"])
    kw = {}
    if val_recs is not None:
        kw = dict(X_val=cnn_arrays(val_recs, std, cfg["length_mode"]), y_val=labels(val_recs))
    model, hist = cnn.train_cnn(X, labels(train_recs), epochs=cfg["epochs"], seed=seed,
                                augment_data=cfg["augment"], **kw)
    return model, std, hist


def predict_cnn(model, std, recs, cfg):
    return cnn.predict_proba(model, cnn_arrays(recs, std, cfg["length_mode"]))


# ---------------------------------------------------------------- random forest

def fit_rf(train_recs, cfg, seed=0):
    F = np.stack([features.extract(r.x) for r in train_recs])
    rf = RandomForestClassifier(n_estimators=500, max_features=cfg["max_features"],
                                min_samples_leaf=cfg["min_samples_leaf"],
                                random_state=seed, n_jobs=-1)
    rf.fit(F, labels(train_recs))
    return rf


def predict_rf(rf, recs):
    return rf.predict_proba(np.stack([features.extract(r.x) for r in recs]))


# ---------------------------------------------------------------- DTW templates

def dtw_scores(train_recs, test_recs, cfg):
    std = Standardizer().fit([r.x for r in train_recs])
    y = labels(train_recs)
    refs = [r.x for r in train_recs]
    if cfg["variant"] == "one_per_class":
        D_rr = templates.distance_block(refs, refs, std, cfg["window"])
        med = templates.medoids(D_rr, y)
        refs = [refs[i] for i in med]
        y = y[med]
    D = templates.distance_block([r.x for r in test_recs], refs, std, cfg["window"])
    return templates.scores_from_distances(D, y)
