"""Fold-level normalisation arms for LOSO.

:func:`eeg_gnn.data.normalization.groupwise_zscore` runs at load time, before any
split, and z-scores every ``(subject, session)`` with its own full-session
statistics -- including the held-out subject's. The two arms here depend on the
fold's split, so they run inside the fold instead:

* :func:`train_stats_zscore` -- statistics fitted on training samples only.
* :func:`causal_running_zscore` -- online statistics, initialised from training
  samples and updated only with data already seen in the same recording.

Both are numpy-only and return a new array; neither reads a sample's label.
"""
from __future__ import annotations

import numpy as np

NORM_ARMS = ("full_session", "train_only", "causal")


def _fit_pooled_stats(X: np.ndarray, fit_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and variance per ``(node, feature)`` over the samples in ``fit_mask`` (float64)."""
    idx = np.flatnonzero(np.asarray(fit_mask))
    if idx.size == 0:
        raise ValueError("fit_mask selects no samples")
    s1 = np.zeros(X.shape[1:], dtype=np.float64)
    s2 = np.zeros(X.shape[1:], dtype=np.float64)
    for start in range(0, idx.size, 8192):  # chunked: avoids a float64 copy of the pool
        chunk = X[idx[start:start + 8192]].astype(np.float64)
        s1 += chunk.sum(axis=0)
        s2 += (chunk ** 2).sum(axis=0)
    mean = s1 / idx.size
    return mean, np.maximum(s2 / idx.size - mean ** 2, 0.0)


def train_stats_zscore(X: np.ndarray, fit_mask: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Z-score every sample with statistics fitted on ``fit_mask`` samples only.

    One mean and standard deviation per ``(node, feature)`` position, pooled over
    the training samples, applied unchanged to training, validation and test
    samples. No statistic depends on a sample outside ``fit_mask``.
    """
    mean, var = _fit_pooled_stats(X, fit_mask)
    std = np.sqrt(var)
    std[std < eps] = 1.0
    return ((X - mean) / std).astype(X.dtype)


def causal_running_zscore(
    X: np.ndarray,
    subjects: np.ndarray,
    sessions: np.ndarray,
    trials: np.ndarray,
    fit_mask: np.ndarray,
    decay: float = 0.99,
    eps: float = 1e-6,
) -> np.ndarray:
    """Online z-scoring per ``(subject, session)``, initialised from training statistics.

    Follows the adaptive feature normalisation CLISA describes (§4.4): the mean and
    variance used for the ``t``-th sample of a recording are

        w_t   = decay ** t
        mu_t  = w_t * mu_train  + (1 - w_t) * mean(x_1..x_t)
        var_t = w_t * var_train + (1 - w_t) * var(x_1..x_t)

    so sample ``t`` is normalised with itself and earlier samples of the same
    recording, never later ones. ``mu_train``/``var_train`` are pooled over
    ``fit_mask`` samples, as in :func:`train_stats_zscore`. Applied identically to
    training, validation and test recordings, so train and test see one transform.

    Time order is array order inside each group, which the SEED loader produces as
    trial index, then window index. Trial order is asserted from ``trials``
    (non-decreasing within a group); that trial index equals presentation order is
    an assumption, not checked here.
    """
    mu_tr, var_tr = _fit_pooled_stats(X, fit_mask)
    out = np.empty_like(X)
    group_ids = np.asarray(subjects).astype(np.int64) * 1000 + np.asarray(sessions).astype(np.int64)
    trials = np.asarray(trials)
    for g in np.unique(group_ids):
        idx = np.flatnonzero(group_ids == g)  # ascending index = array order
        if np.any(np.diff(trials[idx]) < 0):
            raise ValueError(f"group {g}: samples are not in trial order")
        x = X[idx].astype(np.float64)
        t = np.arange(1, idx.size + 1, dtype=np.float64)[:, None, None]
        run_mean = np.cumsum(x, axis=0) / t
        run_var = np.maximum(np.cumsum(x ** 2, axis=0) / t - run_mean ** 2, 0.0)
        w = decay ** t
        mu = w * mu_tr + (1.0 - w) * run_mean
        std = np.sqrt(w * var_tr + (1.0 - w) * run_var)
        std[std < eps] = 1.0
        out[idx] = ((x - mu) / std).astype(X.dtype)
    return out
