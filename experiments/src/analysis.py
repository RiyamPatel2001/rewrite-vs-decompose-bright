"""Paired bootstrap, routing headroom and the R5/R6 router (experiments/protocol.md).

All inputs are per-query metric arrays aligned on the same query order. One
matrix of resample indices is drawn per domain and shared by every comparison.
Every statistic is recomputed in full inside each resample (clarification 4).
"""
import warnings

import numpy as np


def bootstrap_indices(n: int, resamples: int = 10000, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(resamples, n))


def summarize(point: float, samples: np.ndarray, ci: float = 95) -> dict:
    lo, hi = np.percentile(samples, [(100 - ci) / 2, 100 - (100 - ci) / 2])
    return {"estimate": float(point), "ci_low": float(lo), "ci_high": float(hi),
            "ci_excludes_zero": bool(lo > 0 or hi < 0)}


def _means(x: np.ndarray, idx: np.ndarray | None) -> np.ndarray | float:
    return x.mean() if idx is None else x[idx].mean(axis=1)


def oracle_gain(a: np.ndarray, b: np.ndarray, idx: np.ndarray | None = None):
    """mean(max(a, b) per query) - max(mean a, mean b)."""
    return _means(np.maximum(a, b), idx) - np.maximum(_means(a, idx), _means(b, idx))


def headroom(r5: np.ndarray, r6: np.ndarray, r5b: np.ndarray, idx: np.ndarray | None = None) -> dict:
    routing, noise = oracle_gain(r5, r6, idx), oracle_gain(r5, r5b, idx)
    return {"routing_gain": routing, "noise_gain": noise, "headroom": routing - noise}


def headroom_report(r5, r6, r5b, idx, ci=95) -> dict:
    point, boot = headroom(r5, r6, r5b), headroom(r5, r6, r5b, idx)
    return {k: summarize(point[k], boot[k], ci) for k in point}


def paired_diff(a: np.ndarray, b: np.ndarray, idx: np.ndarray, ci=95) -> dict:
    d = a - b
    return summarize(d.mean(), _means(d, idx), ci)


def gain_over_better_fixed(routed: np.ndarray, r5: np.ndarray, r6: np.ndarray, idx: np.ndarray | None = None):
    return _means(routed, idx) - np.maximum(_means(r5, idx), _means(r6, idx))


# ---------- router features ----------

def score_gap(scores: list[float]) -> tuple[float, bool]:
    """(score1 - score10) / score1; 0 when score1 <= 0 (clarification 10). Returns (value, was_zeroed)."""
    s1, s10 = scores[0], scores[9]
    if s1 <= 0:
        return 0.0, True
    return (s1 - s10) / s1, False


def top10_overlap(a: list[str], b: list[str]) -> float:
    """Shared documents in the two top-10 lists / 10 (lists already exclude excluded_ids)."""
    return len(set(a[:10]) & set(b[:10])) / 10


def router_labels(r5: np.ndarray, r6: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Label 1 (R6) if nDCG@10(R6) > nDCG@10(R5), else 0 (R5); weight = |difference|."""
    return (r6 > r5).astype(int), np.abs(r6 - r5)


def cv_router(X: np.ndarray, y: np.ndarray, w: np.ndarray, folds: int = 5, seed: int = 0) -> tuple[np.ndarray, dict]:
    """Out-of-fold predictions from LogisticRegression (defaults) on standardised features."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import KFold
    from sklearn.preprocessing import StandardScaler

    pred = np.zeros(len(y), dtype=int)
    info = {"single_class_folds": [], "empty_weight_folds": [], "convergence_warnings": 0, "coefficients": []}
    for f, (tr, te) in enumerate(KFold(folds, shuffle=True, random_state=seed).split(X)):
        classes = np.unique(y[tr][w[tr] > 0])  # clarification 11: only rows with weight > 0 count
        if len(classes) == 0:
            pred[te] = 0  # no informative rows at all: R5 (the tie label)
            info["empty_weight_folds"].append(f)
            continue
        if len(classes) == 1:
            pred[te] = classes[0]
            info["single_class_folds"].append(f)
            continue
        scaler = StandardScaler().fit(X[tr])  # fitted on the training fold only
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            clf = LogisticRegression().fit(scaler.transform(X[tr]), y[tr], sample_weight=w[tr])
        info["convergence_warnings"] += sum("converge" in str(c.message).lower() for c in caught)
        info["coefficients"].append({"fold": f, "coef": clf.coef_[0].tolist(), "intercept": float(clf.intercept_[0])})
        pred[te] = clf.predict(scaler.transform(X[te]))
    return pred, info


def router_report(pred: np.ndarray, r5: np.ndarray, r6: np.ndarray, r5b: np.ndarray, idx: np.ndarray,
                  ci: float = 95) -> dict:
    routed = np.where(pred == 1, r6, r5)
    gain = summarize(gain_over_better_fixed(routed, r5, r6), gain_over_better_fixed(routed, r5, r6, idx), ci)
    hr = headroom_report(r5, r6, r5b, idx, ci)
    routing, head = hr["routing_gain"]["estimate"], hr["headroom"]["estimate"]
    report = {
        "mean": {"routed": float(routed.mean()), "always_r5": float(r5.mean()), "always_r6": float(r6.mean()),
                 "oracle": float(np.maximum(r5, r6).mean())},
        "chose_r6": int(pred.sum()), "n": int(len(pred)),
        "gain_over_better_fixed": gain,
        "helps": bool(gain["ci_low"] > 0),
        "headroom": hr,
        # Clarification 12: uncapped ratios; the first only when the headroom interval is above zero.
        "share_of_headroom_captured": (gain["estimate"] / head if hr["headroom"]["ci_low"] > 0 else None),
        "share_of_uncorrected_oracle_gap": (gain["estimate"] / routing if routing != 0 else None),
    }
    return report
