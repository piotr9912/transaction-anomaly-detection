"""Train on history, freeze validation thresholds, then evaluate on later events."""

import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from .data import FEATURES, features, generate


def metrics(y, scores, cut):
    positive = np.asarray(y) == 1
    alert = np.asarray(scores) >= cut
    tp = int(sum(positive & alert))
    fp = int(sum(~positive & alert))
    fn = int(sum(positive & ~alert))
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": len(y) - tp - fp - fn,
        "alerts": tp + fp,
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
    }


def calibrate(y, scores, budget=0.05):
    # Evaluate complete tie groups; never exceed the validation workload cap.
    limit = int(len(y) * budget)
    counts = np.unique(scores, return_counts=True)
    candidates = counts[0][::-1][np.cumsum(counts[1][::-1]) <= limit]
    if not len(candidates):
        return float(np.nextafter(max(scores), np.inf))
    return float(max(candidates, key=lambda cut: metrics(y, scores, cut)["f1"]))


def evaluate(y, scores, cut):
    return dict(
        metrics(y, scores, cut),
        ap=float(average_precision_score(y, scores)),
        roc_auc=float(roc_auc_score(y, scores)),
        threshold=cut,
    )


def explain(model, x):
    import shap

    tree = shap.TreeExplainer(model)
    values = np.asarray(tree.shap_values(x))[:, :, 1]
    base = float(tree.expected_value[1])
    if not np.allclose(
        base + values.sum(axis=1), model.predict_proba(x)[:, 1], atol=1e-5
    ):
        raise RuntimeError("Unexpected SHAP output scale")
    return base, values


def train(seed=42):
    rows = generate(seed)
    x = features(rows)
    y = np.array([r["label"] for r in rows])
    a, b = 3600, 4800
    if any(len(np.unique(part)) < 2 for part in (y[:a], y[a:b], y[b:])):
        raise ValueError("Both classes required in each split")
    models = {
        "rf": RandomForestClassifier(
            n_estimators=100,
            max_depth=8,
            min_samples_leaf=4,
            random_state=seed,
            n_jobs=1,
        ),
        "iso": IsolationForest(
            n_estimators=100, max_samples=256, random_state=seed, n_jobs=1
        ),
    }
    models["rf"].fit(x[:a], y[:a])
    models["iso"].fit(x[:a])
    scores = {
        "rf": models["rf"].predict_proba(x[a:])[:, 1],
        "iso": -models["iso"].score_samples(x[a:]),
    }
    summary = {}
    for name, pred in scores.items():
        val, test = pred[: b - a], pred[b - a :]
        cut = calibrate(y[a:b], val)
        summary[name] = {
            "validation": evaluate(y[a:b], val, cut),
            "test": evaluate(y[b:], test, cut),
        }
    base, values = explain(models["rf"], x[b:])
    events = []
    for j, row in enumerate(rows[b:]):
        events.append(
            dict(
                row,
                rf=float(scores["rf"][b - a + j]),
                iso=float(scores["iso"][b - a + j]),
                features=x[b + j].round(5).tolist(),
                shap=values[j].round(8).tolist(),
            )
        )
    return {
        "seed": seed,
        "features": FEATURES,
        "base": base,
        "models": summary,
        "events": events,
        "split": [a, b - a, len(rows) - b],
        "positives": [int(sum(z)) for z in (y[:a], y[a:b], y[b:])],
    }
