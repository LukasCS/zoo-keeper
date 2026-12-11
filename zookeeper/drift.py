"""Population Stability Index per feature, and the drift alarm rule."""
import numpy as np

PSI_ALARM = 0.2          # a common rule of thumb: above 0.2 is a large shift
ACCURACY_DROP_ALARM = 0.04


def psi(reference, current, bins=10):
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # a feature with very few distinct values: compare value shares
        values = np.union1d(np.unique(reference), np.unique(current))
        ref = np.array([(reference == v).mean() for v in values])
        cur = np.array([(current == v).mean() for v in values])
    else:
        edges[0], edges[-1] = -np.inf, np.inf
        ref = np.histogram(reference, edges)[0] / len(reference)
        cur = np.histogram(current, edges)[0] / len(current)
    ref = np.clip(ref, 1e-4, None)
    cur = np.clip(cur, 1e-4, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def check(reference_df, current_df, features, reference_accuracy, live_accuracy):
    scores = {f: round(psi(reference_df[f], current_df[f]), 4) for f in features}
    shifted = sorted(f for f, s in scores.items() if s > PSI_ALARM)
    drop = round(reference_accuracy - live_accuracy, 4)
    alarm = bool(shifted) or drop > ACCURACY_DROP_ALARM
    reasons = []
    if shifted:
        reasons.append("feature shift: " + ", ".join(shifted))
    if drop > ACCURACY_DROP_ALARM:
        reasons.append(f"accuracy fell {drop:.3f} below its validation score")
    return {"alarm": alarm, "psi": scores, "accuracy_drop": drop, "reasons": reasons}
