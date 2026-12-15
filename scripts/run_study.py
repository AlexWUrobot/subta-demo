#!/usr/bin/env python3
"""Simulated within-subject user study (paper Sec. IV-C, Table V).

Every simulated participant (operator parameters drawn per subject) performs
each task under M1 (standard teleoperation), M2 (motion support only) and M3
(SUBTA). Reports success rate, completion time, progress and pose errors per
task and overall, plus paired comparisons across participants.

    python scripts/run_study.py --participants 12
    python scripts/run_study.py --intent checkpoints/intent_gnn.pt   # + M3 with learned intent
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from subta.intent.data import subject_model  # noqa: E402
from subta.simulate import run_trial  # noqa: E402
from subta.tasks import TASK_NAMES  # noqa: E402

MODES = ["M1", "M2", "M3"]


def paired_t(a, b):
    """Paired t statistic and two-sided p-value (normal approx. for large df)."""
    d = np.asarray(a) - np.asarray(b)
    d = d[~np.isnan(d)]
    if len(d) < 2 or d.std(ddof=1) == 0:
        return float("nan"), float("nan")
    t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    try:
        from scipy import stats
        p = 2 * stats.t.sf(abs(t), len(d) - 1)
    except ImportError:
        from math import erfc, sqrt
        p = erfc(abs(t) / sqrt(2))
    return float(t), float(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--participants", type=int, default=12)
    ap.add_argument("--tasks", nargs="*", default=TASK_NAMES)
    ap.add_argument("--intent", default=None,
                    help="checkpoint of the intent GNN; adds mode 'M3-learned' where the task "
                         "estimate and hand intents come from the network instead of ground truth")
    ap.add_argument("--no-recover", action="store_true", help="disable error recovery")
    a = ap.parse_args()
    modes = list(MODES)
    est = None
    if a.intent:
        from subta.intent.online import IntentEstimator
        est = IntentEstimator(a.intent)
        modes.append("M3-learned")

    rows = []   # (subject, task, mode, result)
    for s in range(a.participants):
        model = subject_model(100 + s)
        for t in a.tasks:
            for m in modes:
                rows.append((s, t, m, run_trial(t, m.split("-")[0], seed=50_000 + s * 100 + a.tasks.index(t),
                                                model=model, recover=not a.no_recover,
                                                estimator=est if m == "M3-learned" else None)))

    def agg(task=None, mode=None):
        rs = [r for s, t, m, r in rows if (task is None or t == task) and m == mode]
        return (np.mean([r.time for r in rs]), np.mean([r.success for r in rs]) * 100,
                np.mean([r.progress for r in rs]) * 100,
                np.nanmean([r.pos_err for r in rs]), np.nanmean([r.ori_err_deg for r in rs]))

    print(f"Simulated study: {a.participants} participants x {len(a.tasks)} tasks x 3 modes\n")
    print(f"{'Task':12s} {'Mode':10s} {'Time(s)':>8s} {'Success%':>9s} {'Progress%':>10s} "
          f"{'PosErr(m)':>10s} {'OriErr(deg)':>12s} {'Fixes':>6s}")
    for t in a.tasks + [None]:
        for m in modes:
            tm, sr, pr, pe, oe = agg(t, m)
            fx = np.mean([r.fixes for s2, t2, m2, r in rows if (t is None or t2 == t) and m2 == m])
            print(f"{(t or 'OVERALL'):12s} {m:10s} {tm:8.2f} {sr:9.1f} {pr:10.1f} {pe:10.4f} {oe:12.3f} {fx:6.2f}")
        print()
    if est is not None:
        acc = np.nanmean([r.task_est_acc for s2, t, m, r in rows if m == "M3-learned"])
        print(f"M3-learned: online task estimate correct in {acc * 100:.1f}% of updates "
              f"(None = not yet confident counts as wrong)\n")

    print("Paired comparisons over participants (per-participant means):")
    for metric, key in [("Position error", "pos_err"), ("Orientation error", "ori_err_deg"),
                        ("Success rate", "success")]:
        per = {m: [np.nanmean([getattr(r, key) for s2, t, m2, r in rows if s2 == s and m2 == m])
                   for s in range(a.participants)] for m in MODES}
        for x, y in [("M3", "M2"), ("M2", "M1"), ("M3", "M1")]:
            t, p = paired_t(per[x], per[y])
            print(f"  {metric:18s} {x} vs {y}: t({a.participants - 1}) = {t:6.2f}, p = {p:.3g}")


if __name__ == "__main__":
    main()
