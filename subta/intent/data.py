"""Synthetic teleoperation demonstrations for the intent estimator.

Mirrors the paper's dataset (Sec. IV-A): SE(3) poses of both hands and five
blocks at 20 Hz, per-hand action labels (9 classes) and task labels. Each
"subject" gets its own operator parameters (speed, noise, hesitation), which
enables a leave-subjects-out evaluation as in the paper.

Windows: 3 s (60 frames) with a 1 s (20 frame) stride; the label of a window is
the label at its last frame (online estimation of the current action).
"""
from __future__ import annotations

from dataclasses import replace
from typing import List, Tuple

import numpy as np

from ..simulate import ACTIONS, OperatorModel, run_trial
from ..tasks import TASK_NAMES

WIN, STRIDE = 60, 20


def subject_model(subject: int) -> OperatorModel:
    r = np.random.default_rng(10_000 + subject)
    return replace(OperatorModel(),
                   gain=float(r.uniform(0.15, 0.35)),
                   pos_sigma=float(r.uniform(0.006, 0.015)),
                   tremor=float(r.uniform(0.0004, 0.0015)),
                   think_time=float(r.uniform(0.5, 1.5)))


def collect(subjects: List[int], trials_per_task: int = 2, modes=("M1", "M2", "M3")):
    """Returns a list of recorded trials (dicts of arrays) with a 'subject' key."""
    out = []
    for subj in subjects:
        model = subject_model(subj)
        for t in TASK_NAMES:
            for k in range(trials_per_task):
                mode = modes[(subj + k) % len(modes)]
                r = run_trial(t, mode, seed=subj * 1000 + k, model=model, record=True)
                f = r.frames
                if len(f["hands"]) < WIN:
                    continue
                f["subject"] = subj
                out.append(f)
    return out


def windows(trials) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    H, Bk, yl, yr, yt = [], [], [], [], []
    for f in trials:
        T = len(f["hands"])
        for end in range(WIN, T + 1, STRIDE):
            s = slice(end - WIN, end)
            H.append(f["hands"][s])
            Bk.append(f["blocks"][s])
            yl.append(f["act_L"][end - 1])
            yr.append(f["act_R"][end - 1])
            yt.append(f["task"])
    return (np.asarray(H, np.float32), np.asarray(Bk, np.float32),
            np.asarray(yl), np.asarray(yr), np.asarray(yt))


__all__ = ["collect", "windows", "ACTIONS", "TASK_NAMES", "WIN", "STRIDE"]
