#!/usr/bin/env python3
"""Train and evaluate the task & intention estimator (paper Sec. III-A, Table III).

Generates synthetic demonstrations with the closed-loop simulator, holds out
whole "subjects" for testing (like leave-one-subject-out), and reports macro F1
for the left-hand action, right-hand action and task heads, next to the naive
1-D CNN baseline.

    python scripts/train_intent.py --subjects 12 --test-subjects 3 --epochs 15
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from subta.intent.data import ACTIONS, TASK_NAMES, collect, windows  # noqa: E402
from subta.intent.model import IntentGNN, NaiveCNN, focal_loss  # noqa: E402


def macro_f1(y_true, y_pred, n):
    f1s = []
    for c in range(n):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        if tp + fp + fn == 0:
            continue
        f1s.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s)) * 100


def normalise(H, Bk, stats=None):
    X = np.concatenate([H, Bk], axis=2)
    if stats is None:
        stats = (X.mean((0, 1, 2), keepdims=True), X.std((0, 1, 2), keepdims=True) + 1e-6)
    mu, sd = stats
    return (H - mu) / sd, (Bk - mu) / sd, stats


def train(model, data, epochs, lr=1e-3, bs=128, log_prefix=""):
    H, Bk, yl, yr, yt = data
    n_tasks = len(TASK_NAMES)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    # Class weights against imbalance (Idle dominates).
    cnt = np.bincount(np.concatenate([yl, yr]), minlength=len(ACTIONS)) + 1
    w_act = torch.tensor((cnt.sum() / cnt) / (cnt.sum() / cnt).mean(), dtype=torch.float32)
    pos = np.bincount(yt, minlength=n_tasks) + 1
    w_task = torch.tensor((len(yt) - pos) / pos, dtype=torch.float32)
    Ht, Bt = torch.tensor(H), torch.tensor(Bk)
    ylt, yrt, ytt = map(torch.tensor, (yl, yr, yt))
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Ht))
        tot = 0.0
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            task, al, ar, _ = model(Ht[idx], Bt[idx])
            tgt = F.one_hot(ytt[idx], n_tasks).float()
            loss = (F.binary_cross_entropy_with_logits(task, tgt, pos_weight=w_task)
                    + focal_loss(al, ylt[idx], weight=w_act) + focal_loss(ar, yrt[idx], weight=w_act))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        print(f"{log_prefix}epoch {ep + 1:2d}/{epochs}  loss {tot / len(Ht):.4f}", flush=True)


@torch.no_grad()
def evaluate(model, data):
    H, Bk, yl, yr, yt = data
    model.eval()
    outs = [model(torch.tensor(H[i:i + 512]), torch.tensor(Bk[i:i + 512])) for i in range(0, len(H), 512)]
    task = torch.cat([o[0] for o in outs]).argmax(1).numpy()
    al = torch.cat([o[1] for o in outs]).argmax(1).numpy()
    ar = torch.cat([o[2] for o in outs]).argmax(1).numpy()
    return (macro_f1(yl, al, len(ACTIONS)), macro_f1(yr, ar, len(ACTIONS)),
            macro_f1(yt, task, len(TASK_NAMES)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", type=int, default=12)
    ap.add_argument("--test-subjects", type=int, default=3)
    ap.add_argument("--trials", type=int, default=2, help="trials per task per subject")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="checkpoints/intent_gnn.pt")
    ap.add_argument("--no-baseline", action="store_true")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    t0 = time.time()
    subj = list(range(a.subjects))
    test_s, train_s = subj[-a.test_subjects:], subj[:-a.test_subjects]
    tr = windows(collect(train_s, a.trials))
    te = windows(collect(test_s, a.trials))
    H, Bk, stats = normalise(tr[0], tr[1])
    tr = (H, Bk) + tr[2:]
    Ht, Bt, _ = normalise(te[0], te[1], stats)
    te = (Ht, Bt) + te[2:]
    print(f"data: {len(tr[0])} train windows ({len(train_s)} subjects), "
          f"{len(te[0])} test windows ({len(test_s)} held-out subjects)  [{time.time() - t0:.0f}s]")

    results = {}
    models = {"Ours (attention-adjacency GNN)": IntentGNN(n_tasks=len(TASK_NAMES))}
    if not a.no_baseline:
        models = {"Naive CNN": NaiveCNN(n_tasks=len(TASK_NAMES)), **models}
    for name, m in models.items():
        print(f"\n== {name}: {sum(p.numel() for p in m.parameters()):,} params")
        train(m, tr, a.epochs, log_prefix="  ")
        results[name] = evaluate(m, te)

    print("\nMacro F1 (%) on held-out subjects")
    print(f"{'Model':34s} {'Action (L)':>10s} {'Action (R)':>10s} {'Task':>8s}")
    for name, (l, r, t) in results.items():
        print(f"{name:34s} {l:10.2f} {r:10.2f} {t:8.2f}")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    torch.save({"state_dict": models["Ours (attention-adjacency GNN)"].state_dict(),
                "mu": stats[0], "sd": stats[1], "tasks": TASK_NAMES, "actions": ACTIONS}, a.out)
    print(f"\nsaved {a.out}  [{time.time() - t0:.0f}s total]")


if __name__ == "__main__":
    main()
