"""Online use of the trained intent estimator inside the teleoperation loop.

Every `every` ticks the last 3 s of hand and block poses go through the network:

* the estimated **task** selects the goal graphs used by the planner (paper:
  "the goal graph is selected by the task estimation module"); task
  probabilities are smoothed over time and only trusted above `conf`
* the estimated **hand actions** become the intent that gates the behaviour
  controller ("Pick-up" -> "pick", any placing action -> "place")
"""
from __future__ import annotations

from collections import deque
from typing import Dict, Optional

import numpy as np

PLACE_ACTIONS = {"Stand", "Lie", "Side-lie", "Stand-OB", "Lie-OB", "Side-lie-OB"}


class IntentEstimator:
    def __init__(self, checkpoint: str, every: int = 5, conf: float = 0.5, smooth: float = 0.7):
        import torch

        from .model import IntentGNN

        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.tasks, self.actions = list(ck["tasks"]), list(ck["actions"])
        self.model = IntentGNN(n_tasks=len(self.tasks), n_actions=len(self.actions))
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()
        self.mu, self.sd = ck["mu"].astype(np.float32), ck["sd"].astype(np.float32)
        self.torch = torch
        self.every, self.conf, self.smooth = every, conf, smooth
        self.win = self.model.entity.pe.pe.shape[0]
        self.reset()

    def reset(self):
        self.hands = deque(maxlen=self.win)
        self.blocks = deque(maxlen=self.win)
        self.n = 0
        self.task_probs: Optional[np.ndarray] = None
        self.hand_actions = {"L": "Idle", "R": "Idle"}
        self.history = []          # (tick, task name or None)

    def push(self, hands: np.ndarray, blocks: np.ndarray) -> bool:
        """Add one frame (hands (2, 7), blocks (5, 7)). Returns True if it re-estimated."""
        self.hands.append(hands.astype(np.float32))
        self.blocks.append(blocks.astype(np.float32))
        self.n += 1
        if len(self.hands) < self.win or self.n % self.every:
            return False
        H = (np.stack(self.hands)[None] - self.mu) / self.sd
        Bk = (np.stack(self.blocks)[None] - self.mu) / self.sd
        with self.torch.no_grad():
            task, al, ar, _ = self.model(self.torch.tensor(H), self.torch.tensor(Bk))
        p = self.torch.sigmoid(task)[0].numpy()
        p = p / (p.sum() + 1e-9)
        self.task_probs = p if self.task_probs is None else self.smooth * self.task_probs + (1 - self.smooth) * p
        self.hand_actions = {"L": self.actions[int(al.argmax())], "R": self.actions[int(ar.argmax())]}
        self.history.append((self.n, self.task))
        return True

    @property
    def task(self) -> Optional[str]:
        if self.task_probs is None or self.task_probs.max() < self.conf:
            return None
        return self.tasks[int(self.task_probs.argmax())]

    def intent(self, hand: str) -> Optional[str]:
        a = self.hand_actions[hand]
        if a == "Pick-up":
            return "pick"
        if a in PLACE_ACTIONS:
            return "place"
        return None

    def intents(self) -> Dict[str, Optional[str]]:
        return {k: self.intent(k) for k in ("L", "R")}
