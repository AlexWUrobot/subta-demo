"""Task & intention estimation network (paper Sec. III-A).

Input:  a 3 s window (60 frames at 20 Hz) of SE(3) poses (position + quaternion)
        for the two hands and the n = 5 blocks.
Output: task label l_t (multi-label, sigmoid) and left/right hand actions a_t
        (9 classes each).

Architecture, following the paper:
  * each entity's pose sequence is embedded (linear + tAPE positional encoding
    + a small temporal transformer) into one 32-d node embedding -> 7 nodes
  * a dynamic adjacency A_t = (Attn + Attn^T) / 2 is computed by scaled
    dot-product self-attention over the node features (Eq. 1), learned end to end
  * K = 2 graph convolutions Z^(k) = A_t F^(k-1) W^(k-1) with activations except
    on the last layer (Eq. 2)
  * F^(2) is flattened -> 32-unit ReLU -> feature g
  * task head on g; each action head on [g, velocity embedding], where the
    velocity embedding comes from a three-layer transformer over hand velocities
    (HAR-Transformer-style branch)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class TAPE(nn.Module):
    """time Absolute Position Encoding (Foumani et al., 2023).

    Like sinusoidal encoding, but frequencies are scaled by d_model / L so the
    encoding stays informative for short series and small embedding sizes.
    """

    def __init__(self, d_model: int, max_len: int = 256, scale: float = 1.0):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).float().unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div * (d_model / max_len) * scale)
        pe[:, 1::2] = torch.cos(pos * div * (d_model / max_len) * scale)
        self.register_buffer("pe", pe)

    def forward(self, x):  # x: (B, T, D)
        return x + self.pe[: x.shape[1]]


class EntityEncoder(nn.Module):
    """Pose sequence of one entity -> one node embedding."""

    def __init__(self, in_dim: int = 7, d: int = 32, T: int = 60):
        super().__init__()
        self.proj = nn.Linear(in_dim, d)
        self.pe = TAPE(d, max_len=T)
        layer = nn.TransformerEncoderLayer(d, nhead=4, dim_feedforward=64, batch_first=True, dropout=0.1)
        self.enc = nn.TransformerEncoder(layer, num_layers=1)

    def forward(self, x):  # (B*N, T, 7)
        return self.enc(self.pe(self.proj(x))).mean(1)


class AttentionAdjacency(nn.Module):
    """Eq. (1): A = (softmax(QK^T / sqrt(d)) + its transpose) / 2."""

    def __init__(self, d: int):
        super().__init__()
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.d = d

    def forward(self, Fn):  # (B, N, d)
        attn = torch.softmax(self.q(Fn) @ self.k(Fn).transpose(1, 2) / math.sqrt(self.d), dim=-1)
        return (attn + attn.transpose(1, 2)) / 2


class GraphConv(nn.Module):
    """Eq. (2): Z = A F W."""

    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        self.W = nn.Linear(d_in, d_out, bias=False)

    def forward(self, A, Fn):
        return A @ self.W(Fn)


class IntentGNN(nn.Module):
    def __init__(self, n_blocks: int = 5, n_tasks: int = 6, n_actions: int = 9,
                 d: int = 32, T: int = 60, K: int = 2):
        super().__init__()
        self.N = n_blocks + 2
        self.entity = EntityEncoder(7, d, T)
        self.type_emb = nn.Embedding(3, d)   # left hand / right hand / block
        self.adj = AttentionAdjacency(d)
        self.gcn = nn.ModuleList([GraphConv(d, d) for _ in range(K)])
        self.fc = nn.Sequential(nn.Linear(self.N * d, 32), nn.ReLU())
        # Velocity branch (three-layer transformer over both hands' velocities).
        self.vel_proj = nn.Linear(2 * 6, d)
        self.vel_pe = TAPE(d, max_len=T)
        layer = nn.TransformerEncoderLayer(d, nhead=4, dim_feedforward=64, batch_first=True, dropout=0.1)
        self.vel_enc = nn.TransformerEncoder(layer, num_layers=3)
        self.task_head = nn.Linear(32, n_tasks)
        self.left_head = nn.Sequential(nn.Linear(32 + d, 32), nn.ReLU(), nn.Linear(32, n_actions))
        self.right_head = nn.Sequential(nn.Linear(32 + d, 32), nn.ReLU(), nn.Linear(32, n_actions))

    def forward(self, hands, blocks):
        """hands: (B, T, 2, 7), blocks: (B, T, n, 7)."""
        B, T = hands.shape[:2]
        x = torch.cat([hands, blocks], dim=2)                      # (B, T, N, 7)
        x = x.permute(0, 2, 1, 3).reshape(B * self.N, T, 7)
        Fn = self.entity(x).view(B, self.N, -1)
        types = torch.tensor([0, 1] + [2] * (self.N - 2), device=Fn.device)
        Fn = Fn + self.type_emb(types)
        A = self.adj(Fn)
        for k, conv in enumerate(self.gcn):
            Fn = conv(A, Fn)
            if k < len(self.gcn) - 1:
                Fn = F.gelu(Fn)
        g = self.fc(Fn.flatten(1))

        # Velocities: finite differences of position and of rotation (quat xyz part).
        v = torch.diff(hands[..., :6], dim=1, prepend=hands[:, :1, :, :6]) * 20.0
        v = self.vel_enc(self.vel_pe(self.vel_proj(v.flatten(2)))).mean(1)
        gv = torch.cat([g, v], dim=-1)
        return self.task_head(g), self.left_head(gv), self.right_head(gv), A


def focal_loss(logits, target, gamma: float = 2.0, weight=None):
    ce = F.cross_entropy(logits, target, weight=weight, reduction="none")
    pt = torch.exp(-ce)
    return ((1 - pt) ** gamma * ce).mean()


class NaiveCNN(nn.Module):
    """Baseline from Table III: a three-layer 1-D CNN over the flattened poses."""

    def __init__(self, n_blocks: int = 5, n_tasks: int = 6, n_actions: int = 9, c: int = 64):
        super().__init__()
        cin = (n_blocks + 2) * 7
        self.net = nn.Sequential(
            nn.Conv1d(cin, c, 5, padding=2), nn.ReLU(),
            nn.Conv1d(c, c, 5, padding=2), nn.ReLU(),
            nn.Conv1d(c, c, 5, padding=2), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten())
        self.task_head = nn.Linear(c, n_tasks)
        self.left_head = nn.Linear(c, n_actions)
        self.right_head = nn.Linear(c, n_actions)

    def forward(self, hands, blocks):
        x = torch.cat([hands, blocks], dim=2).flatten(2).transpose(1, 2)  # (B, C, T)
        g = self.net(x)
        return self.task_head(g), self.left_head(g), self.right_head(g), None
