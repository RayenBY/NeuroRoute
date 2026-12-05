"""Petit réseau de neurones (MLP) écrit en NumPy pur : forward, backprop, Adam.

Aucune dépendance lourde (PyTorch/TensorFlow) n'est nécessaire pour l'application
locale. Le notebook Colab utilise la version PyTorch équivalente.
"""
from __future__ import annotations

import numpy as np


class MLP:
    def __init__(self, sizes, lr=1e-3, seed=0, weight_decay=0.0):
        rng = np.random.default_rng(seed)
        self.sizes = list(sizes)
        self.W = [rng.normal(0, np.sqrt(2.0 / a), size=(a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.lr, self.wd = lr, weight_decay
        self.t = 0
        self.mW = [np.zeros_like(w) for w in self.W]
        self.vW = [np.zeros_like(w) for w in self.W]
        self.mb = [np.zeros_like(b) for b in self.b]
        self.vb = [np.zeros_like(b) for b in self.b]

    # ------------------------------------------------------------------
    def forward(self, X, keep=False):
        h = X
        acts = [X]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = h @ W + b
            h = np.maximum(z, 0.0) if i < len(self.W) - 1 else z
            acts.append(h)
        if keep:
            self._acts = acts
        return h

    predict = forward

    def backward(self, grad):
        acts = self._acts
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        for i in reversed(range(len(self.W))):
            gW[i] = acts[i].T @ grad
            gb[i] = grad.sum(0)
            if i > 0:
                grad = (grad @ self.W[i].T) * (acts[i] > 0)
        self._adam(gW, gb)

    def _adam(self, gW, gb, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        c1, c2 = 1 - b1 ** self.t, 1 - b2 ** self.t
        for i in range(len(self.W)):
            g = gW[i] + self.wd * self.W[i]
            self.mW[i] = b1 * self.mW[i] + (1 - b1) * g
            self.vW[i] = b2 * self.vW[i] + (1 - b2) * g * g
            self.W[i] -= self.lr * (self.mW[i] / c1) / (np.sqrt(self.vW[i] / c2) + eps)
            self.mb[i] = b1 * self.mb[i] + (1 - b1) * gb[i]
            self.vb[i] = b2 * self.vb[i] + (1 - b2) * gb[i] * gb[i]
            self.b[i] -= self.lr * (self.mb[i] / c1) / (np.sqrt(self.vb[i] / c2) + eps)

    def train_batch(self, X, Y, loss="mse", delta=1.0, w=None):
        """Une étape de descente de gradient. Retourne la perte du batch."""
        out = self.forward(X, keep=True)
        diff = out - Y
        n = len(X)
        if loss == "huber":
            a = np.abs(diff)
            grad = np.where(a <= delta, diff, delta * np.sign(diff)) / n
            val = np.where(a <= delta, 0.5 * diff ** 2, delta * (a - 0.5 * delta)).mean()
        else:
            grad = 2 * diff / (n * diff.shape[1])
            val = (diff ** 2).mean()
        if w is not None:                      # pondération des exemples
            grad = grad * w[:, None]
        self.backward(grad)
        return float(val)

    # ------------------------------------------------------------------
    def copy_from(self, other: "MLP"):
        self.W = [w.copy() for w in other.W]
        self.b = [b.copy() for b in other.b]

    def state(self, prefix=""):
        d = {f"{prefix}sizes": np.array(self.sizes)}
        for i, (w, b) in enumerate(zip(self.W, self.b)):
            d[f"{prefix}W{i}"] = w
            d[f"{prefix}b{i}"] = b
        return d

    @classmethod
    def from_state(cls, d, prefix=""):
        sizes = [int(s) for s in d[f"{prefix}sizes"]]
        m = cls(sizes)
        m.W = [np.array(d[f"{prefix}W{i}"]) for i in range(len(sizes) - 1)]
        m.b = [np.array(d[f"{prefix}b{i}"]) for i in range(len(sizes) - 1)]
        return m
