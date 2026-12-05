"""Modèle 2 : Reinforcement Learning multi-agent (Deep Q-Network à paramètres partagés).

Chaque voiture connectée est un agent. À chaque intersection, l'agent évalue chaque
tronçon sortant possible `a` avec un réseau Q :

    Q(s, a) ≈ coût futur (temps) pour atteindre la destination en prenant `a`

État-action (features) :
  * temps de parcours PRÉDIT par l'ANN sur `a`, tendance prédite (congestion qui arrive)
  * coût restant prédit / actuel / libre depuis la fin de `a` jusqu'à la destination
  * densité actuelle de `a`
  * **charge planifiée** de `a` : nombre d'autres agents qui ont déjà prévu de l'emprunter
    -> c'est ce qui permet d'éviter d'envoyer tout le monde sur la même route.

Récompense (coût à minimiser) :
    c = temps passé  +  λ · externalité marginale
L'externalité marginale (ralentissement imposé aux autres véhicules du tronçon) pousse
les agents vers l'optimum du système (répartition) plutôt que l'équilibre égoïste.

Apprentissage : Double DQN, replay buffer, réseau cible, paramètres partagés entre agents.
"""
from __future__ import annotations

import json

import numpy as np

from .nn import MLP


F = 10
MAX_A = 4


class Replay:
    def __init__(self, cap=80000):
        self.cap, self.i, self.size = cap, 0, 0
        self.phi = np.zeros((cap, F))
        self.c = np.zeros(cap)
        self.nphi = np.zeros((cap, MAX_A, F))
        self.nmask = np.zeros((cap, MAX_A), dtype=bool)
        self.done = np.zeros(cap, dtype=bool)

    def push(self, phi, c, nphi, done):
        i = self.i
        self.phi[i] = phi
        self.c[i] = c
        self.nmask[i] = False
        if nphi is not None:
            k = len(nphi)
            self.nphi[i, :k] = nphi
            self.nmask[i, :k] = True
        self.done[i] = done
        self.i = (i + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def sample(self, rng, B):
        idx = rng.integers(0, self.size, B)
        return self.phi[idx], self.c[idx], self.nphi[idx], self.nmask[idx], self.done[idx]


class RLRoutingPolicy:
    name = "rl"
    label = "ANN + RL multi-agent (notre approche)"

    def __init__(self, qnet: MLP | None = None, lam=0.5, epsilon=0.0, learn=False,
                 behavior=None, seed=0, lr=5e-4):
        self.q = qnet if qnet is not None else MLP([F, 64, 64, 1], lr=lr, seed=seed)
        self.target = MLP(self.q.sizes)
        self.target.copy_from(self.q)
        self.lam, self.eps, self.learn = lam, epsilon, learn
        self.behavior = behavior
        self.rng = np.random.default_rng(seed)
        self.buffer = Replay() if learn else None
        self.pending = {}
        self.updates = 0
        self.losses = []
        self._steps = 0

    # ------------------------------------------------------------------
    @staticmethod
    def candidates(net, node, prev):
        cands = net.out_edges[node]
        if prev >= 0 and len(cands) > 1:
            rev = net.reverse[prev]
            cands = [e for e in cands if e != rev]
        return cands

    def features(self, sim, d, prev, cands):
        net, info = sim.net, sim.info
        dp, _ = info.ctg("pred", d)
        df, _ = info.ctg("ff", d)
        dn, _ = info.ctg("now", d)
        c = np.asarray(cands)
        to = net.e_to[c]
        X = np.empty((len(c), F))
        X[:, 0] = info.pred[c, 0] / 60.0
        X[:, 1] = dp[to] / 300.0
        X[:, 2] = df[to] / 300.0
        X[:, 3] = sim.count[c] / net.e_cap[c]
        X[:, 4] = info.planned[c] / net.e_cap[c]
        X[:, 5] = (info.pred[c, -1] - info.tt_now[c]) / 60.0
        X[:, 6] = info.tt_now[c] / 60.0
        X[:, 7] = net.e_arterial[c]
        X[:, 8] = (net.reverse[prev] == c) if prev >= 0 else 0.0
        X[:, 9] = dn[to] / 300.0
        return X

    @staticmethod
    def externality(sim, a):
        net = sim.net
        n = sim.count[a]
        C = net.e_cap[a]
        r = min(n / C, 0.92)
        dtt = net.e_len[a] / (net.e_vf[a] * C * (1 - r) ** 2)
        return float(min(n * dtt, 120.0))

    # ------------------------------------------------------------------
    def choose(self, sim, v, node, prev):
        net = sim.net
        cands = self.candidates(net, node, prev)
        X = self.features(sim, sim.dest[v], prev, cands)
        now = float(sim.depart[v]) if prev < 0 else sim.t + sim.dt

        if self.learn and v in self.pending:
            phi0, t0, ext0 = self.pending.pop(v)
            self.buffer.push(phi0, (now - t0) + self.lam * ext0, X, False)

        if self.behavior is not None:
            a = self.behavior.choose(sim, v, node, prev)
            idx = cands.index(a) if a in cands else 0
        elif self.eps > 0 and self.rng.random() < self.eps:
            idx = int(self.rng.integers(len(cands)))
        else:
            q = self.q.predict(X)[:, 0]
            idx = int(np.argmin(q))
        a = cands[idx]
        self.pending[v] = (X[idx], now, self.externality(sim, a))

        # plan d'intention (a + 2 tronçons suivants) partagé avec les autres agents
        _, nxt = sim.info.ctg("pred", sim.dest[v])
        plan, n2 = [a], int(net.e_to[a])
        for _ in range(2):
            if n2 == sim.dest[v] or nxt[n2] < 0:
                break
            plan.append(int(nxt[n2]))
            n2 = int(net.e_to[nxt[n2]])
        sim.info.set_plan(v, plan)
        return a

    def greedy_route(self, sim, origin, dest, max_len=60):
        """Itinéraire que suivrait un agent partant maintenant (aperçu pour l'interface)."""
        net, path, node, prev = sim.net, [], origin, -1
        while node != dest and len(path) < max_len:
            cands = self.candidates(net, node, prev)
            q = self.q.predict(self.features(sim, dest, prev, cands))[:, 0]
            prev = cands[int(np.argmin(q))]
            path.append(int(prev))
            node = int(net.e_to[prev])
        q0 = None
        if path:
            c = self.candidates(net, origin, -1)
            q0 = float(self.q.predict(self.features(sim, dest, -1, c))[:, 0].min() * 100.0)
        return path, q0

    def on_finish(self, sim, v):
        sim.info.set_plan(v, None)
        p = self.pending.pop(v, None)
        if self.learn and p is not None:
            phi0, t0, ext0 = p
            self.buffer.push(phi0, (sim.t_arrive[v] - t0) + self.lam * ext0, None, True)

    def after_step(self, sim):
        self._steps += 1
        if self.learn and self.buffer.size >= 1500 and self._steps % 2 == 0:
            self.update()

    # ------------------------------------------------------------------
    def update(self, B=128, gamma=1.0):
        phi, c, nphi, nmask, done = self.buffer.sample(self.rng, B)
        flat = nphi.reshape(-1, F)
        q_on = self.q.predict(flat).reshape(B, MAX_A)
        q_on = np.where(nmask, q_on, np.inf)
        a_star = np.argmin(q_on, 1)
        q_tg = self.target.predict(flat).reshape(B, MAX_A)[np.arange(B), a_star]
        q_tg = np.where(done, 0.0, q_tg)
        y = c / 100.0 + gamma * q_tg
        loss = self.q.train_batch(phi, y[:, None], loss="huber")
        self.losses.append(loss)
        self.updates += 1
        if self.updates % 250 == 0:
            self.target.copy_from(self.q)
        return loss

    # ------------------------------------------------------------------
    def save(self, path, log=None):
        d = self.q.state("q_")
        d["lam"] = np.array(self.lam)
        d["log"] = np.array(json.dumps(log or {}))
        np.savez(path, **d)

    @classmethod
    def load(cls, path):
        d = np.load(path, allow_pickle=False)
        p = cls(MLP.from_state(d, "q_"), lam=float(d["lam"]))
        p.log = json.loads(str(d["log"]))
        return p
