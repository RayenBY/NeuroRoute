"""Modèle 1 : réseau de neurones (ANN) de prédiction du trafic futur.

Pour chaque tronçon et chaque instant, l'ANN reçoit :
  * l'historique récent (4 intervalles de 30 s) du temps de parcours, de la densité,
    de la vitesse moyenne, du débit entrant et de la file d'attente ;
  * l'état des tronçons voisins (amont / aval) : la congestion se propage ;
  * le niveau global de trafic, l'heure, les caractéristiques de la route.
Il prédit le temps de parcours du tronçon à +30 s, +60 s, ..., +180 s.
"""
from __future__ import annotations

import json

import numpy as np

from .nn import MLP
from .network import RoadNetwork

K = 6


class TrafficPredictor:
    n_feat = 29

    def __init__(self, net: RoadNetwork, hidden=(128, 128), seed=0):
        self.net = net
        E = net.E
        self.Up = np.zeros((E, E))
        self.Down = np.zeros((E, E))
        for i in range(E):
            if net.upstream[i]:
                self.Up[i, net.upstream[i]] = 1.0 / len(net.upstream[i])
            if net.downstream[i]:
                self.Down[i, net.downstream[i]] = 1.0 / len(net.downstream[i])
        self.down_idx = [list(d) for d in net.downstream]
        self.model = MLP([self.n_feat, *hidden, K], lr=1e-3, seed=seed)
        self.mu = np.zeros(self.n_feat)
        self.sd = np.ones(self.n_feat)
        self.trained = False
        self.report = {}

    # ------------------------------------------------------------------
    def features(self, hist, times, k):
        net = self.net
        lag = lambda name, l: hist[name][max(k - l, 0)]
        cols = [np.log(lag("tt", l)) for l in range(4)]
        cols += [lag("dens", l) for l in range(4)]
        cols += [lag("speed", l) for l in range(2)]
        cols += [lag("inflow", l) for l in range(2)]
        cols += [lag("queue", 0)]
        d0, d1 = lag("dens", 0), lag("dens", 1)
        q0 = lag("queue", 0)
        cols += [self.Up @ d0, self.Up @ d1, self.Down @ d0, self.Down @ lag("dens", 1)]
        cols += [self.Up @ lag("inflow", 0), self.Up @ q0, self.Down @ q0, self.Up @ cols[0]]
        cols += [np.array([q0[j].max() if j else 0.0 for j in self.down_idx])]
        g0, g2 = d0.mean(), lag("dens", 2).mean()
        E = net.E
        cols += [np.full(E, g0 * 5), np.full(E, (g0 - g2) * 20)]
        cols += [net.e_lanes - 1, net.e_vf / 20.0, net.e_len / 250.0]
        tod = times[k] / 3600.0
        cols += [np.full(E, np.sin(np.pi * tod)), np.full(E, np.cos(np.pi * tod))]
        return np.stack(cols, 1)

    def dataset(self, info):
        n = len(info.times)
        X, Y = [], []
        for k in range(1, n - K):
            X.append(self.features(info.hist, info.times, k))
            base = np.log(info.hist["tt"][k])
            Y.append(np.stack([np.log(info.hist["tt"][k + h]) - base for h in range(1, K + 1)], 1))
        if not X:
            return np.zeros((0, self.n_feat)), np.zeros((0, K))
        return np.concatenate(X), np.concatenate(Y)

    # ------------------------------------------------------------------
    def fit(self, X, Y, epochs=30, batch=256, val=None, callback=None, seed=0):
        rng = np.random.default_rng(seed)
        self.mu = X.mean(0)
        self.sd = X.std(0) + 1e-6
        Xn = (X - self.mu) / self.sd
        hist = []
        for ep in range(epochs):
            idx = rng.permutation(len(Xn))
            losses = []
            for s in range(0, len(idx), batch):
                b = idx[s:s + batch]
                losses.append(self.model.train_batch(Xn[b], Y[b], loss="mse"))
            if ep == int(epochs * 0.7):
                self.model.lr *= 0.3
            entry = {"epoch": ep + 1, "train_loss": float(np.mean(losses))}
            if val is not None and len(val[0]):
                pv = self.model.predict((val[0] - self.mu) / self.sd)
                entry["val_loss"] = float(((pv - val[1]) ** 2).mean())
            hist.append(entry)
            if callback:
                callback(entry)
        self.trained = True
        return hist

    def predict_seconds(self, info, k):
        """Temps de parcours prédits [E, K] en secondes à partir de l'historique jusqu'à k."""
        net = self.net
        X = self.features(info.hist, info.times, k)
        out = self.model.predict((X - self.mu) / self.sd)
        base = np.log(info.hist["tt"][k])[:, None]
        ratio = np.clip(np.exp(base + out), 1.0, 40.0)
        return ratio * net.e_ff[:, None]

    # ------------------------------------------------------------------
    def evaluate(self, infos):
        """MAE (s) par horizon : ANN vs persistance (« le trafic restera comme maintenant »)."""
        net = self.net
        err_m = np.zeros(K); err_p = np.zeros(K); cnt = 0
        ss_res = np.zeros(K); ss_tot = np.zeros(K); ss_per = np.zeros(K)
        sample = None
        all_true = [[] for _ in range(K)]
        for info in infos:
            n = len(info.times)
            for k in range(1, n - K):
                pred = self.predict_seconds(info, k)
                now = info.hist["tt"][k] * net.e_ff
                for h in range(K):
                    true = info.hist["tt"][k + h + 1] * net.e_ff
                    err_m[h] += np.abs(pred[:, h] - true).sum()
                    err_p[h] += np.abs(now - true).sum()
                    ss_res[h] += ((pred[:, h] - true) ** 2).sum()
                    ss_per[h] += ((now - true) ** 2).sum()
                    all_true[h].append(true)
                cnt += net.E
        for h in range(K):
            tr = np.concatenate(all_true[h])
            ss_tot[h] = ((tr - tr.mean()) ** 2).sum()
        # série exemple : tronçon le plus chargé du premier scénario
        info = infos[0]
        tt = np.array(info.hist["tt"])
        e = int(np.argmax(tt.max(0)))
        n = len(info.times)
        h = 3
        sample = {"edge": e, "t": [], "true": [], "pred": [], "persist": [], "horizon_s": h * 30}
        for k in range(1, n - h):
            sample["t"].append(info.times[k + h - 1] + 30)
            sample["true"].append(float(tt[k + h, e] * net.e_ff[e]))
            sample["pred"].append(float(self.predict_seconds(info, k)[e, h - 1]))
            sample["persist"].append(float(tt[k, e] * net.e_ff[e]))
        self.report = {
            "horizons_s": [30 * (h + 1) for h in range(K)],
            "mae_ann": (err_m / cnt).round(3).tolist(),
            "mae_persistence": (err_p / cnt).round(3).tolist(),
            "r2_ann": (1 - ss_res / np.maximum(ss_tot, 1e-9)).round(4).tolist(),
            "r2_persistence": (1 - ss_per / np.maximum(ss_tot, 1e-9)).round(4).tolist(),
            "sample": sample,
        }
        return self.report

    # ------------------------------------------------------------------
    def save(self, path):
        d = self.model.state("m_")
        d["mu"], d["sd"] = self.mu, self.sd
        d["report"] = np.array(json.dumps(self.report))
        np.savez(path, **d)

    @classmethod
    def load(cls, net, path):
        d = np.load(path, allow_pickle=False)
        p = cls(net)
        p.model = MLP.from_state(d, "m_")
        p.mu, p.sd = d["mu"], d["sd"]
        p.report = json.loads(str(d["report"]))
        p.trained = True
        return p
