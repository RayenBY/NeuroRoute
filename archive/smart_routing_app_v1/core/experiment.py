"""Pipeline complet : collecte de données -> entraînement ANN -> entraînement RL -> comparaison."""
from __future__ import annotations

import json
import os
import time

import numpy as np

from .network import RoadNetwork
from .predictor import TrafficPredictor
from .rl_agent import RLRoutingPolicy
from .routing import PredictivePolicy, ReactivePolicy, StaticPolicy
from .simulator import Simulator, make_demand

METHODS = ["static", "reactive", "ann", "rl"]
LABELS = {
    "static": StaticPolicy.label,
    "reactive": ReactivePolicy.label,
    "ann": PredictivePolicy.label,
    "rl": RLRoutingPolicy.label,
}


class Models:
    def __init__(self, net: RoadNetwork, model_dir: str):
        self.net, self.dir = net, model_dir
        self.predictor = None
        self.rl = None
        self.log = {}
        self.reload()

    @property
    def paths(self):
        return (os.path.join(self.dir, "predictor.npz"), os.path.join(self.dir, "qnet.npz"),
                os.path.join(self.dir, "training_log.json"))

    def reload(self):
        p_pred, p_q, p_log = self.paths
        if os.path.exists(p_pred):
            self.predictor = TrafficPredictor.load(self.net, p_pred)
        if os.path.exists(p_q):
            self.rl = RLRoutingPolicy.load(p_q)
        if os.path.exists(p_log):
            with open(p_log, encoding="utf-8") as f:
                self.log = json.load(f)

    @property
    def ready(self):
        return self.predictor is not None and self.rl is not None


def make_policy(method, models: Models | None):
    if method == "static":
        return StaticPolicy(), None
    if method == "reactive":
        return ReactivePolicy(), None
    if models is None or models.predictor is None:
        raise RuntimeError("Modèles non entraînés : lancez d'abord l'entraînement.")
    if method == "ann":
        return PredictivePolicy(), models.predictor
    if method == "rl":
        if models.rl is None:
            raise RuntimeError("Agent RL non entraîné.")
        return RLRoutingPolicy(models.rl.q, lam=models.rl.lam), models.predictor
    raise ValueError(method)


def run_episode(net, method, models=None, scale=1.2, seed=0, penetration=0.8, duration=3600,
                incidents=(), callback=None, policy=None, predictor=None):
    trips = make_demand(net, scale=scale, seed=seed, penetration=penetration, duration=duration)
    if policy is None:
        policy, predictor = make_policy(method, models)
    sim = Simulator(net, trips, policy, StaticPolicy(), predictor=predictor, duration=duration)
    pending = sorted(incidents, key=lambda x: x[1])
    while not sim.done:
        while pending and sim.t >= pending[0][1]:
            e, _, dur = pending.pop(0)
            sim.add_incident(e, dur)
        sim.step()
        if callback is not None:
            callback(sim)
    return sim


def random_incidents(net, rng, k=2, duration=3600):
    arts = np.nonzero(net.e_arterial)[0]
    return [(int(rng.choice(arts)), float(rng.uniform(0.2, 0.7) * duration), float(rng.uniform(300, 900)))
            for _ in range(k)]


# ----------------------------------------------------------------------------
def train_all(net, model_dir, n_data_runs=8, ann_epochs=30, rl_episodes=10, duration=3600,
              progress=None, seed=0):
    os.makedirs(model_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    log = {"data_runs": [], "ann_history": [], "rl_history": [], "started": time.time()}

    def say(stage, pct, msg, **kw):
        if progress:
            progress({"stage": stage, "pct": pct, "msg": msg, **kw})

    # 1) collecte de données de trafic (simulations avec politiques classiques)
    infos = []
    scales = np.linspace(0.8, 1.5, n_data_runs)
    for i in range(n_data_runs):
        pol = StaticPolicy() if i % 2 == 0 else ReactivePolicy()
        inc = random_incidents(net, rng, 2, duration)
        sim = run_episode(net, pol.name, scale=float(scales[i]), seed=1000 + i,
                          penetration=float(rng.uniform(0.3, 0.9)), duration=duration,
                          incidents=inc, policy=pol, predictor=None)
        infos.append(sim.info)
        m = sim.metrics()
        log["data_runs"].append({"run": i, "policy": pol.name, "scale": float(scales[i]),
                                 "mean_tt": m["all"]["mean_tt"], "intervals": len(sim.info.times)})
        say("data", 100 * (i + 1) / n_data_runs, f"Simulation de collecte {i + 1}/{n_data_runs}")

    # 2) entraînement de l'ANN
    pred = TrafficPredictor(net, seed=seed)
    val_idx = n_data_runs - 2
    tr = [pred.dataset(inf) for j, inf in enumerate(infos) if j != val_idx]
    X = np.concatenate([a for a, _ in tr]); Y = np.concatenate([b for _, b in tr])
    Xv, Yv = pred.dataset(infos[val_idx])
    say("ann", 0, f"Entraînement ANN sur {len(X)} exemples")

    def ann_cb(entry):
        log["ann_history"].append(entry)
        say("ann", 100 * entry["epoch"] / ann_epochs,
            f"ANN époque {entry['epoch']}/{ann_epochs} — perte {entry['train_loss']:.4f}", ann=entry)

    pred.fit(X, Y, epochs=ann_epochs, val=(Xv, Yv), callback=ann_cb, seed=seed)
    report = pred.evaluate([infos[val_idx]])
    log["ann_report"] = {k: v for k, v in report.items() if k != "sample"}
    pred.save(os.path.join(model_dir, "predictor.npz"))
    say("ann", 100, "ANN entraîné", report=log["ann_report"])

    # 3) entraînement RL multi-agent (DQN partagé)
    agent = RLRoutingPolicy(lam=0.5, learn=True, seed=seed)
    best, best_q = np.inf, None
    val_seed, val_scale = 777, 1.3
    for ep in range(rl_episodes + 1):
        agent.pending.clear()
        if ep == 0:
            agent.behavior, agent.eps = PredictivePolicy(), 0.0     # démonstrations (warm start)
        else:
            agent.behavior = None
            agent.eps = max(0.02, 0.25 * (1 - (ep - 1) / max(1, rl_episodes - 1)))
        scale = float(rng.uniform(1.0, 1.5))
        sim = run_episode(net, "rl", scale=scale, seed=2000 + ep, penetration=float(rng.uniform(0.6, 1.0)),
                          duration=duration, policy=agent, predictor=pred,
                          incidents=random_incidents(net, rng, int(rng.integers(0, 3)), duration))
        m_tr = sim.metrics()
        # évaluation gloutonne sur un scénario de validation fixe
        greedy = RLRoutingPolicy(agent.q, lam=agent.lam)
        vs = run_episode(net, "rl", scale=val_scale, seed=val_seed, penetration=0.8,
                         duration=duration, policy=greedy, predictor=pred)
        mv = vs.metrics()
        score = mv["all"]["mean_tt"] + 0.5 * mv["network"]["unfinished"]
        entry = {"episode": ep, "eps": agent.eps, "scale": scale,
                 "train_mean_tt": m_tr["controlled"]["mean_tt"],
                 "val_mean_tt": mv["all"]["mean_tt"], "val_ctrl_tt": mv["controlled"]["mean_tt"],
                 "loss": float(np.mean(agent.losses[-300:])) if agent.losses else None,
                 "updates": agent.updates}
        log["rl_history"].append(entry)
        if ep > 0 and score < best:
            best = score
            best_q = [w.copy() for w in agent.q.W], [b.copy() for b in agent.q.b]
            entry["best"] = True
        say("rl", 100 * (ep + 1) / (rl_episodes + 1),
            f"RL épisode {ep}/{rl_episodes} — validation {mv['all']['mean_tt']:.1f} s", rl=entry)

    if best_q is not None:
        agent.q.W, agent.q.b = best_q
    log["finished"] = time.time()
    agent.save(os.path.join(model_dir, "qnet.npz"), log={"rl_history": log["rl_history"]})
    with open(os.path.join(model_dir, "training_log.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, indent=1)
    say("done", 100, "Entraînement terminé")
    return log


# ----------------------------------------------------------------------------
def compare(net, models, scale=1.3, seed=42, penetration=0.8, duration=3600, incidents=(),
            methods=METHODS, progress=None):
    out = {"params": {"scale": scale, "seed": seed, "penetration": penetration, "duration": duration},
           "results": {}}
    avail = [m for m in methods if m in ("static", "reactive") or (models is not None and models.ready)]
    for i, m in enumerate(avail):
        sim = run_episode(net, m, models, scale=scale, seed=seed, penetration=penetration,
                          duration=duration, incidents=incidents)
        out["results"][m] = {"label": LABELS[m], "metrics": sim.metrics(), "series": sim.series}
        if progress:
            progress({"stage": "compare", "pct": 100 * (i + 1) / len(avail), "msg": f"{LABELS[m]} terminé"})
    return out
