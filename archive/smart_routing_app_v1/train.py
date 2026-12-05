"""Entraîne l'ANN (prédiction du trafic) puis l'agent RL multi-agent.

    python train.py                 # entraînement standard (~2-4 min)
    python train.py --quick         # version rapide pour tester
"""
import argparse
import json
import os
import time

from core.experiment import Models, compare, train_all
from core.network import RoadNetwork

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "models")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--data-runs", type=int, default=10)
    ap.add_argument("--ann-epochs", type=int, default=30)
    ap.add_argument("--rl-episodes", type=int, default=12)
    ap.add_argument("--no-compare", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.data_runs, a.ann_epochs, a.rl_episodes = 4, 8, 3

    net = RoadNetwork()
    t0 = time.time()

    def progress(p):
        print(f"[{time.time() - t0:6.1f}s] {p['stage']:>7} {p['pct']:5.1f}%  {p['msg']}", flush=True)

    log = train_all(net, MODEL_DIR, n_data_runs=a.data_runs, ann_epochs=a.ann_epochs,
                    rl_episodes=a.rl_episodes, progress=progress)
    r = log["ann_report"]
    print("\nANN  MAE (s) par horizon :", r["mae_ann"])
    print("Persistance MAE (s)       :", r["mae_persistence"])
    print("ANN  R²                   :", r["r2_ann"])

    if not a.no_compare:
        models = Models(net, MODEL_DIR)
        res = compare(net, models, progress=progress)
        print("\nComparaison (scénario de test) :")
        for m, v in res["results"].items():
            al, nw = v["metrics"]["all"], v["metrics"]["network"]
            print(f"  {v['label']:<45} temps moyen {al['mean_tt']:7.1f} s | p95 {al['p95_tt']:7.1f} s"
                  f" | téléport. {nw['teleports']:5d} | Gini {nw['gini_load']:.3f}")
        with open(os.path.join(MODEL_DIR, "last_comparison.json"), "w", encoding="utf-8") as f:
            json.dump(res, f)


if __name__ == "__main__":
    main()
