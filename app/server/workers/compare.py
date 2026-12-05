"""Compare les 4 méthodes du notebook sur un même scénario SUMO (processus séparé : libsumo = 1 simulation / processus).

    python -m server.workers.compare --bundle <dossier> --out result.json --scale 1.3 --seed 42 --pen 0.8 [--incident]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from ..nb_loader import load_namespace
from ..paths import RUNTIME


sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def emit(**kw):
    print("@@" + json.dumps(kw, ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=1.3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pen", type=float, default=0.8)
    ap.add_argument("--incident", action="store_true")
    a = ap.parse_args()

    emit(type="stage", message="Chargement du notebook et du bundle")
    ns = load_namespace(RUNTIME / f"sumo_compare_{int(time.time())}")
    ns["predictor"], ns["q"], _ = ns["load_bundle"](a.bundle)
    city, np, CFG = ns["city"], ns["np"], ns["CFG"]
    incidents = []
    if a.incident:      # même accident que le notebook : accès au pôle le plus emprunté, à t = 15 min, pendant 15 min
        incidents = [(ns["key_access_edge"](), 900.0, 900.0)]
    t_total = CFG["duration"] + CFG["extra_time"]
    methods = list(ns["LABELS"])
    out = {"scale": a.scale, "seed": a.seed, "penetration": a.pen, "incident": a.incident,
           "created": time.strftime("%Y-%m-%d %H:%M:%S"), "methods": {}}
    for j, m in enumerate(methods):
        pol, pred = ns["make_policy"](m)
        trips = ns["make_trips"](a.scale, seed=a.seed, penetration=a.pen)
        sim = ns["SumoRun"](trips, pol, pred, incidents=list(incidents), seed=a.seed, tag=f"cmp_{m}").start()
        t0 = time.time()
        try:
            while sim.step():
                if int(sim.t) % 120 == 0:
                    emit(type="progress", method=m, index=j, n=len(methods),
                         progress=(j + min(sim.t / t_total, 1.0)) / len(methods))
        finally:
            sim.close()
        met = sim.metrics()
        out["methods"][m] = {"label": ns["LABELS"][m], "color": ns["COLORS"][m], "metrics": met,
                             "series": sim.series, "gates": ns["gate_shares"](sim),
                             "edge_vehtime": sim.edge_vehtime, "compute_s": round(time.time() - t0, 1)}
        emit(type="method_done", method=m, mean_tt=met["mean_tt"], progress=(j + 1) / len(methods))
    Path(a.out).write_text(json.dumps(ns["json_safe"](out), ensure_ascii=False), encoding="utf-8")
    emit(type="done", out=a.out)


if __name__ == "__main__":
    main()
