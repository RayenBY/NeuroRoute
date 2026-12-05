"""Serveur local de l'application NeuroRoute.

    python run.py            -> http://localhost:8000
    python run.py --port 8080

Aucune dépendance autre que NumPy (serveur HTTP de la bibliothèque standard).
"""
from __future__ import annotations

import argparse
import json
import math
import mimetypes
import os
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from core.experiment import LABELS, METHODS, Models, compare, make_policy, train_all
from core.network import RoadNetwork
from core.routing import StaticPolicy, route_preview
from core.simulator import Simulator, make_demand

HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(HERE, "web")
MODEL_DIR = os.path.join(HERE, "models")


def clean(o):
    """Rend un objet sérialisable en JSON (NumPy, NaN -> null)."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if math.isnan(f) or math.isinf(f) else f
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


class App:
    def __init__(self):
        self.net = RoadNetwork()
        self.models = Models(self.net, MODEL_DIR)
        self.lock = threading.RLock()
        self.sim = None
        self.method = None
        self.running = False
        self.speed = 15.0
        self.train_job = {"running": False, "events": [], "error": None}
        self.cmp_job = {"running": False, "progress": 0, "msg": "", "result": None, "error": None}
        p = os.path.join(MODEL_DIR, "last_comparison.json")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                self.cmp_job["result"] = json.load(f)
        threading.Thread(target=self._loop, daemon=True).start()

    # ---------------- simulation en direct ----------------
    def _loop(self):
        acc, last = 0.0, time.time()
        while True:
            time.sleep(0.04)
            now = time.time()
            dt_real, last = now - last, now
            with self.lock:
                if not (self.running and self.sim):
                    acc = 0.0
                    continue
                acc += dt_real * self.speed
                n = 0
                while acc >= self.sim.dt and n < 40:
                    if self.sim.done:
                        self.running = False
                        break
                    self.sim.step()
                    acc -= self.sim.dt
                    n += 1

    def live_start(self, p):
        method = p.get("method", "rl")
        pol, pred = make_policy(method, self.models)
        trips = make_demand(self.net, scale=float(p.get("scale", 1.3)), seed=int(p.get("seed", 42)),
                            penetration=float(p.get("penetration", 0.8)))
        with self.lock:
            self.sim = Simulator(self.net, trips, pol, StaticPolicy(), predictor=pred)
            self.method = method
            self.speed = float(p.get("speed", self.speed))
            self.running = True
        return {"ok": True, "vehicles": len(trips)}

    def live_state(self):
        with self.lock:
            if self.sim is None:
                return {"t": 0, "running": False, "method": None}
            s = self.sim.snapshot()
            sim = self.sim
            arr = sim.state == 2
            tt = (sim.t_arrive - sim.depart)[arr]
            s.update({
                "running": self.running, "method": self.method, "label": LABELS.get(self.method),
                "speed": self.speed, "done": sim.done,
                "mean_tt": float(tt.mean()) if len(tt) else None,
                "series": {k: v[-240:] for k, v in sim.series.items()},
                "pred_ratio": np.round(sim.info.pred[:, 1] / self.net.e_ff, 2).tolist(),
            })
            return s

    def route(self, p):
        o, d = int(p["origin"]), int(p["dest"])
        with self.lock:
            sim = self.sim or Simulator(self.net, [], StaticPolicy(), StaticPolicy())
            info = sim.info
            out = {}
            for key, mode, label in (("static", "ff", LABELS["static"]), ("reactive", "now", LABELS["reactive"]),
                                     ("ann", "pred", LABELS["ann"])):
                if key == "ann" and self.sim is None:
                    continue
                path, _ = route_preview(info, self.net, o, d, mode)
                eta = float(sum(info.pred[e, 1:].mean() for e in path))  # estimation commune : trafic prédit
                out[key] = {"label": label, "path": path, "eta_pred": eta,
                            "eta_now": float(sum(info.tt_now[e] for e in path)),
                            "length": float(sum(self.net.e_len[e] for e in path))}
            if self.models.rl is not None:
                path, q0 = self.models.rl.greedy_route(sim, o, d)
                out["rl"] = {"label": LABELS["rl"], "path": path, "q_cost": q0,
                             "eta_pred": float(sum(info.pred[e, 1:].mean() for e in path)),
                             "eta_now": float(sum(info.tt_now[e] for e in path)),
                             "length": float(sum(self.net.e_len[e] for e in path))}
            return out

    # ---------------- tâches de fond ----------------
    def train(self, p):
        if self.train_job["running"]:
            return {"ok": False, "error": "Entraînement déjà en cours"}
        self.train_job = {"running": True, "events": [], "error": None}

        def job():
            try:
                train_all(self.net, MODEL_DIR, n_data_runs=int(p.get("data_runs", 10)),
                          ann_epochs=int(p.get("ann_epochs", 30)), rl_episodes=int(p.get("rl_episodes", 12)),
                          progress=lambda e: self.train_job["events"].append(clean(e)))
                self.models.reload()
            except Exception as ex:  # noqa
                traceback.print_exc()
                self.train_job["error"] = str(ex)
            self.train_job["running"] = False

        threading.Thread(target=job, daemon=True).start()
        return {"ok": True}

    def compare(self, p):
        if self.cmp_job["running"]:
            return {"ok": False, "error": "Comparaison déjà en cours"}
        self.cmp_job.update({"running": True, "progress": 0, "msg": "Démarrage", "error": None})
        inc = []
        if p.get("incidents"):
            rng = np.random.default_rng(int(p.get("seed", 42)))
            arts = np.nonzero(self.net.e_bridge)[0]
            inc = [(int(rng.choice(arts)), 1100.0, 600.0)]

        def prog(e):
            self.cmp_job["progress"], self.cmp_job["msg"] = e["pct"], e["msg"]

        def job():
            try:
                res = compare(self.net, self.models, scale=float(p.get("scale", 1.3)), seed=int(p.get("seed", 42)),
                              penetration=float(p.get("penetration", 0.8)), incidents=inc, progress=prog)
                self.cmp_job["result"] = clean(res)
                with open(os.path.join(MODEL_DIR, "last_comparison.json"), "w", encoding="utf-8") as f:
                    json.dump(self.cmp_job["result"], f)
            except Exception as ex:  # noqa
                traceback.print_exc()
                self.cmp_job["error"] = str(ex)
            self.cmp_job["running"] = False

        os.makedirs(MODEL_DIR, exist_ok=True)
        threading.Thread(target=job, daemon=True).start()
        return {"ok": True}

    def status(self):
        m = self.models
        return {
            "models_ready": m.ready,
            "has_predictor": m.predictor is not None,
            "has_rl": m.rl is not None,
            "ann_report": m.predictor.report if m.predictor else None,
            "training_log": {k: m.log.get(k) for k in ("ann_history", "rl_history", "data_runs")} if m.log else None,
            "train_job": {"running": self.train_job["running"], "error": self.train_job["error"],
                          "events": self.train_job["events"][-400:]},
            "compare_job": {k: self.cmp_job[k] for k in ("running", "progress", "msg", "error")},
            "methods": [{"key": k, "label": LABELS[k]} for k in METHODS],
        }


APP: App | None = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        body = json.dumps(clean(obj)).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}") if n else {}

    def do_GET(self):
        path = self.path.split("?")[0]
        try:
            if path == "/api/network":
                return self._json(APP.net.to_json())
            if path == "/api/status":
                return self._json(APP.status())
            if path == "/api/live/state":
                return self._json(APP.live_state())
            if path == "/api/compare/result":
                return self._json(APP.cmp_job["result"] or {})
            # fichiers statiques
            rel = "index.html" if path in ("/", "") else path.lstrip("/")
            full = os.path.normpath(os.path.join(WEB, rel))
            if not full.startswith(WEB) or not os.path.isfile(full):
                self.send_error(404)
                return
            with open(full, "rb") as f:
                data = f.read()
            self.send_response(200)
            ctype = mimetypes.guess_type(full)[0] or "application/octet-stream"
            if ctype.startswith("text/") or ctype.endswith("javascript"):
                ctype += "; charset=utf-8"
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(data)
        except Exception as ex:  # noqa
            traceback.print_exc()
            self._json({"error": str(ex)}, 500)

    def do_POST(self):
        path = self.path.split("?")[0]
        try:
            p = self._body()
            if path == "/api/live/start":
                return self._json(APP.live_start(p))
            if path == "/api/live/control":
                with APP.lock:
                    a = p.get("action")
                    if a == "pause":
                        APP.running = False
                    elif a == "resume" and APP.sim is not None and not APP.sim.done:
                        APP.running = True
                    elif a == "stop":
                        APP.running, APP.sim, APP.method = False, None, None
                    if "speed" in p:
                        APP.speed = float(p["speed"])
                return self._json({"ok": True})
            if path == "/api/live/incident":
                with APP.lock:
                    if APP.sim is None:
                        return self._json({"ok": False, "error": "Aucune simulation en cours"}, 400)
                    APP.sim.add_incident(int(p["edge"]), float(p.get("duration", 600)))
                return self._json({"ok": True})
            if path == "/api/route":
                return self._json(APP.route(p))
            if path == "/api/train":
                return self._json(APP.train(p))
            if path == "/api/compare":
                return self._json(APP.compare(p))
            self.send_error(404)
        except Exception as ex:  # noqa
            traceback.print_exc()
            self._json({"ok": False, "error": str(ex)}, 500)


def main():
    global APP
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    APP = App()
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    url = f"http://localhost:{a.port}"
    print(f"NeuroRoute en cours d'exécution : {url}")
    print("Modèles entraînés :", "oui" if APP.models.ready else "non (onglet « Entraînement » ou python train.py)")
    if not a.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("Arrêt.")


if __name__ == "__main__":
    main()
