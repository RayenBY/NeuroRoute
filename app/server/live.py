"""Simulation SUMO en direct : un thread dédié pilote `SumoRun` (API pas-à-pas du notebook)."""
from __future__ import annotations

import queue
import threading
import time
import traceback
from concurrent.futures import Future
from types import SimpleNamespace

INCIDENT_FACTOR = {"slow": 0.25, "block": 0.05}   # fraction de la vitesse libre pendant l'accident
FRAME_DT = 0.1          # 10 images / s vers le navigateur
MAX_STEPS_PER_TICK = 120


class LiveSim:
    def __init__(self, engine):
        self.engine = engine
        self.thread: threading.Thread | None = None
        self.cmds: queue.Queue = queue.Queue()
        self.state = "idle"
        self.params: dict = {}
        self.speed = 15.0
        self.paused = False
        self.frame: dict | None = None
        self.seq = 0
        self.history: list[dict] = []
        self.final: dict | None = None
        self.error: str | None = None
        self.sim = None
        self.gps: dict | None = None          # voiture « joueur » guidée comme un véhicule connecté
        self.gps_ids: set[str] = set()
        self.gps_n = 0
        self.tls_links: list = []

    # ------------------------------------------------------------------ contrôle
    def alive(self) -> bool:
        return bool(self.thread and self.thread.is_alive())

    def start(self, params: dict):
        self.stop()
        self.params = params
        self.speed = float(params.get("speed", 15))
        self.paused = False
        self.history, self.final, self.error, self.frame = [], None, None, None
        self.gps, self.gps_ids = None, set()
        self.inc_meta: dict[int, dict] = {}       # tronçon -> {factor, report, applied}
        self.cmds = queue.Queue()
        self.state = "starting"
        self.thread = threading.Thread(target=self._run, args=(params,), daemon=True)
        self.thread.start()

    def stop(self):
        if self.alive():
            self.cmds.put(("stop",))
            self.thread.join(timeout=15)
        if self.state in ("running", "paused", "starting"):
            self.state = "stopped"

    def set_speed(self, s: float):
        self.speed = max(0.5, min(float(s), 120.0))

    def incident(self, edge: int, duration: float, severity: str = "block", report: bool = True):
        """Accident sur un tronçon. `severity` : « slow » = vitesse max ÷ 4 (accident du notebook),
        « block » = voie quasi bloquée (5 % de la vitesse). `report` : l'accident est signalé immédiatement
        au service d'information trafic (comme un signalement Waze / Google Maps) au lieu d'être découvert
        seulement par les mesures agrégées toutes les 30 s."""
        if not self.alive():
            raise RuntimeError("aucune simulation en cours")
        self.cmds.put(("incident", int(edge), float(duration), INCIDENT_FACTOR[severity], bool(report)))

    def drive(self, a: int, b: int) -> dict:
        """Ajoute une voiture GPS de A à B dans la simulation en cours, guidée par la méthode active."""
        if not self.alive() or self.state not in ("running", "paused"):
            raise RuntimeError("lancez d'abord une simulation")
        fut: Future = Future()
        self.cmds.put(("drive", a, b, fut))
        return fut.result(timeout=20)

    def cancel_drive(self):
        if self.alive():
            self.cmds.put(("undrive",))
        else:
            self.gps = None

    def plan(self, a: int, b: int) -> dict:
        """Itinéraires A → B des 4 méthodes (plan_route du notebook) sur l'état courant du trafic."""
        if self.alive():
            fut: Future = Future()
            self.cmds.put(("route", a, b, fut))
            return fut.result(timeout=20)
        ns = self.engine.ns
        snap = SimpleNamespace(info=ns["TrafficInfo"](ns.get("predictor")), cnt=ns["np"].zeros(ns["city"].E))
        return self._plans(snap, a, b, 0.0, "réseau à vide (aucune simulation)")

    def _plans(self, sim, a, b, t, basis):
        ns = self.engine.ns
        out = {m: ns["json_safe"](ns["plan_route"](sim, a, b, m)) for m in ns["LABELS"]}
        return {"from": a, "to": b, "t": t, "basis": basis, "routes": out}

    # ------------------------------------------------------------------ boucle
    def _run(self, p: dict):
        ns = self.engine.ns
        traci, np, city = ns["traci"], ns["np"], ns["city"]
        sim = None
        try:
            with self.engine.lock:
                pol, _ = ns["make_policy"](p["method"])
                predictor = ns.get("predictor")
            trips = ns["make_trips"](float(p["scale"]), seed=int(p["seed"]), penetration=float(p["penetration"]))
            # le prédicteur ANN alimente toujours le service d'info (superposition « trafic prédit » et planificateur) ;
            # il n'influence le guidage que pour les méthodes ann / rl, comme dans le notebook.
            sim = self.sim = ns["SumoRun"](trips, pol, predictor, seed=int(p["seed"]), tag="live").start()
            self.n_trips = len(trips)
            self._init_tls(traci, city)
            self.inc_meta = {}
            # signalements d'accidents : appliqués à chaque mise à jour du service d'information du notebook
            info_update = sim.info.update

            def update_with_reports(rec, t, _orig=info_update):
                _orig(rec, t)
                self._apply_reports(sim, np, city)
            sim.info.update = update_with_reports
            self.state = "running"
            last, budget, last_frame, n_series = time.perf_counter(), 0.0, 0.0, 0
            finished = False
            while True:
                stop = False
                while True:
                    try:
                        cmd = self.cmds.get_nowait()
                    except queue.Empty:
                        break
                    if cmd[0] == "stop":
                        stop = True
                    elif cmd[0] == "incident":
                        sim.add_incident(cmd[1], cmd[2])          # API du notebook (début, fin, restauration)
                        self.inc_meta[cmd[1]] = {"factor": cmd[3], "report": cmd[4], "applied": False}
                    elif cmd[0] == "drive":
                        try:
                            cmd[3].set_result(self._drive(sim, cmd[1], cmd[2]))
                        except Exception as exc:
                            cmd[3].set_exception(exc)
                    elif cmd[0] == "undrive":
                        self._clear_gps(sim)
                    elif cmd[0] == "route":
                        try:
                            cmd[3].set_result(self._plans(sim, cmd[1], cmd[2], sim.t, "trafic en direct"))
                        except Exception as exc:
                            cmd[3].set_exception(exc)
                if stop:
                    break
                now = time.perf_counter()
                dt, last = now - last, now
                if not self.paused:
                    budget += dt * self.speed
                steps = int(budget)
                if steps > MAX_STEPS_PER_TICK:
                    steps, budget = MAX_STEPS_PER_TICK, 0.0
                else:
                    budget -= steps
                for _ in range(steps):
                    if not sim.step():
                        finished = True
                        break
                    if self.inc_meta:
                        self._sync_incidents(sim, traci, np, city)
                if len(sim.series["t"]) > n_series:
                    for i in range(n_series, len(sim.series["t"])):
                        self.history.append(self._point(sim, i))
                    n_series = len(sim.series["t"])
                if finished or now - last_frame >= FRAME_DT:
                    self._frame(sim, traci, np, city)
                    last_frame = now
                if finished:
                    break
                self.state = "paused" if self.paused else "running"
                if steps == 0:
                    time.sleep(0.01)
            if finished:
                for d in (sim.depart, sim.arrival, sim.ctrl, sim.dest_edge):   # KPI sans la voiture GPS
                    for v in self.gps_ids:
                        d.pop(v, None)
                self.final = ns["json_safe"](sim.metrics())
                self.state = "finished"
            else:
                self.state = "stopped"
        except Exception:
            self.error = traceback.format_exc()
            self.state = "error"
        finally:
            if sim is not None:
                try:
                    sim.close()
                except Exception:
                    pass
            self._bump()

    def _point(self, sim, i):
        arr = [sim.arrival[v] - sim.depart[v] for v in sim.arrival if v not in self.gps_ids]
        return {"t": float(sim.series["t"][i]), "active": int(sim.series["active"][i]),
                "speed": round(float(sim.series["speed"][i]), 4), "congested": int(sim.series["congested"][i]),
                "mean_tt": round(sum(arr) / len(arr), 1) if arr else None}

    def _frame(self, sim, traci, np, city):
        veh = []
        for v in traci.vehicle.getIDList():
            if v in self.gps_ids:
                continue
            e = city.idx.get(traci.vehicle.getRoadID(v))
            if e is None:
                continue
            frac = traci.vehicle.getLanePosition(v) / city.e_len[e]
            veh.extend((int(e), int(max(0.0, min(frac, 1.0)) * 1000), 1 if sim.ctrl[v] else 0))
        info = sim.info
        done = [v for v in sim.arrival if v not in self.gps_ids]
        arr = np.array([sim.arrival[v] - sim.depart[v] for v in done]) if done else None
        ctrl_arr = [sim.arrival[v] - sim.depart[v] for v in done if sim.ctrl[v]]
        self.frame = {
            "t": float(sim.t), "state": self.state,
            "dens": np.round(sim.cnt / city.e_cap, 3).tolist(),
            "now": np.round(info.tt_now / city.e_ff, 2).tolist(),
            "pred": np.round(info.pred[:, 1] / city.e_ff, 2).tolist(),
            "planned": info.planned.astype(int).tolist(),
            "veh": veh,
            "tls": self._tls_state(traci),
            "gps": self._gps_copy(self._gps_state(sim, traci, np, city)),
            "incidents": [{"edge": int(e), "until": float(u),
                           "severity": "block" if self.inc_meta.get(e, {}).get("factor", 0.25) < 0.25 else "slow",
                           "reported": bool(self.inc_meta.get(e, {}).get("report", False))}
                          for e, u in sim.active_incidents.items()],
            "kpi": {"active": len(veh) // 3, "arrived": len(done), "total": self.n_trips,
                    "mean_tt": round(float(arr.mean()), 1) if arr is not None else None,
                    "ctrl_mean_tt": round(float(np.mean(ctrl_arr)), 1) if ctrl_arr else None,
                    "teleports": int(sim.teleports),
                    "congested": int((sim.cnt / city.e_cap > 0.5).sum())},
        }
        self._bump()

    # ------------------------------------------------------------------ accidents
    def _sync_incidents(self, sim, traci, np, city):
        # SumoRun applique vf × 0,25 au début de l'accident ; on ajuste la gravité choisie juste après,
        # SumoRun restaure lui-même la vitesse à la fin.
        changed = False
        for e, m in list(self.inc_meta.items()):
            if e in sim.active_incidents and not m["applied"]:
                traci.edge.setMaxSpeed(city.eids[e], float(city.e_vf[e] * m["factor"]))
                m["applied"] = changed = True
            elif m["applied"] and e not in sim.active_incidents:
                del self.inc_meta[e]
                changed = True
        if changed:
            self._apply_reports(sim, np, city)

    def _apply_reports(self, sim, np, city):
        # un accident signalé est connu tout de suite : temps actuel et prévu au moins égaux au temps
        # de traversée à vitesse réduite, tant que l'accident dure
        info = sim.info
        for e, m in self.inc_meta.items():
            if m["report"] and m["applied"] and e in sim.active_incidents:
                slow = float(city.e_len[e] / (city.e_vf[e] * m["factor"]))
                info.tt_now[e] = max(float(info.tt_now[e]), slow)
                info.pred[e, :] = np.maximum(info.pred[e, :], slow)
        info.cache.clear()

    # ------------------------------------------------------------------ feux de circulation (SUMO)
    def _init_tls(self, traci, city):
        # pour chaque feu : (id, [(indice du signal, tronçon entrant)])
        self.tls_links = []
        for tid in traci.trafficlight.getIDList():
            m = []
            for k, links in enumerate(traci.trafficlight.getControlledLinks(tid)):
                for link in links:
                    e = city.idx.get(link[0].rsplit("_", 1)[0])
                    if e is not None:
                        m.append((k, int(e)))
            self.tls_links.append((tid, m))

    def _tls_state(self, traci):
        # état par tronçon entrant : 2 = vert (au moins un mouvement autorisé), 1 = orange, 0 = rouge
        st: dict[int, int] = {}
        for tid, m in self.tls_links:
            s = traci.trafficlight.getRedYellowGreenState(tid)
            for k, e in m:
                c = s[k] if k < len(s) else "r"
                v = 2 if c in "Gg" else 1 if c in "yYuo" else 0
                st[e] = max(st.get(e, 0), v)
        return [x for e, v in sorted(st.items()) for x in (e, v)]

    # ------------------------------------------------------------------ voiture GPS
    def _drive(self, sim, a, b):
        ns = self.engine.ns
        traci, city = ns["traci"], ns["city"]
        self._clear_gps(sim)
        method = self.params["method"]
        plan = ns["plan_route"](sim, a, b, method)
        if not plan:
            raise ValueError("aucun itinéraire")
        edges = plan["edges"]
        self.gps_n += 1
        vid = f"gps{self.gps_n}"
        traci.route.add(f"r_{vid}", [city.eids[e] for e in edges])
        traci.vehicle.add(vid, f"r_{vid}", typeID="app", depart="now", departLane="best", departSpeed="max")
        traci.vehicle.setColor(vid, (255, 64, 200, 255))
        # enregistrée comme un véhicule connecté : la politique active la re-guide à chaque tronçon
        sim.depart[vid] = sim.t
        sim.dest_edge[vid] = int(edges[-1])
        sim.ctrl[vid] = sim.policy is not None
        self.gps_ids.add(vid)
        self.gps = {"id": vid, "from": a, "to": b, "method": method, "t_req": float(sim.t),
                    "plan": ns["json_safe"](plan), "state": "waiting", "trail": []}
        return {"gps": self.gps}

    @staticmethod
    def _gps_copy(g):
        # copie figée pour le WebSocket (le dict d'origine est modifié par le thread de simulation)
        return None if g is None else {**g, "trail": list(g["trail"]), "reroutes": list(g.get("reroutes", []))}

    def _clear_gps(self, sim):
        if self.gps and self.gps["state"] in ("waiting", "driving"):
            try:
                self.engine.ns["traci"].vehicle.remove(self.gps["id"])
            except Exception:
                pass
        self.gps = None

    def _gps_state(self, sim, traci, np, city):
        g = self.gps
        if not g:
            return None
        vid = g["id"]
        if vid in sim.arrival:
            if g["state"] != "arrived":
                g.update(state="arrived", t_arr=float(sim.arrival[vid]), rem_m=0.0, eta_s=0.0, speed=0.0,
                         frac=1.0, route=g.get("route", [])[-1:])
            return g
        try:
            road = traci.vehicle.getRoadID(vid)
        except Exception:
            return g                                   # pas encore insérée
        if not road:
            return g
        if g["state"] == "waiting":
            g["state"], g["t_dep"] = "driving", float(sim.t)
        e = city.idx.get(road)
        if e is None:                                  # dans une intersection : fin du tronçon précédent
            e, frac = g.get("edge"), 1.0
            if e is None:
                return g
        else:
            frac = min(max(traci.vehicle.getLanePosition(vid) / city.e_len[e], 0.0), 1.0)
        e = int(e)
        route = traci.vehicle.getRoute(vid)
        ri = traci.vehicle.getRouteIndex(vid)
        rest = [int(city.idx[x]) for x in route[ri + 1:] if x in city.idx]
        cost = sim.info.cost("pred")
        if not g["trail"] or g["trail"][-1] != e:
            g["trail"].append(e)
        new_route = [e] + rest
        prev = g.get("route")
        if prev and new_route != prev:
            expected = prev[prev.index(e):] if e in prev else None
            if expected != new_route:          # la politique a changé la suite de l'itinéraire
                old_rest = set(expected or prev)
                g.setdefault("reroutes", []).append({
                    "t": float(sim.t), "at": e,
                    "avoided": [x for x in (expected or prev) if x not in set(new_route)],
                    "added": [x for x in new_route if x not in old_rest]})
        g.update(edge=e, frac=round(float(frac), 4), speed=round(float(traci.vehicle.getSpeed(vid)), 2),
                 route=[e] + rest,
                 rem_m=round(float((1 - frac) * city.e_len[e] + city.e_len[rest].sum()), 1),
                 eta_s=round(float((1 - frac) * cost[e] + cost[rest].sum()), 1))
        return g

    def _bump(self):
        self.seq += 1

    def snapshot(self) -> dict:
        return {"state": self.state, "params": self.params, "speed": self.speed, "paused": self.paused,
                "final": self.final, "error": self.error, "seq": self.seq}
