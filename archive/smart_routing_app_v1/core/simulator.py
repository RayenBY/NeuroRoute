"""Simulateur de trafic mésoscopique (alternative légère à SUMO, sans installation).

Modèle :
  * chaque tronçon a une vitesse qui dépend de sa densité (modèle de Greenshields) ;
  * le débit de sortie d'un tronçon et d'une intersection est limité (feux / priorité),
    ce qui crée des files d'attente ;
  * si le tronçon suivant est plein, le véhicule attend (remontée de file / spillback) ;
  * comme dans SUMO, un véhicule bloqué trop longtemps est « téléporté ».

Chaque véhicule « contrôlé » (utilisateur de l'application) choisit sa prochaine route à
chaque intersection grâce à une politique (statique, réactive, prédictive ANN ou ANN+RL).
Les autres véhicules (trafic de fond) suivent l'itinéraire statique le plus rapide.
"""
from __future__ import annotations

import heapq
import math

import numpy as np

from .network import RoadNetwork


# ----------------------------------------------------------------------------
# Demande de trafic
BASE_RATE = 1.6   # véh/s hors pointe ~ 0.3*BASE_RATE, en pointe ~ 1.3*BASE_RATE (x scale)


# ----------------------------------------------------------------------------
def make_demand(net: RoadNetwork, scale=1.0, duration=3600, seed=0, penetration=0.8,
                peak_time=None, peak_width=600):
    """Génère des trajets (départ, origine, destination, contrôlé) avec une heure de pointe."""
    rng = np.random.default_rng(seed)
    peak_time = duration * 0.42 if peak_time is None else peak_time
    trips = []
    for t in range(int(duration)):
        peak = math.exp(-((t - peak_time) / peak_width) ** 2)
        rate = scale * BASE_RATE * (0.3 + peak)
        for _ in range(rng.poisson(rate)):
            u = rng.random()
            p_in = 0.35 + 0.25 * peak               # flux pendulaire nord -> centre à la pointe
            if u < p_in:                             # quartiers nord -> centre-ville (traverse la rivière)
                o = rng.choice(net.north_nodes); d = rng.choice(net.cbd_nodes)
            elif u < p_in + 0.12:                    # centre-ville -> nord
                o = rng.choice(net.cbd_nodes); d = rng.choice(net.north_nodes)
            elif u < p_in + 0.32:                    # nord <-> sud (hors centre)
                a, b = rng.choice(net.north_nodes), rng.choice(net.south_nodes)
                o, d = (a, b) if rng.random() < 0.6 else (b, a)
            else:                                    # trajets locaux
                o, d = rng.choice(net.N, 2, replace=False)
            if o == d:
                continue
            ro, co = divmod(int(o), net.cols); rd, cd = divmod(int(d), net.cols)
            if abs(ro - rd) + abs(co - cd) < 2:
                continue
            trips.append((t + rng.random(), int(o), int(d), bool(rng.random() < penetration)))
    trips.sort()
    return trips


# ----------------------------------------------------------------------------
# Plus courts chemins (Dijkstra arrière vers une destination)
# ----------------------------------------------------------------------------
def backward_dijkstra(net: RoadNetwork, cost, dest):
    dist = np.full(net.N, np.inf)
    nxt = np.full(net.N, -1, dtype=int)
    dist[dest] = 0.0
    heap = [(0.0, dest)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]:
            continue
        for e in net.in_edges[u]:
            w = net.e_from[e]
            nd = d + cost[e]
            if nd < dist[w]:
                dist[w] = nd
                nxt[w] = e
                heapq.heappush(heap, (nd, w))
    return dist, nxt


# ----------------------------------------------------------------------------
# Service d'information trafic (ce que verrait une appli type Google Maps)
# ----------------------------------------------------------------------------
class TrafficInfo:
    K = 6  # horizons de prédiction (x intervalle)

    def __init__(self, net: RoadNetwork, predictor=None, interval=30.0):
        self.net, self.predictor, self.interval = net, predictor, interval
        self.tt_now = net.e_ff.copy()
        self.pred = np.tile(net.e_ff[:, None], (1, self.K))
        self.hist = {k: [] for k in ("tt", "dens", "speed", "inflow", "queue")}
        self.times = []
        self.planned = np.zeros(net.E)
        self.plans = {}
        self._cache = {}

    def update(self, rec, t):
        for k in self.hist:
            self.hist[k].append(rec[k])
        self.times.append(t)
        self.tt_now = rec["tt"] * self.net.e_ff
        if self.predictor is not None:
            self.pred = self.predictor.predict_seconds(self, len(self.times) - 1)
        else:
            self.pred = np.tile(self.tt_now[:, None], (1, self.K))
        self._cache.clear()

    def edge_cost(self, mode):
        n = self.net
        if mode == "ff":
            return n.e_ff
        if mode == "dist":
            return n.e_len
        if mode == "now":
            return self.tt_now
        if mode == "pred":
            return self.pred[:, 1:].mean(1)
        raise ValueError(mode)

    def ctg(self, mode, dest):
        """Coût restant (dist[N]) et prochain tronçon (nxt[N]) vers `dest`."""
        key = (mode, dest)
        r = self._cache.get(key)
        if r is None:
            r = backward_dijkstra(self.net, self.edge_cost(mode), dest)
            self._cache[key] = r
        return r

    # charge planifiée (intentions des véhicules connectés)
    def set_plan(self, vid, edges):
        old = self.plans.pop(vid, None)
        if old:
            self.planned[old] -= 1
        if edges:
            self.plans[vid] = edges
            self.planned[edges] += 1


# ----------------------------------------------------------------------------
# Simulateur
# ----------------------------------------------------------------------------
class Simulator:
    def __init__(self, net: RoadNetwork, trips, ctrl_policy, bg_policy, predictor=None,
                 dt=2.0, interval=30.0, duration=3600, extra_time=1500, teleport=240.0):
        self.net, self.trips = net, trips
        self.ctrl_policy, self.bg_policy = ctrl_policy, bg_policy
        self.dt, self.interval, self.duration = dt, interval, duration
        self.t_max = duration + extra_time
        self.teleport_time = teleport
        self.info = TrafficInfo(net, predictor, interval)

        n = len(trips)
        self.n = n
        self.depart = np.array([tr[0] for tr in trips])
        self.orig = np.array([tr[1] for tr in trips], dtype=int)
        self.dest = np.array([tr[2] for tr in trips], dtype=int)
        self.controlled = np.array([tr[3] for tr in trips], dtype=bool)
        self.state = np.zeros(n, dtype=np.int8)       # 0 attente, 1 sur le réseau, 2 arrivé
        self.edge = np.full(n, -1, dtype=int)
        self.pos = np.zeros(n)
        self.t_end = np.full(n, np.nan)               # instant où le véhicule atteint la fin du tronçon
        self.t_enter = np.zeros(n)
        self.next_edge = np.full(n, -1, dtype=int)
        self.t_arrive = np.full(n, np.nan)
        self.hops = np.zeros(n, dtype=int)
        self.dist_done = np.zeros(n)
        self.ff_best = np.zeros(n)

        E = net.E
        self.count = np.zeros(E, dtype=int)
        self.credit_e = np.ones(E)
        self.credit_n = np.ones(net.N)
        self.inc_factor = np.ones(E)                  # incidents (1 = normal)
        self.incidents = []                           # (edge, t_end)
        self.speed = net.e_vf.copy()
        self.t = 0.0
        self.next_dep = 0
        self.waiting = []
        self.teleports = 0
        self.max_hops = 4 * (net.rows + net.cols)

        self._acc = self._new_acc()
        self.edge_vehtime = np.zeros(E)               # véhicules*s cumulés par tronçon
        self.series = {k: [] for k in ("t", "active", "waiting", "speed", "congested", "arrived")}

        ff_cache = {}
        for i in range(n):
            d = self.dest[i]
            if d not in ff_cache:
                ff_cache[d] = backward_dijkstra(net, net.e_ff, d)[0]
            self.ff_best[i] = ff_cache[d][self.orig[i]]

    def _new_acc(self):
        E = self.net.E
        return {"count": np.zeros(E), "speed": np.zeros(E), "queue": np.zeros(E),
                "inflow": np.zeros(E), "steps": 0}

    # --------------------------------------------------------------
    def add_incident(self, edge, duration=600.0, factor=0.25):
        self.inc_factor[edge] = factor
        self.incidents.append((edge, self.t + duration))

    def _decide(self, v, node, prev_edge):
        pol = self.ctrl_policy if self.controlled[v] else self.bg_policy
        if self.hops[v] > self.max_hops:
            pol = self.bg_policy
        return pol.choose(self, v, node, prev_edge)

    def _enter(self, v, e):
        self.edge[v] = e
        self.pos[v] = 0.0
        self.t_end[v] = np.nan
        self.t_enter[v] = self.t
        self.next_edge[v] = -1
        self.count[e] += 1
        self.hops[v] += 1
        self._acc["inflow"][e] += 1

    def _finish(self, v):
        e = self.edge[v]
        self.count[e] -= 1
        self.dist_done[v] += self.net.e_len[e]
        self.state[v] = 2
        self.edge[v] = -1
        self.t_arrive[v] = self.t + self.dt
        pol = self.ctrl_policy if self.controlled[v] else self.bg_policy
        if hasattr(pol, "on_finish"):
            pol.on_finish(self, v)

    @property
    def done(self):
        return self.t >= self.t_max or (self.t >= self.duration and self.next_dep >= self.n
                                         and not self.waiting and not (self.state == 1).any())

    # --------------------------------------------------------------
    def step(self):
        net, dt, t = self.net, self.dt, self.t

        # incidents terminés
        if self.incidents:
            keep = []
            for e, te in self.incidents:
                if t >= te:
                    self.inc_factor[e] = 1.0
                else:
                    keep.append((e, te))
            self.incidents = keep

        # 1) départs
        while self.next_dep < self.n and self.depart[self.next_dep] <= t:
            self.waiting.append(self.next_dep)
            self.next_dep += 1
        if self.waiting:
            used, still = set(), []
            for v in self.waiting:
                if self.next_edge[v] < 0:
                    self.next_edge[v] = self._decide(v, self.orig[v], -1)
                e = self.next_edge[v]
                if e in used or self.count[e] >= net.e_cap[e]:
                    still.append(v)
                    continue
                used.add(e)
                self.state[v] = 1
                self._enter(v, e)
            self.waiting = still

        # 2) vitesse (Greenshields) et déplacement
        vf = net.e_vf * self.inc_factor
        self.speed = vf * np.maximum(0.06, 1.0 - self.count / net.e_cap)
        act = np.nonzero(self.state == 1)[0]
        if len(act):
            e = self.edge[act]
            L = net.e_len[e]
            self.pos[act] = np.minimum(self.pos[act] + self.speed[e] * dt, L)
            reached = act[self.pos[act] >= L - 1e-9]
        else:
            reached = act

        # 3) arrivée en bout de tronçon : décision à l'intersection
        if len(reached):
            new = reached[np.isnan(self.t_end[reached])]
            for v in new:
                self.t_end[v] = t + dt
                node = net.e_to[self.edge[v]]
                if node != self.dest[v]:
                    self.next_edge[v] = self._decide(v, node, self.edge[v])

        # 4) passage des intersections (FIFO, débit limité, remontée de file)
        qout = net.e_qout * self.inc_factor
        self.credit_e = np.minimum(self.credit_e + qout * dt, np.maximum(1.0, qout * dt))
        self.credit_n = np.minimum(self.credit_n + net.node_q * dt, np.maximum(1.0, net.node_q * dt))
        queue = np.zeros(net.E)
        if len(reached):
            order = reached[np.lexsort((reached, self.t_end[reached]))]
            blocked = set()
            for v in order:
                e = self.edge[v]
                if e in blocked or self.credit_e[e] < 1.0:
                    queue[e] += 1
                    continue
                node = net.e_to[e]
                if node == self.dest[v]:
                    self.credit_e[e] -= 1.0
                    self._finish(v)
                    continue
                ne = self.next_edge[v]
                if self.credit_n[node] < 1.0:
                    queue[e] += 1
                    continue
                if self.count[ne] >= net.e_cap[ne]:
                    if t - self.t_end[v] < self.teleport_time:
                        queue[e] += 1
                        if net.e_lanes[e] < 2:
                            blocked.add(e)     # tête de file bloquée sur une voie unique
                        continue
                    self.teleports += 1
                self.credit_e[e] -= 1.0
                self.credit_n[node] -= 1.0
                self.count[e] -= 1
                self.dist_done[v] += net.e_len[e]
                self._enter(v, ne)

        # 5) statistiques
        a = self._acc
        a["count"] += self.count
        a["speed"] += self.speed
        a["queue"] += queue
        a["steps"] += 1
        self.edge_vehtime += self.count * dt
        self.t = t + dt
        if int(round(self.t / dt)) % int(round(self.interval / dt)) == 0:
            self._close_interval()
        if hasattr(self.ctrl_policy, "after_step"):
            self.ctrl_policy.after_step(self)

    def _close_interval(self):
        net, a = self.net, self._acc
        s = max(a["steps"], 1)
        cnt = a["count"] / s
        spd = np.maximum(a["speed"] / s, 0.3)
        q = a["queue"] / s
        tt = net.e_len / spd + q / net.e_qout
        rec = {
            "tt": np.clip(tt / net.e_ff, 1.0, 40.0),
            "dens": cnt / net.e_cap,
            "speed": spd / net.e_vf,
            "inflow": a["inflow"] / (net.e_qout * self.interval),
            "queue": q / net.e_cap,
        }
        self.info.update(rec, self.t)
        self._acc = self._new_acc()

        act = self.state == 1
        n_act = int(act.sum())
        sp = float((self.speed[self.edge[act]] / net.e_vf[self.edge[act]]).mean()) if n_act else 1.0
        self.series["t"].append(self.t)
        self.series["active"].append(n_act)
        self.series["waiting"].append(len(self.waiting))
        self.series["speed"].append(sp)
        self.series["congested"].append(int((rec["dens"] > 0.5).sum()))
        self.series["arrived"].append(int((self.state == 2).sum()))

    def run(self, callback=None):
        while not self.done:
            self.step()
            if callback is not None:
                callback(self)
        return self

    # --------------------------------------------------------------
    def metrics(self):
        arrived = self.state == 2
        tt = self.t_arrive - self.depart
        res = {}
        for name, mask in (("all", np.ones(self.n, bool)), ("controlled", self.controlled),
                           ("background", ~self.controlled)):
            m = mask & arrived
            x = tt[m]
            res[name] = {
                "n": int(mask.sum()),
                "arrived": int(m.sum()),
                "mean_tt": float(x.mean()) if len(x) else float("nan"),
                "median_tt": float(np.median(x)) if len(x) else float("nan"),
                "p95_tt": float(np.percentile(x, 95)) if len(x) else float("nan"),
                "mean_delay": float((x - self.ff_best[m]).mean()) if len(x) else float("nan"),
            }
        vt = self.edge_vehtime
        srt = np.sort(vt)
        k = np.arange(1, len(srt) + 1)
        gini = float((2 * (k * srt).sum() / (len(srt) * srt.sum()) - (len(srt) + 1) / len(srt))) if srt.sum() > 0 else 0.0
        res["network"] = {
            "teleports": int(self.teleports),
            "gini_load": gini,
            "mean_speed_ratio": float(np.mean(self.series["speed"])) if self.series["speed"] else 1.0,
            "total_veh_hours": float(np.nansum(tt[arrived]) / 3600.0),
            "unfinished": int((~arrived).sum()),
            "sim_end": float(self.t),
        }
        return res

    def snapshot(self):
        """État courant pour l'affichage (positions des véhicules)."""
        net = self.net
        act = np.nonzero(self.state == 1)[0]
        e = self.edge[act]
        frac = self.pos[act] / net.e_len[e]
        p0 = net.node_xy[net.e_from[e]]
        p1 = net.node_xy[net.e_to[e]]
        d = (p1 - p0) / net.e_len[e][:, None]
        off = np.stack([-d[:, 1], d[:, 0]], 1) * 7.0          # décalage voie de droite
        xy = p0 + (p1 - p0) * frac[:, None] + off
        return {
            "t": float(self.t),
            "x": np.round(xy[:, 0], 1).tolist(),
            "y": np.round(xy[:, 1], 1).tolist(),
            "c": self.controlled[act].astype(int).tolist(),
            "dens": np.round(self.count / net.e_cap, 3).tolist(),
            "inc": [int(x) for x, _ in self.incidents],
            "active": int(len(act)),
            "waiting": len(self.waiting),
            "arrived": int((self.state == 2).sum()),
            "total": int(self.n),
            "teleports": int(self.teleports),
        }
