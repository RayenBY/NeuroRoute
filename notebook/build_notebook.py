"""Génère SmartRouting_ANN_RL_SUMO.ipynb (notebook Google Colab).

    python build_notebook.py
"""
import base64
import json
import os

CELLS = []
LIB_TAG = "neuroroute-lib"   # cellules de définitions exécutées aussi par l'application web


def md(s):
    CELLS.append(("markdown", s.strip("\n"), False))


def code(s, lib=False):
    CELLS.append(("code", s.strip("\n"), lib))


def lib(s):
    code(s, lib=True)


# =============================================================================
md(r"""
# 🚦 NeuroRoute — Navigation routière intelligente : ANN + Reinforcement Learning multi-agent, simulé avec SUMO

**Idée du projet.** Un GPS classique cherche le chemin le plus court ou le plus rapide *selon le trafic actuel*.
Problème : (1) le trafic aura changé quand la voiture arrivera sur la route, et (2) si tout le monde reçoit le même
« meilleur » itinéraire, on crée un nouvel embouteillage.

Notre architecture :

| Bloc | Rôle |
|---|---|
| **ANN** (réseau de neurones, PyTorch) | prédit, pour chaque tronçon, le temps de parcours dans **+30 s … +180 s** à partir de l'historique (nombre de véhicules, vitesse moyenne, densité, véhicules à l'arrêt, temps de parcours) et de l'état des tronçons voisins |
| **RL multi-agent** (Deep Q-Network partagé) | chaque voiture connectée est un **agent** (départ, destination). À chaque intersection il choisit la prochaine route avec un réseau Q qui utilise les **prédictions de l'ANN** et la **charge déjà planifiée par les autres agents** ; la récompense inclut le **coût marginal imposé aux autres** → répartition du trafic |
| **SUMO** | simulateur microscopique de référence, piloté en Python avec TraCI / libsumo |

**Plan du notebook**

1. Installation de SUMO et configuration
2. Le réseau réel : **toutes les rues carrossables d'Ariana Soghra** (OpenStreetMap) importées dans SUMO, feux aux
   carrefours principaux, pôle **ESPRIT / Technopole El Ghazala** et ses 3 accès
3. Génération de la demande (heure de pointe vers le pôle)
4. Couplage Python ↔ SUMO (TraCI) et méthodes de référence
5. Collecte de données → **entraînement de l'ANN** → évaluation vs persistance
6. **Entraînement RL multi-agent** (Double DQN, paramètres partagés)
7. **Comparaison** : statique vs réactif (type Google Maps) vs ANN seul vs ANN + RL
8. Analyse de la répartition du trafic entre les accès au pôle, robustesse (accident)
9. Le modèle comme service GPS (API pas-à-pas) et **export du bundle** `neuroroute_models.zip`

> 🔗 **Ce notebook est le modèle de l'application web NeuroRoute.** Les cellules marquées du tag `neuroroute-lib`
> (définitions : ville, couplage SUMO, ANN, agent RL, planificateur d'itinéraire) sont chargées et exécutées telles
> quelles par le serveur de l'application, et les poids exportés à la fin (`neuroroute_models.zip`) sont importés dans
> l'application (onglet *Modèles → Importer un bundle*). Pour voir les tags sous Colab : *Affichage → Tags de cellule*.

> ⏱️ En mode `QUICK = True` le notebook complet tourne en ~30-45 min sur Colab (CPU suffit, pas besoin de GPU).
> Passez `QUICK = False` pour des résultats plus solides (plus de données / d'épisodes).

> 🗺️ Données cartographiques © contributeurs OpenStreetMap (licence ODbL), embarquées dans le notebook
> (aucun téléchargement : le réseau est identique sous Colab et dans l'application).
""")

md("## 1. Installation et configuration")

code(r"""
# Installation de SUMO (binaire + bibliothèques Python). Fonctionne sur Colab et en local.
# Version fixée : netconvert doit produire exactement le même réseau que celui de l'application web.
%pip install -q eclipse-sumo==1.29.0 traci==1.29.0 sumolib==1.29.0 libsumo==1.29.0 scipy
""")

lib(r"""
import os, sys, math, time, json, heapq, random, shutil, warnings, gzip, base64, hashlib, re, subprocess
from collections import Counter
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra, connected_components
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

import sumo
os.environ.setdefault("SUMO_HOME", sumo.SUMO_HOME)
try:                                   # libsumo = SUMO chargé en bibliothèque (beaucoup plus rapide)
    import libsumo as traci
    BACKEND = "libsumo"
except Exception:                      # repli : TraCI classique (socket)
    import traci
    BACKEND = "traci"
import traci.constants as tc
import sumolib

def sumo_binary(name):
    p = shutil.which(name)
    if p:
        return p
    return os.path.join(sumo.SUMO_HOME, "bin", name + (".exe" if os.name == "nt" else ""))

SUMO_BIN, NETCONVERT = sumo_binary("sumo"), sumo_binary("netconvert")

NEUROROUTE_VERSION = 3   # format du bundle de modèles lu par l'application web
QUICK = True             # False = entraînement plus long et résultats plus stables
if "NEUROROUTE_QUICK" in os.environ:          # l'application web peut relancer ce notebook en mode rapide ou complet
    QUICK = os.environ["NEUROROUTE_QUICK"] == "1"
CFG = dict(
    duration=3600,          # 1 h simulée (heure de pointe au milieu)
    extra_time=1500,        # temps max après la fin des départs
    interval=30,            # pas d'agrégation des mesures de trafic (s)
    K=6,                    # horizons de prédiction : +30 s ... +180 s
    base_rate=1.0,          # véh/s (x scale) — calibré pour saturer les accès au pôle à la pointe
    penetration=0.8,        # part des véhicules utilisant l'application
    test_scale=1.3,         # demande du scénario de test
    n_data_runs=8 if QUICK else 16,
    ann_epochs=25 if QUICK else 50,
    rl_episodes=5 if QUICK else 14,
    lam=0.5,                # poids de l'externalité (coût imposé aux autres) dans la récompense RL
)
WORK = os.environ.get("NEUROROUTE_WORK", "sumo_city")   # dossier des fichiers SUMO générés
os.makedirs(WORK, exist_ok=True)
random.seed(0); np.random.seed(0); torch.manual_seed(0)
DEVICE = "cpu"   # petits réseaux, décisions une par une : le CPU est le plus rapide ici
print("Backend SUMO :", BACKEND, "| SUMO_HOME =", os.environ["SUMO_HOME"])
print("sumo :", SUMO_BIN, "| torch", torch.__version__)
""")

# =============================================================================
md(r"""
## 2. Le réseau réel : Ariana Soghra → pôle ESPRIT / Technopole El Ghazala

* **Toutes les rues carrossables** de la zone (≈ 2,4 × 2,6 km) sont extraites d'OpenStreetMap : rues résidentielles,
  rues de desserte, avenues (types OSM `residential`, `unclassified`, `tertiary`, `living_street`…). Les voies de
  service (parkings, accès privés) et les chemins piétons ne sont pas simulés.
* `netconvert` (SUMO) construit le réseau : sens uniques d'OSM, carrefours proches fusionnés, ronds-points, vitesses
  urbaines (40 km/h dans les quartiers, 50 km/h sur les avenues). On ne garde que la partie **fortement connexe**
  (depuis n'importe quel tronçon on peut atteindre n'importe quel autre).
* **Feux tricolores adaptatifs** aux carrefours principaux (au moins 3 branches entrantes sur les avenues).
* Le **pôle ESPRIT / Technopole** (à l'est de l'avenue diagonale) n'est accessible que par **3 accès** : c'est le
  goulot d'étranglement de l'heure de pointe (l'équivalent des « ponts » d'une ville traversée par une rivière).
""")

lib(r"""
# Données : rues carrossables d'OpenStreetMap autour d'Ariana Soghra (© contributeurs OSM, ODbL), découpées à la zone
# d'étude, au format OSM XML compressé (gzip + base64). Produit par notebook/make_roads_data.py.
ROADS_OSM_B64 = (
__ROADS_B64__
)
""")

lib(r"""
BBOX = (36.8890, 10.1700, 36.9110, 10.1990)          # sud, ouest, nord, est
ROAD_TYPES = {   # type OSM : (priorité, voies par sens, vitesse km/h)
    "trunk": (13, 2, 70), "primary": (12, 2, 60), "secondary": (11, 1, 50), "tertiary": (10, 1, 50),
    "trunk_link": (12, 1, 50), "primary_link": (11, 1, 50), "secondary_link": (10, 1, 40), "tertiary_link": (9, 1, 40),
    "unclassified": (6, 1, 40), "residential": (5, 1, 40), "living_street": (3, 1, 20)}
AVENUE = ((10.1863, 36.8970), (10.1915, 36.9060))   # avenue diagonale à l'ouest du pôle (sud-ouest -> nord-est)
NE_ROAD = ((10.1890, 36.9070), (10.1990, 36.9005))  # route au nord du pôle
ESPRIT = (10.18997, 36.89978)                       # (lon, lat)
GATES = {"accès nord": (10.1918, 36.9046), "rond-point de l'avenue": (10.1899, 36.9015),
         "rue Newton": (10.1884, 36.8984)}          # les 3 accès au pôle (repérés sur la carte)
KX, KY = 111320 * math.cos(math.radians(36.9)), 110950.0   # mètres par degré de longitude / latitude
NC_OPTIONS = ["--no-turnarounds.except-deadend", "--tls.default-type", "actuated", "--output.street-names",
              "--junctions.corner-detail", "0", "--rectangular-lane-cut", "--no-warnings", "true"]


def _side(lon, lat, line):
    # distance signée (m) à la droite `line` : > 0 à droite (en allant du 1er point vers le 2e)
    (a0, a1), (b0, b1) = line
    dx, dy = (b0 - a0) * KX, (b1 - a1) * KY
    vx, vy = (lon - a0) * KX, (lat - a1) * KY
    return (dy * vx - dx * vy) / math.hypot(dx, dy)


def _netconvert(args):
    r = subprocess.run([NETCONVERT] + args + NC_OPTIONS, capture_output=True, text=True)
    assert r.returncode == 0, "netconvert a échoué :\n" + r.stderr[-2000:]


def _road_edges(net):
    return sorted((e for e in net.getEdges() if e.getFunction() != "internal"), key=lambda e: e.getID())


def _movements(edges):
    # graphe des MOUVEMENTS autorisés (connexions SUMO) : tronçon x -> tronçon y
    idx = {e.getID(): i for i, e in enumerate(edges)}
    arcs = [(i, idx[t.getID()]) for i, e in enumerate(edges) for t in e.getOutgoing() if t.getID() in idx]
    r, c = np.array(arcs).T
    return csr_matrix((np.ones(len(r)), (r, c)), shape=(len(edges), len(edges)))


def _choose_signals(net, spacing=140.0):
    # feux : carrefours d'au moins 3 branches entrantes sur les avenues, espacés d'au moins `spacing` m
    rb = {n if isinstance(n, str) else n.getID() for r in net.getRoundabouts() for n in r.getNodes()}
    rank = lambda e: e.getType().replace("highway.", "").split("_")[0]
    cand = []
    for n in net.getNodes():
        if n.getID() in rb:
            continue
        es = [e for e in n.getIncoming() + n.getOutgoing() if e.getFunction() != "internal"]
        other = lambda e: (e.getFromNode() if e.getToNode() is n else e.getToNode()).getID()
        legs = len({other(e) for e in es})
        main = len({other(e) for e in es if rank(e) in ("trunk", "primary", "secondary", "tertiary", "unclassified")})
        big = len({other(e) for e in es if rank(e) in ("trunk", "primary", "secondary", "tertiary")})
        n_in = len([e for e in n.getIncoming() if e.getFunction() != "internal"])
        if n.getType().startswith("traffic_light") or (n_in >= 3 and ((legs >= 4 and main >= 2) or (big >= 2 and legs >= 3))):
            cand.append((legs + 2 * main + 2 * big, n.getID(), n.getCoord()))
    chosen = []
    for _, nid, p in sorted(cand, key=lambda c: (-c[0], c[1])):
        if all(math.dist(p, q) > spacing for _, q in chosen):
            chosen.append((nid, p))
    return [nid for nid, _ in chosen]


def build_network(folder):
    # OSM -> réseau SUMO (mis en cache : reconstruit seulement si les données ou les options changent)
    net_file, key_file = f"{folder}/city.net.xml", f"{folder}/city.key"
    key = hashlib.sha1((ROADS_OSM_B64 + repr(ROAD_TYPES) + repr(NC_OPTIONS) + "v3").encode()).hexdigest()
    if os.path.exists(net_file) and os.path.exists(key_file) and open(key_file).read() == key:
        return net_file
    with open(f"{folder}/roads.osm", "wb") as f:
        f.write(gzip.decompress(base64.b64decode(ROADS_OSM_B64)))
    with open(f"{folder}/roads.typ.xml", "w") as f:
        f.write("<types>\n")
        for k, (pr, nl, v) in ROAD_TYPES.items():
            f.write(f'  <type id="highway.{k}" priority="{pr}" numLanes="{nl}" speed="{v / 3.6:.2f}" oneway="false" '
                    f'disallow="pedestrian bicycle tram rail_urban rail rail_electric"/>\n')
        f.write("</types>\n")
    cur = f"{folder}/raw.net.xml"
    _netconvert(["--osm-files", f"{folder}/roads.osm", "--type-files", f"{folder}/roads.typ.xml", "-o", cur,
                 "--geometry.remove", "--roundabouts.guess", "--junctions.join", "--junctions.join-dist", "15",
                 "--tls.guess-signals", "--tls.discard-simple", "--tls.join", "--remove-edges.isolated",
                 "--keep-edges.components", "1"])
    for it in range(8):   # partie fortement connexe (les impasses en sens unique sont retirées)
        net = sumolib.net.readNet(cur)
        edges = _road_edges(net)
        _, lab = connected_components(_movements(edges), connection="strong")
        big = np.bincount(lab).argmax()
        if (lab == big).all():
            break
        with open(f"{folder}/keep.txt", "w") as f:
            f.write("\n".join(e.getID() for e, l in zip(edges, lab) if l == big))
        _netconvert(["-s", cur, "-o", f"{folder}/scc{it}.net.xml", "--keep-edges.input-file", f"{folder}/keep.txt"])
        cur = f"{folder}/scc{it}.net.xml"
    _netconvert(["-s", cur, "-o", net_file, "--tls.set", ",".join(_choose_signals(net))])
    with open(key_file, "w") as f:
        f.write(key)
    return net_file


class City:
    def __init__(self, folder):
        self.net_file = build_network(folder)
        net = sumolib.net.readNet(self.net_file)
        edges = _road_edges(net)
        nodes = sorted({n.getID() for e in edges for n in (e.getFromNode(), e.getToNode())})
        nidx = {n: i for i, n in enumerate(nodes)}
        self.nids, self.N, self.E = nodes, len(nodes), len(edges)
        self.eids = [e.getID() for e in edges]
        self.idx = {k: i for i, k in enumerate(self.eids)}
        self.e_from = np.array([nidx[e.getFromNode().getID()] for e in edges])
        self.e_to = np.array([nidx[e.getToNode().getID()] for e in edges])
        self.e_lanes = np.array([e.getLaneNumber() for e in edges], float)
        self.e_vf = np.array([e.getSpeed() for e in edges])
        self.e_len = np.array([e.getLength() for e in edges])
        self.e_cap = np.maximum(np.floor(self.e_len * self.e_lanes / 7.5), 2)    # véhicules que peut contenir le tronçon
        self.e_ff = self.e_len / self.e_vf                                         # temps de parcours à vide (s)
        self.e_type = [e.getType().replace("highway.", "") for e in edges]
        self.e_name = [e.getName() or "" for e in edges]
        self.e_arterial = np.array([t.split("_")[0] in ("trunk", "primary", "secondary", "tertiary", "unclassified")
                                    for t in self.e_type])
        # mouvements autorisés à la fin de chaque tronçon (demi-tour seulement dans les impasses)
        self.succ = [sorted(self.idx[t.getID()] for t in e.getOutgoing() if t.getID() in self.idx) for e in edges]
        self.max_choices = max(len(s) for s in self.succ)
        self.reverse = np.array([self.idx.get(k[1:] if k.startswith("-") else "-" + k, -1) for k in self.eids])
        self.out_edges = [[] for _ in range(self.N)]; self.in_edges = [[] for _ in range(self.N)]
        for i in range(self.E):
            self.out_edges[self.e_from[i]].append(i); self.in_edges[self.e_to[i]].append(i)
        prev = [[] for _ in range(self.E)]
        for x in range(self.E):
            for y in self.succ[x]:
                prev[y].append(x)
        self.upstream = [[j for j in prev[i] if j != self.reverse[i]] for i in range(self.E)]
        self.downstream = [[j for j in self.succ[i] if j != self.reverse[i]] for i in range(self.E)]
        # graphe des mouvements inversé (ligne y, colonne x quand x -> y est permis) pour le Dijkstra arrière
        r = [y for x in range(self.E) for y in self.succ[x]]; c = [x for x in range(self.E) for y in self.succ[x]]
        self.rev_graph = csr_matrix((np.ones(len(r)), (r, c)), shape=(self.E, self.E))
        self.tls = [i for i, n in enumerate(nodes) if net.getNode(n).getType().startswith("traffic_light")]
        # coordonnées : SUMO (x, y en mètres) -> (lon, lat) par ajustement affine sur les nœuds OSM (erreur < 0.2 m)
        osm = gzip.decompress(base64.b64decode(ROADS_OSM_B64)).decode()
        ll = {m[0]: (float(m[2]), float(m[1])) for m in re.findall(r'<node id="(\d+)" lat="([-\d.]+)" lon="([-\d.]+)"', osm)}
        self.xy = np.array([net.getNode(n).getCoord()[:2] for n in nodes])
        known = [i for i, n in enumerate(nodes) if n in ll]
        self.proj = np.linalg.lstsq(np.c_[self.xy[known], np.ones(len(known))],
                                    np.array([ll[nodes[i]] for i in known]), rcond=None)[0]
        self.ll = self.to_ll(self.xy)
        self.e_shape = [self.to_ll(np.array(e.getShape(True))[:, :2]) for e in edges]
        self.e_mid = (self.xy[self.e_from] + self.xy[self.e_to]) / 2
        # pôle ESPRIT / Technopole : à l'est de l'avenue, au sud de la route nord-est
        zone = np.array([_side(lo, la, AVENUE) > 12 and _side(lo, la, NE_ROAD) > 12 and la > 36.8965 for lo, la in self.ll])
        self.zone_nodes = np.nonzero(zone)[0]
        self.zone_edges = np.nonzero(zone[self.e_from] & zone[self.e_to])[0]
        self.dest_edges = np.array([e for e in self.zone_edges if self.e_len[e] > 20])
        self.home_edges = np.nonzero(~zone[self.e_from] & ~zone[self.e_to] & (self.e_len > 20))[0]
        acc = np.nonzero(~zone[self.e_from] & zone[self.e_to])[0]            # tronçons qui entrent dans le pôle
        g_ll = np.array(list(GATES.values()))
        self.gate_names = list(GATES)
        self.e_gate = np.full(self.E, -1)
        for e in acc:
            self.e_gate[e] = int(np.argmin((((g_ll - self.ll[self.e_to[e]]) * [KX, KY]) ** 2).sum(1)))
        self.gates = {n: [int(e) for e in acc if self.e_gate[e] == k] for k, n in enumerate(self.gate_names)}
        # pôles secondaires du quartier (écoles, commerces, administrations...) : destinations du trafic local
        self.attractors = np.sort(np.random.default_rng(7).choice(self.home_edges, 60, replace=False))
        self.signature = hashlib.sha1(" ".join(self.eids).encode()).hexdigest()[:12]

    def to_ll(self, xy):
        return np.c_[np.asarray(xy, float), np.ones(len(xy))] @ self.proj

    def nearest_node(self, lon, lat):
        return int(np.argmin((((self.ll - [lon, lat]) * [KX, KY]) ** 2).sum(1)))


city = City(WORK)
NET_FILE = city.net_file
print(f"Ariana Soghra : {city.N} intersections, {city.E} tronçons ({city.e_len.sum() / 1000:.0f} km de voies), "
      f"{len(city.tls)} carrefours à feux, pôle ESPRIT : {len(city.zone_edges)} tronçons, accès : "
      + ", ".join(f"{n} ({len(es)})" for n, es in city.gates.items()))


def plot_city(ax, values=None, cmap="RdYlGn_r", vmax=None, title=None, lw_scale=1.0):
    from matplotlib.collections import LineCollection
    cm = plt.get_cmap(cmap)
    if values is None:
        order, cols = range(city.E), ["#334155" if a else "#94a3b8" for a in city.e_arterial]
    else:
        vmax = vmax or float(np.max(values)) or 1.0
        order = np.argsort(values)
        cols = [cm(min(v / vmax, 1.0)) if v > 0 else "#d4d4d8" for v in values]
    order = list(order)
    ax.add_collection(LineCollection([city.e_shape[i] for i in order], colors=[cols[i] for i in order],
                                     linewidths=[(2.2 if city.e_arterial[i] else 1.0) * lw_scale for i in order],
                                     capstyle="round"))
    for n, (lo, la) in GATES.items():
        ax.plot(lo, la, "o", mfc="none", mec="#7c3aed", ms=9, mew=1.6)
    ax.plot(*ESPRIT, "*", c="#db2777", ms=13)
    ax.text(ESPRIT[0] + 0.0006, ESPRIT[1] - 0.0012, "ESPRIT / Technopole", color="#db2777", fontsize=8, weight="bold")
    ax.set_xlim(BBOX[1], BBOX[3]); ax.set_ylim(BBOX[0], BBOX[2])
    ax.set_aspect(1 / math.cos(math.radians(36.9))); ax.axis("off")
    if title: ax.set_title(title, fontsize=10)
""")

code(r"""
fig, ax = plt.subplots(figsize=(7, 7))
plot_city(ax, title="Ariana Soghra (OSM) — foncé = avenues ; ○ = accès au pôle ; ★ = ESPRIT")
tl = city.ll[city.tls]; ax.plot(tl[:, 0], tl[:, 1], "o", c="#ef4444", ms=4, label="feux tricolores")
ax.legend(loc="lower left", fontsize=8); plt.show()
""")

# =============================================================================
md(r"""
## 3. Demande de trafic : une heure de pointe vers le pôle ESPRIT / Technopole

Le débit de départs suit une gaussienne centrée à ~25 min. À la pointe, près des deux tiers des trajets partent des
quartiers résidentiels d'Ariana Soghra vers le **pôle ESPRIT / Technopole** et doivent passer par l'un de ses
**3 accès** : leur capacité devient le goulot d'étranglement. Le reste est du trafic de quartier (vers des écoles,
commerces, administrations…) et des sorties du pôle. 80 % des véhicules utilisent l'application (agents), les autres
(trafic de fond) suivent l'itinéraire statique.
""")

lib(r"""
def make_trips(scale=1.0, seed=0, penetration=CFG["penetration"], duration=CFG["duration"]):
    rng = np.random.default_rng(seed)
    peak_t, width = duration * 0.42, 600
    trips = []
    for t in range(int(duration)):
        peak = math.exp(-((t - peak_t) / width) ** 2)
        for _ in range(rng.poisson(scale * CFG["base_rate"] * (0.3 + peak))):
            u, p_in = rng.random(), 0.30 + 0.35 * peak
            if u < p_in:                     # vers le pôle ESPRIT / Technopole (étudiants, salariés)
                fe, te = rng.choice(city.home_edges), rng.choice(city.dest_edges)
            elif u < p_in + 0.10:            # sorties du pôle
                fe, te = rng.choice(city.dest_edges), rng.choice(city.attractors)
            else:                            # trafic de quartier
                fe, te = rng.choice(city.home_edges), rng.choice(city.attractors)
            fe, te = int(fe), int(te)
            if fe == te or city.reverse[fe] == te or np.hypot(*(city.e_mid[fe] - city.e_mid[te])) < 400:
                continue
            trips.append((t + rng.random(), fe, te, bool(rng.random() < penetration)))
    trips.sort()
    return trips

def write_routes(trips, path):
    # Tous les véhicules reçoivent l'itinéraire le plus rapide « à vide » (GPS statique).
    # Les véhicules connectés seront ensuite re-guidés en cours de route par leur politique.
    ffi = TrafficInfo()
    with open(path, "w") as f:
        f.write('<routes>\n  <vType id="bg" color="190,190,190"/>\n  <vType id="app" color="0,220,255"/>\n')
        for i, (t, fe, te, c) in enumerate(trips):
            edges = [fe] + greedy_path(fe, te, "ff", ffi)
            f.write(f'  <vehicle id="v{i}" type="{"app" if c else "bg"}" depart="{t:.2f}" departLane="best" '
                    f'departSpeed="max"><route edges="{" ".join(city.eids[x] for x in edges)}"/></vehicle>\n')
        f.write("</routes>\n")

def random_incidents(rng, k=2):
    # k accidents aléatoires sur les avenues : (tronçon, instant, durée)
    arts = np.nonzero(city.e_arterial & (city.e_len > 40))[0]
    return [(int(rng.choice(arts)), float(rng.uniform(0.2, 0.7) * CFG["duration"]), float(rng.uniform(300, 900)))
            for _ in range(k)]
""")

code(r"""
trips = make_trips(1.0, seed=1)
dep = np.array([t[0] for t in trips])
plt.figure(figsize=(7, 2.5)); plt.hist(dep / 60, bins=60, color="#0891b2")
plt.xlabel("minute de départ"); plt.ylabel("véhicules / min"); plt.title(f"Demande (scale=1) : {len(trips)} trajets")
plt.show()
""")

# =============================================================================
md(r"""
## 4. Couplage Python ↔ SUMO

À chaque pas (1 s) on lit, via des *subscriptions* TraCI, l'état de chaque tronçon (nombre de véhicules, vitesse moyenne,
véhicules à l'arrêt). Toutes les 30 s ces mesures sont agrégées (densité, vitesse relative, temps de parcours…) :
c'est le flux de données « temps réel » d'un service type Google Maps, qui alimente l'ANN.

Quand un véhicule connecté **entre sur un tronçon qui se termine par un choix** (carrefour avec plusieurs sorties
possibles), sa politique choisit le tronçon suivant et on lui envoie le nouvel itinéraire (`traci.vehicle.setRoute`).
Le plus court chemin (Dijkstra arrière, `scipy`) est calculé sur le graphe des **mouvements autorisés** par SUMO
(interdictions de tourner, sens uniques).

**Méthodes comparées**

| Méthode | Choix de l'itinéraire |
|---|---|
| `static` | plus rapide à vide (Dijkstra sur les vitesses limites), calculé au départ, jamais recalculé |
| `reactive` | plus rapide selon le **trafic actuel**, recalculé à chaque tronçon (≈ Google Maps / Waze) |
| `ann` | plus rapide selon le **trafic prédit** par l'ANN (sans coordination) |
| `rl` | **ANN + RL multi-agent** (notre approche) |
""")

lib(r"""
def backward_dijkstra(cost, de):
    # Dijkstra arrière (scipy) sur le graphe des MOUVEMENTS autorisés par SUMO (tronçon -> tronçon).
    # rem[x] = coût restant depuis la fin du tronçon x jusqu'à la fin du tronçon destination `de`
    # nxt[x] = meilleur tronçon à prendre après x
    cost = np.asarray(cost, float)
    g = city.rev_graph.copy(); g.data = cost[g.indices]          # arc y -> x pondéré par le coût de x
    dist, pred = dijkstra(g, directed=True, indices=int(de), return_predecessors=True)
    return dist - cost + cost[de], pred.astype(int)


class TrafficInfo:
    # Service d'information trafic : mesures agrégées, prédictions ANN, plus courts chemins, intentions des agents.
    def __init__(self, predictor=None):
        self.predictor = predictor
        self.tt_now = city.e_ff.copy()
        self.pred = np.tile(city.e_ff[:, None], (1, CFG["K"]))
        self.hist = {k: [] for k in ("tt", "dens", "speed", "halt")}
        self.times = []
        self.planned = np.zeros(city.E); self.plans = {}
        self.cache = {}

    def update(self, rec, t):
        for k in self.hist:
            self.hist[k].append(rec[k])
        self.times.append(t)
        self.tt_now = rec["tt"] * city.e_ff
        self.pred = (self.predictor.predict_seconds(self, len(self.times) - 1) if self.predictor is not None
                     else np.tile(self.tt_now[:, None], (1, CFG["K"])))
        self.cache.clear()

    def cost(self, mode):
        return {"ff": city.e_ff, "now": self.tt_now, "pred": self.pred[:, 1:].mean(1)}[mode]

    def ctg(self, mode, de):
        k = (mode, de)
        if k not in self.cache:
            self.cache[k] = backward_dijkstra(self.cost(mode), de)
        return self.cache[k]

    def set_plan(self, vid, edges):
        old = self.plans.pop(vid, None)
        if old:
            self.planned[old] -= 1
        if edges:
            self.plans[vid] = edges; self.planned[edges] += 1


class SumoRun:
    # Une simulation SUMO complète pilotée par une politique pour les véhicules connectés.
    def __init__(self, trips, policy=None, predictor=None, incidents=(), seed=0, tag="run"):
        self.trips, self.policy, self.incidents = trips, policy, sorted(incidents, key=lambda x: x[1])
        self.info = TrafficInfo(predictor)
        self.seed, self.tag = seed, tag
        self.depart = {f"v{i}": t[0] for i, t in enumerate(trips)}
        self.dest_edge = {f"v{i}": t[2] for i, t in enumerate(trips)}
        self.ctrl = {f"v{i}": t[3] for i, t in enumerate(trips)}
        self.arrival, self.road = {}, {}
        self.cnt = np.zeros(city.E); self.halt = np.zeros(city.E); self.spd = city.e_vf.copy()
        self.edge_vehtime = np.zeros(city.E)
        self.gate_veh = {e: set() for es in city.gates.values() for e in es}   # véhicules passés par chaque accès
        self.teleports = 0
        self.series = {k: [] for k in ("t", "active", "speed", "congested")}

    def _close_interval(self, acc, t):
        n = max(acc["n"], 1)
        cnt, spd, halt = acc["cnt"] / n, np.maximum(acc["spd"] / n, 0.3), acc["halt"] / n
        rec = {"tt": np.clip(city.e_len / spd / city.e_ff, 1.0, 40.0), "dens": cnt / city.e_cap,
               "speed": spd / city.e_vf, "halt": halt / city.e_cap}
        self.info.update(rec, t)
        self.series["t"].append(t)
        self.series["active"].append(int(self.cnt.sum()))
        w = self.cnt.sum()
        self.series["speed"].append(float((self.spd / city.e_vf * self.cnt).sum() / w) if w else 1.0)
        self.series["congested"].append(int((rec["dens"] > 0.5).sum()))

    # --- API pas-à-pas (utilisée telle quelle par l'application web pour la simulation en direct) ---
    def start(self):
        rou = f"{WORK}/{self.tag}.rou.xml"
        write_routes(self.trips, rou)
        traci.start([SUMO_BIN, "-n", NET_FILE, "-r", rou, "--no-step-log", "true", "--no-warnings", "true",
                     "--time-to-teleport", "240", "--seed", str(self.seed), "--duration-log.disable", "true"])
        for i, e in enumerate(city.eids):
            traci.edge.subscribe(e, [tc.LAST_STEP_VEHICLE_NUMBER, tc.LAST_STEP_MEAN_SPEED,
                                     tc.LAST_STEP_VEHICLE_HALTING_NUMBER]
                                 + ([tc.LAST_STEP_VEHICLE_ID_LIST] if i in self.gate_veh else []))
        self.acc = {"cnt": np.zeros(city.E), "spd": np.zeros(city.E), "halt": np.zeros(city.E), "n": 0}
        self.restore, self.active_incidents, self.t = [], {}, 0.0
        return self

    def add_incident(self, e, duration=600.0):
        # accident immédiat sur le tronçon e (vitesse max / 4 pendant `duration` secondes)
        self.incidents = sorted(list(self.incidents) + [(int(e), self.t, float(duration))], key=lambda x: x[1])

    def step(self):
        # avance d'une seconde ; renvoie False quand la simulation est terminée
        traci.simulationStep()
        t = self.t = traci.simulation.getTime()
        # incidents : vitesse max divisée par 4 sur un tronçon pendant une durée donnée
        while self.incidents and t >= self.incidents[0][1]:
            e, _, dur = self.incidents.pop(0)
            traci.edge.setMaxSpeed(city.eids[e], city.e_vf[e] * 0.25)
            self.restore.append((t + dur, e)); self.active_incidents[e] = t + dur
        for item in [r for r in self.restore if t >= r[0]]:
            traci.edge.setMaxSpeed(city.eids[item[1]], city.e_vf[item[1]]); self.restore.remove(item)
            self.active_incidents.pop(item[1], None)
        # mesures des tronçons
        res = traci.edge.getAllSubscriptionResults()
        rs = [res[e] for e in city.eids]
        self.cnt[:] = [r[tc.LAST_STEP_VEHICLE_NUMBER] for r in rs]
        self.spd[:] = [r[tc.LAST_STEP_MEAN_SPEED] for r in rs]
        self.halt[:] = [r[tc.LAST_STEP_VEHICLE_HALTING_NUMBER] for r in rs]
        for i, seen in self.gate_veh.items():
            seen.update(rs[i][tc.LAST_STEP_VEHICLE_ID_LIST])
        acc = self.acc
        acc["cnt"] += self.cnt; acc["spd"] += self.spd; acc["halt"] += self.halt; acc["n"] += 1
        self.edge_vehtime += self.cnt
        if int(t) % CFG["interval"] == 0:
            self._close_interval(acc, t)
            self.acc = {"cnt": np.zeros(city.E), "spd": np.zeros(city.E), "halt": np.zeros(city.E), "n": 0}
        self.teleports += traci.simulation.getStartingTeleportNumber()
        # arrivées / départs
        for v in traci.simulation.getArrivedIDList():
            self.arrival[v] = t
            if self.policy is not None and self.ctrl[v]:
                self.policy.arrive(self, v, t)
            self.road.pop(v, None)
        if self.policy is not None:
            for v in traci.simulation.getDepartedIDList():
                if self.ctrl[v]:
                    traci.vehicle.subscribe(v, [tc.VAR_ROAD_ID])
                    self._enter(v, traci.vehicle.getRoadID(v), t)
            for v, r in traci.vehicle.getAllSubscriptionResults().items():
                road = r.get(tc.VAR_ROAD_ID)
                if road and road[0] != ":" and road != self.road.get(v) and self.ctrl.get(v):
                    self._enter(v, road, t)
        t_max = CFG["duration"] + CFG["extra_time"]
        return not (t >= t_max or (t > CFG["duration"] and traci.simulation.getMinExpectedNumber() == 0))

    def close(self):
        traci.close()
        self.t_end = self.t

    def run(self):
        # simulation complète (bloquante)
        self.start()
        try:
            while self.step():
                pass
        finally:
            self.close()
        return self

    def _enter(self, v, road, t):
        self.road[v] = road
        e = city.idx.get(road)
        if e is None or (len(city.succ[e]) < 2 and e != self.dest_edge[v]):
            return          # pas de choix à la fin de ce tronçon : la voiture garde son itinéraire
        route = self.policy.enter(self, v, e, t)
        if route:
            try:
                traci.vehicle.setRoute(v, [city.eids[x] for x in route])
            except Exception:
                pass

    def gate_counts(self):
        # nombre de véhicules entrés dans le pôle par chacun des accès
        return {n: sum(len(self.gate_veh[e]) for e in es) for n, es in city.gates.items()}

    def metrics(self):
        ids = list(self.depart)
        tt = np.array([self.arrival[v] - self.depart[v] if v in self.arrival else np.nan for v in ids])
        ctrl = np.array([self.ctrl[v] for v in ids])
        ok = ~np.isnan(tt)
        vt = np.sort(self.edge_vehtime); k = np.arange(1, len(vt) + 1)
        gini = float(2 * (k * vt).sum() / (len(vt) * vt.sum()) - (len(vt) + 1) / len(vt))
        return {"mean_tt": float(np.nanmean(tt)), "median_tt": float(np.nanmedian(tt)),
                "p95_tt": float(np.nanpercentile(tt, 95)),
                "ctrl_mean_tt": float(np.nanmean(tt[ctrl])) if (ctrl & ok).any() else np.nan,
                "bg_mean_tt": float(np.nanmean(tt[~ctrl])) if (~ctrl & ok).any() else np.nan,
                "arrived": int(ok.sum()), "unfinished": int((~ok).sum()), "teleports": int(self.teleports),
                "veh_hours": float(np.nansum(tt) / 3600), "gini_load": gini,
                "mean_speed_ratio": float(np.mean(self.series["speed"]))}


# ----------------------------------------------------------------------------- politiques
def candidates(e):
    # tronçons possibles à la fin de e (connexions du réseau SUMO ; demi-tour seulement dans les impasses)
    return city.succ[e]

def greedy_path(prev, de, mode, info, guard=600):
    # suite optimale (selon le coût `mode`) après le tronçon `prev`, jusqu'au tronçon destination inclus
    _, nxt = info.ctg(mode, de)
    path = []
    while prev != de and len(path) < guard:
        prev = int(nxt[prev]); path.append(prev)
    return path

def complete_route(e, a, de, mode, info):
    # [tronçon actuel, choix a, ... suite optimale jusqu'à la destination]
    return [e, a] + greedy_path(a, de, mode, info)


class ShortestPolicy:
    # Choisit le tronçon minimisant  temps(a) + coût restant  selon un mode : "now" (réactif) ou "pred" (ANN).
    def __init__(self, mode):
        self.mode = mode

    def scores(self, sim, e, cands, de):
        info = sim.info
        tt = info.tt_now if self.mode == "now" else info.pred[:, 0]
        rem, _ = info.ctg(self.mode, de)
        return np.array([tt[a] + rem[a] for a in cands])

    def enter(self, sim, v, e, t):
        de = sim.dest_edge[v]
        if e == de:
            return None
        cands = candidates(e)
        a = cands[int(np.argmin(self.scores(sim, e, cands, de)))]
        return complete_route(e, a, de, self.mode, sim.info)

    def arrive(self, sim, v, t):
        pass

print("Couplage SUMO prêt.")
""")

code(r"""
# Test rapide : une simulation avec le routage statique de SUMO
t0 = time.time()
test = SumoRun(make_trips(1.0, seed=3), policy=None, tag="test").run()
m = test.metrics()
print(f"{len(test.trips)} véhicules simulés en {time.time() - t0:.1f} s — temps moyen {m['mean_tt']:.0f} s, "
      f"téléportations {m['teleports']}")
""")

# =============================================================================
md(r"""
## 5. Modèle 1 — ANN de prédiction du trafic

**Données.** On lance plusieurs simulations SUMO avec des GPS classiques (statique / réactif), des niveaux de demande
différents et des accidents aléatoires. Toutes les 30 s on enregistre, pour chacun des tronçons : temps de parcours,
densité, vitesse moyenne, véhicules à l'arrêt. Le réseau réel compte plus de 2 000 tronçons : on tire au hasard des
exemples (tronçon emprunté, instant), au plus 40 000 par simulation.

**Entrées de l'ANN** (par tronçon, à l'instant *k*) : 4 retards du temps de parcours et de la densité, 2 retards de la
vitesse et des arrêts, densités/arrêts des tronçons **amont et aval** (propagation des bouchons), niveau global de trafic
et sa tendance, caractéristiques de la route, heure.

**Sorties** : variation du log-temps de parcours à +30, +60, …, +180 s (prédiction des 6 horizons en même temps).

**Perte** : erreur absolue (L1) pondérée par le temps de parcours actuel du tronçon (en secondes). La L1 prédit la
*médiane* du changement : sur un tronçon fluide elle apprend « pas de changement » (là où la persistance est exacte) au
lieu d'une petite dérive moyenne ; la pondération aligne l'entraînement sur la métrique évaluée (MAE en secondes).
""")

code(r"""
rng = np.random.default_rng(0)
data_runs = []
scales = np.linspace(0.8, 1.5, CFG["n_data_runs"])
for i, sc in enumerate(scales):
    pol = None if i % 2 == 0 else ShortestPolicy("now")
    t0 = time.time()
    r = SumoRun(make_trips(sc, seed=100 + i, penetration=float(rng.uniform(0.3, 0.9))), policy=pol,
                incidents=random_incidents(rng), seed=i, tag=f"data{i}").run()
    data_runs.append(r.info)
    print(f"collecte {i + 1}/{len(scales)} : demande ×{sc:.2f}, {'réactif' if pol else 'statique'}, "
          f"{len(r.info.times)} intervalles, temps moyen {r.metrics()['mean_tt']:.0f} s ({time.time() - t0:.0f} s)")
""")

lib(r"""
K = CFG["K"]

def _mean_matrix(nbrs):
    # matrice creuse : (M @ x)[i] = moyenne de x sur les voisins de i
    r = [i for i, js in enumerate(nbrs) for _ in js]; c = [j for js in nbrs for j in js]
    w = [1 / len(js) for js in nbrs for _ in js]
    return csr_matrix((w, (r, c)), shape=(city.E, city.E))

UP, DOWN = _mean_matrix(city.upstream), _mean_matrix(city.downstream)   # tronçons amont / aval

def ann_features(hist, times, k):
    lag = lambda n, l: hist[n][max(k - l, 0)]
    lt0 = np.log(lag("tt", 0))
    cols = [np.log(lag("tt", l)) for l in range(4)] + [lag("dens", l) for l in range(4)]
    cols += [lag("speed", l) for l in range(2)] + [lag("halt", l) for l in range(2)]
    d0, h0 = lag("dens", 0), lag("halt", 0)
    cols += [UP @ d0, UP @ lag("dens", 1), DOWN @ d0, UP @ h0, DOWN @ h0, UP @ lt0]
    g0, g2 = d0.mean(), lag("dens", 2).mean()
    cols += [np.full(city.E, g0 * 5), np.full(city.E, (g0 - g2) * 20)]
    cols += [city.e_lanes - 1, city.e_vf / 20, city.e_len / 250]
    tod = times[k] / 3600
    cols += [np.full(city.E, np.sin(np.pi * tod)), np.full(city.E, np.cos(np.pi * tod))]
    return np.stack(cols, 1).astype(np.float32)

def active_edges(info):
    # tronçons empruntés au moins une fois pendant la simulation (les autres restent à vide : rien à prédire)
    return np.nonzero(np.array(info.hist["dens"]).max(0) > 0)[0]

def ann_dataset(info, max_rows=40_000, seed=0):
    # exemples (tronçon actif, instant) tirés au hasard : au plus `max_rows` par simulation
    rng = np.random.default_rng(seed)
    act = active_edges(info); ks = range(1, len(info.times) - K)
    frac = min(1.0, max_rows / max(1, len(act) * len(ks)))
    X, Y = [], []
    for k in ks:
        sel = act[rng.random(len(act)) < frac]
        X.append(ann_features(info.hist, info.times, k)[sel])
        base = np.log(info.hist["tt"][k][sel])
        Y.append(np.stack([np.log(info.hist["tt"][k + h][sel]) - base for h in range(1, K + 1)], 1))
    return np.concatenate(X), np.concatenate(Y).astype(np.float32)


class TrafficANN(nn.Module):
    def __init__(self, n_in, n_out=K, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Dropout(0.1),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(0.1), nn.Linear(hidden, n_out))
    def forward(self, x):
        return self.net(x)


class Predictor:
    def __init__(self, model, mu, sd):
        self.model, self.mu, self.sd = model.eval(), mu, sd

    @torch.no_grad()
    def predict_seconds(self, info, k):
        X = (ann_features(info.hist, info.times, k) - self.mu) / self.sd
        out = self.model(torch.from_numpy(X)).numpy()
        ratio = np.clip(np.exp(np.log(info.hist["tt"][k])[:, None] + out), 1.0, 40.0)
        return ratio * city.e_ff[:, None]
""")

code(r"""
val_info = data_runs[-2]
tr = [ann_dataset(inf, seed=i) for i, inf in enumerate(data_runs) if inf is not val_info]
Xtr = np.concatenate([a for a, _ in tr]); Ytr = np.concatenate([b for _, b in tr])
Xva, Yva = ann_dataset(val_info)
print("Exemples d'entraînement :", Xtr.shape, "| validation :", Xva.shape)
""")

code(r"""
mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6

def tt_weight(X):
    # temps de parcours actuel (s) = exp(log ratio) × longueur / vitesse libre — colonnes 0, 22 (len/250), 21 (vf/20)
    w = np.exp(X[:, 0]) * X[:, 22] * 250 / (X[:, 21] * 20)
    return torch.from_numpy((w / w.mean()).astype(np.float32))

def wl1(pred, y, w):
    return ((pred - y).abs().mean(1) * w).mean()

ann = TrafficANN(Xtr.shape[1])
opt = torch.optim.Adam(ann.parameters(), lr=1e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, int(CFG["ann_epochs"] * 0.7)), gamma=0.3)
Xt, Yt, Wt = torch.from_numpy((Xtr - mu) / sd), torch.from_numpy(Ytr), tt_weight(Xtr)
Xv, Yv, Wv = torch.from_numpy((Xva - mu) / sd), torch.from_numpy(Yva), tt_weight(Xva)
persist_loss = wl1(torch.zeros_like(Yv), Yv, Wv).item()     # persistance = « variation nulle »
hist_loss = []
for ep in range(CFG["ann_epochs"]):
    ann.train(); perm = torch.randperm(len(Xt)); tl = []
    for s in range(0, len(Xt), 512):
        b = perm[s:s + 512]
        loss = wl1(ann(Xt[b]), Yt[b], Wt[b])
        opt.zero_grad(); loss.backward(); opt.step(); tl.append(loss.item())
    sched.step(); ann.eval()
    with torch.no_grad():
        vl = wl1(ann(Xv), Yv, Wv).item()
    hist_loss.append((np.mean(tl), vl))
    if ep % 5 == 0 or ep == CFG["ann_epochs"] - 1:
        print(f"époque {ep + 1:3d}  perte train {np.mean(tl):.5f}  validation {vl:.5f}  (persistance {persist_loss:.5f})")
predictor = Predictor(ann, mu, sd)
""")

code(r"""
# Évaluation : erreur absolue moyenne (secondes) par horizon, ANN vs persistance (« le trafic ne change pas »),
# sur les tronçons empruntés de la simulation de validation
info = val_info
act = active_edges(info)
err_a, err_p, n = np.zeros(K), np.zeros(K), 0
for k in range(1, len(info.times) - K):
    pred = predictor.predict_seconds(info, k)[act]; now = info.hist["tt"][k][act] * city.e_ff[act]
    for h in range(K):
        true = info.hist["tt"][k + h + 1][act] * city.e_ff[act]
        err_a[h] += np.abs(pred[:, h] - true).sum(); err_p[h] += np.abs(now - true).sum()
    n += len(act)
err_a /= n; err_p /= n
ann_eval = pd.DataFrame({"horizon (s)": [30 * (h + 1) for h in range(K)], "MAE ANN (s)": err_a.round(3),
                         "MAE persistance (s)": err_p.round(3),
                         "gain ANN": [f"{100 * (1 - a / p):+.1f} %" for a, p in zip(err_a, err_p)]})
display(ann_eval)

tt = np.array(info.hist["tt"]); e = int(np.argmax(tt.max(0))); h = 3
ts = [info.times[k] + 30 * h for k in range(1, len(info.times) - h)]
ann_sample = {"edge": city.eids[e], "horizon_s": 30 * h, "t": [float(x) for x in ts],
              "real": [float(tt[k + h, e] * city.e_ff[e]) for k in range(1, len(info.times) - h)],
              "ann": [float(predictor.predict_seconds(info, k)[e, h - 1]) for k in range(1, len(info.times) - h)],
              "persistence": [float(tt[k, e] * city.e_ff[e]) for k in range(1, len(info.times) - h)]}
fig, axs = plt.subplots(1, 3, figsize=(16, 3.8))
axs[0].plot([a for a, _ in hist_loss], label="train"); axs[0].plot([b for _, b in hist_loss], label="validation")
axs[0].axhline(persist_loss, ls="--", c="gray", label="persistance")
axs[0].set_title("Courbes d'apprentissage (L1 pondérée)"); axs[0].legend()
x = np.arange(K); axs[1].bar(x - 0.2, err_a, 0.4, label="ANN"); axs[1].bar(x + 0.2, err_p, 0.4, label="persistance", color="gray")
axs[1].set_xticks(x, [f"+{30 * (i + 1)}s" for i in x]); axs[1].set_title("MAE par horizon (s)"); axs[1].legend()
axs[2].plot(np.array(ts) / 60, ann_sample["real"], "k", label="réel")
axs[2].plot(np.array(ts) / 60, ann_sample["ann"], label="ANN (+90 s)")
axs[2].plot(np.array(ts) / 60, ann_sample["persistence"], "--", c="gray", label="persistance")
axs[2].set_title(f"Tronçon le plus chargé ({city.e_name[e] or city.eids[e]})"); axs[2].set_xlabel("minute"); axs[2].legend()
plt.tight_layout(); plt.show()
""")

# =============================================================================
md(r"""
## 6. Modèle 2 — Reinforcement Learning multi-agent (Deep Q-Network partagé)

* **Agents** : chaque voiture connectée. Tous partagent le même réseau Q (*parameter sharing*) : ce qu'un agent apprend
  profite à tous, et le modèle s'applique à n'importe quel couple départ / destination.
* **Action** : à l'approche d'un carrefour où il y a un choix, le prochain tronçon `a` parmi les sorties possibles
  (sur les tronçons sans choix la voiture suit simplement la rue ; une transition dure jusqu'au choix suivant).
* **État-action** (9 features) : temps de parcours **prédit par l'ANN** sur `a` et sa **tendance** (bouchon qui arrive),
  temps actuel, coût restant jusqu'à la destination (prédit / actuel / à vide), densité actuelle, artère ou non, et
  **charge planifiée** de `a` = nombre d'autres agents qui ont déjà prévu de l'emprunter.
* **Coût (récompense négative)** : `temps passé sur a  +  λ × externalité marginale` où l'externalité = ralentissement
  causé aux véhicules déjà présents (dérivée du temps de parcours de Greenshields). Les agents visent ainsi l'**optimum du
  système** au lieu de l'équilibre égoïste où tout le monde se rue sur le même accès.
* **Algorithme** : Double DQN, *replay buffer*, réseau cible, exploration ε-greedy décroissante.
* **Q résiduel** : `Q(s, a) = a priori + correction apprise`, avec
  `a priori = temps prédit sur a × (1 + β · charge planifiée par les autres agents / capacité) + coût restant prédit`.
  Sans le terme β c'est exactement le score de la politique « ANN seul » ; avec lui, l'agent tient compte des
  **intentions des autres agents** (sinon tous les véhicules connectés, qui voient les mêmes prédictions, se ruent sur le
  même accès). La dernière couche du réseau est initialisée à 0 : l'agent part de cet a priori et le DQN n'apprend que
  la **correction** (externalité, densité, tendance…).
  Épisode 0 = démonstrations de la politique « ANN seul » (*warm start*), puis apprentissage par essais-erreurs ;
  on garde le meilleur réseau sur deux scénarios de validation (graines différentes du test) — l'a priori non entraîné
  est lui-même candidat, si bien que l'apprentissage ne peut pas dégrader la politique en validation.
""")

lib(r"""
F = 9
M = city.max_choices      # nombre maximal de sorties possibles à la fin d'un tronçon

BETA_LOAD = 1.0          # poids de la charge planifiée par les autres agents dans l'a priori de Q

class QNet(nn.Module):
    # Q(s, a) =  a priori : temps prédit (ANN) sur a × (1 + β · charge planifiée par les AUTRES agents / capacité)
    #                       + coût restant prédit (Dijkstra sur les prédictions ANN)          [en centaines de s]
    #          + correction apprise par le DQN (dernière couche initialisée à 0 : l'agent part de cet a priori et
    #            n'apprend que ce qui l'améliore — externalité, densité, tendance…)
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(F, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
    def prior(self, x):
        return 0.6 * x[..., 0] * (1 + BETA_LOAD * x[..., 4]) + 3.0 * x[..., 1]   # (pred[a]·60·(1+β·plan) + reste·300) / 100
    def forward(self, x):
        return self.prior(x) + self.net(x).squeeze(-1)


class Replay:
    def __init__(self, cap=100_000):
        self.cap, self.i, self.n = cap, 0, 0
        self.phi = np.zeros((cap, F), np.float32); self.c = np.zeros(cap, np.float32)
        self.nphi = np.zeros((cap, M, F), np.float32); self.mask = np.zeros((cap, M), bool)
        self.done = np.zeros(cap, bool)

    def push(self, phi, c, nphi, done):
        i = self.i
        self.phi[i], self.c[i], self.done[i] = phi, c, done
        self.mask[i] = False
        if nphi is not None:
            self.nphi[i, :len(nphi)] = nphi; self.mask[i, :len(nphi)] = True
        self.i = (i + 1) % self.cap; self.n = min(self.n + 1, self.cap)

    def sample(self, B):
        j = np.random.randint(0, self.n, B)
        return self.phi[j], self.c[j], self.nphi[j], self.mask[j], self.done[j]


class RLPolicy:
    def __init__(self, q, learn=False, eps=0.0, lam=CFG["lam"], behavior=None, buffer=None):
        self.q, self.learn, self.eps, self.lam, self.behavior = q, learn, eps, lam, behavior
        self.buffer = buffer
        self.vs = {}

    def features(self, sim, cands, de):
        info = sim.info
        dp, _ = info.ctg("pred", de); df, _ = info.ctg("ff", de); dn, _ = info.ctg("now", de)
        c = np.array(cands)
        X = np.empty((len(c), F), np.float32)
        X[:, 0] = info.pred[c, 0] / 60
        X[:, 1] = dp[c] / 300
        X[:, 2] = df[c] / 300
        X[:, 3] = sim.cnt[c] / city.e_cap[c]
        X[:, 4] = info.planned[c] / city.e_cap[c]
        X[:, 5] = (info.pred[c, -1] - info.tt_now[c]) / 60
        X[:, 6] = info.tt_now[c] / 60
        X[:, 7] = city.e_arterial[c]
        X[:, 8] = dn[c] / 300
        return X

    @staticmethod
    def externality(sim, a):
        n, C = sim.cnt[a], city.e_cap[a]; r = min(n / C, 0.92)
        return float(min(n * city.e_len[a] / (city.e_vf[a] * C * (1 - r) ** 2), 120.0))

    def enter(self, sim, v, e, t):
        st = self.vs.setdefault(v, {"phi": None, "X": None, "plan": ()})
        if self.learn and st["phi"] is not None and st["X"] is not None:
            self.buffer.push(st["phi"], (t - st["t"] + self.lam * st["ext"]) / 100.0, st["X"], False)
        # transition valide si la voiture a bien suivi le choix précédent (e est sur l'itinéraire prévu)
        phi = st["X"][st["idx"]] if (st["X"] is not None and e in st["plan"]) else None
        st.update(phi=phi, t=t, ext=self.externality(sim, e), X=None, plan=())
        de = sim.dest_edge[v]
        if e == de:
            sim.info.set_plan(v, None)
            return None
        cands = candidates(e)
        X = self.features(sim, cands, de)
        if self.behavior is not None:
            idx = int(np.argmin(self.behavior.scores(sim, e, cands, de)))
        elif self.eps > 0 and random.random() < self.eps:
            idx = random.randrange(len(cands))
        else:
            with torch.no_grad():
                idx = int(torch.argmin(self.q(torch.from_numpy(X))))
        a = cands[idx]
        route = complete_route(e, a, de, "pred", sim.info)
        st.update(X=X, idx=idx, plan=set(route[1:]))
        sim.info.set_plan(v, route[1:4])          # intention partagée : prochains tronçons
        return route

    def arrive(self, sim, v, t):
        st = self.vs.pop(v, None)
        sim.info.set_plan(v, None)
        if self.learn and st is not None and st["phi"] is not None:
            self.buffer.push(st["phi"], (t - st["t"] + self.lam * st["ext"]) / 100.0, None, True)


def dqn_update(q, q_target, opt, buffer, B=128):
    phi, c, nphi, mask, done = map(torch.from_numpy, buffer.sample(B))
    with torch.no_grad():
        qn = q(nphi.view(-1, F)).view(B, M).masked_fill(~mask, float("inf"))
        a_star = qn.argmin(1, keepdim=True)
        q_next = q_target(nphi.view(-1, F)).view(B, M).gather(1, a_star).squeeze(1)
        y = c + torch.where(done, torch.zeros_like(q_next), q_next)
    loss = nn.functional.smooth_l1_loss(q(phi), y)
    opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(q.parameters(), 5.0); opt.step()
    return loss.item()


class TrainingRLPolicy(RLPolicy):
    # Ajoute l'apprentissage en ligne pendant la simulation (une mise à jour de gradient toutes les 2 décisions).
    def __init__(self, q, q_target, opt, **kw):
        super().__init__(q, learn=True, **kw)
        self.q_target, self.opt, self.updates, self.losses, self._calls = q_target, opt, 0, [], 0

    def enter(self, sim, v, e, t):
        r = super().enter(sim, v, e, t)
        self._calls += 1
        if self.buffer.n >= 1500 and self._calls % 2 == 0:
            self.losses.append(dqn_update(self.q, self.q_target, self.opt, self.buffer))
            self.updates += 1
            if self.updates % 250 == 0:
                self.q_target.load_state_dict(self.q.state_dict())
        return r
""")

code(r"""
q = QNet(); q_target = QNet(); q_target.load_state_dict(q.state_dict())
opt_q = torch.optim.Adam(q.parameters(), lr=5e-4)
buffer = Replay()
VAL_SEEDS, VAL_SCALE = (777, 778), CFG["test_scale"]

def validate(qnet):
    # deux scénarios de validation (graines ≠ test) : la moyenne réduit le bruit de la sélection du meilleur réseau
    qnet.eval()
    ms = [SumoRun(make_trips(VAL_SCALE, seed=s), RLPolicy(qnet), predictor, tag="rlval").run().metrics() for s in VAL_SEEDS]
    qnet.train()
    return {"mean_tt": float(np.mean([m["mean_tt"] for m in ms])), "unfinished": float(np.mean([m["unfinished"] for m in ms]))}

# référence : le réseau non entraîné = a priori seul (ANN + intentions des autres agents)
val0 = validate(q)
best_score, best_state = val0["mean_tt"] + 0.5 * val0["unfinished"], {k: v.clone() for k, v in q.state_dict().items()}
best_ep = -1
print(f"a priori seul (Q non entraîné) : validation {val0['mean_tt']:.1f} s")
rl_log = []
rng = np.random.default_rng(1)
for ep in range(CFG["rl_episodes"] + 1):
    t0 = time.time()
    beh = ShortestPolicy("pred") if ep == 0 else None
    eps = 0.0 if ep == 0 else max(0.02, 0.25 * (1 - (ep - 1) / max(1, CFG["rl_episodes"] - 1)))
    agent = TrainingRLPolicy(q, q_target, opt_q, eps=eps, behavior=beh, buffer=buffer)
    sc = float(rng.uniform(1.0, 1.5))
    tr_run = SumoRun(make_trips(sc, seed=2000 + ep, penetration=float(rng.uniform(0.6, 1.0))), agent, predictor,
                     incidents=random_incidents(rng, int(rng.integers(0, 3))), seed=ep, tag="rltrain").run()
    val = validate(q)
    score = val["mean_tt"] + 0.5 * val["unfinished"]
    if score < best_score:
        best_score, best_state, best_ep = score, {k: v.clone() for k, v in q.state_dict().items()}, ep
    rl_log.append({"épisode": ep, "ε": round(eps, 3), "demande": round(sc, 2),
                   "train: temps agents (s)": round(tr_run.metrics()["ctrl_mean_tt"], 1),
                   "validation: temps moyen (s)": round(val["mean_tt"], 1),
                   "perte": round(float(np.mean(agent.losses[-300:])), 4) if agent.losses else None,
                   "durée (s)": round(time.time() - t0)})
    print(rl_log[-1])
q.load_state_dict(best_state)
q.eval()
print("réseau retenu :", "a priori seul (aucun épisode ne l'a amélioré en validation)" if best_ep < 0 else f"épisode {best_ep}")
log_df = pd.DataFrame(rl_log)
plt.figure(figsize=(7, 3)); plt.plot(log_df["épisode"], log_df["validation: temps moyen (s)"], "o-", label="validation")
plt.axhline(val0["mean_tt"], ls=":", c="gray", label="a priori seul (non entraîné)")
plt.plot(log_df["épisode"], log_df["train: temps agents (s)"], "s--", alpha=.6, label="épisode d'entraînement")
plt.xlabel("épisode"); plt.ylabel("temps de trajet moyen (s)"); plt.title("Apprentissage RL"); plt.legend(); plt.show()
""")

# =============================================================================
md(r"""
## 7. Comparaison des 4 méthodes sur le même scénario de test

Exactement les mêmes trajets (mêmes origines, destinations et heures de départ, graine fixe) ; seule change la manière
dont les véhicules connectés choisissent leur itinéraire.
""")

lib(r"""
LABELS = {"static": "Statique (Dijkstra à vide)", "reactive": "Réactif (trafic actuel, ~Google Maps)",
          "ann": "ANN prédictif seul", "rl": "ANN + RL multi-agent"}
COLORS = {"static": "#94a3b8", "reactive": "#f59e0b", "ann": "#3b82f6", "rl": "#10b981"}

def make_policy(method):
    # politique de guidage des véhicules connectés + prédicteur utilisé par le service d'information
    pol = {"static": None, "reactive": ShortestPolicy("now"), "ann": ShortestPolicy("pred"), "rl": RLPolicy(q)}[method]
    return pol, (predictor if method in ("ann", "rl") else None)

def run_method(method, scale=CFG["test_scale"], seed=42, incidents=(), penetration=CFG["penetration"]):
    pol, pred = make_policy(method)
    trips = make_trips(scale, seed=seed, penetration=penetration)
    return SumoRun(trips, pol, pred, incidents=incidents, seed=seed, tag=f"cmp_{method}").run()

def gate_shares(sim):
    # part (%) des véhicules entrés dans le pôle ESPRIT / Technopole par chacun des 3 accès
    cnt = sim.gate_counts(); tot = sum(cnt.values()) or 1
    return {n: 100 * c / tot for n, c in cnt.items()}

def key_access_edge():
    # tronçon d'accès au pôle le plus emprunté par les itinéraires « à vide » (celui de tous les GPS statiques)
    ffi, cnt = TrafficInfo(), Counter()
    for _, fe, te, _ in make_trips(1.0, seed=0):
        cnt.update(x for x in greedy_path(fe, te, "ff", ffi) if city.e_gate[x] >= 0)
    return int(max(cnt, key=cnt.get))
""")

code(r"""
runs = {}
for m in LABELS:
    t0 = time.time(); runs[m] = run_method(m)
    print(f"{LABELS[m]:<40} {runs[m].metrics()['mean_tt']:7.1f} s  ({time.time() - t0:.0f} s de calcul)")

res = pd.DataFrame({LABELS[m]: r.metrics() for m, r in runs.items()}).T
cols = ["mean_tt", "median_tt", "p95_tt", "ctrl_mean_tt", "bg_mean_tt", "veh_hours", "teleports", "unfinished", "gini_load", "mean_speed_ratio"]
display(res[cols].round(2))
rl_tt = runs["rl"].metrics()["mean_tt"]
for m in ("static", "reactive", "ann"):
    g = 100 * (1 - rl_tt / runs[m].metrics()["mean_tt"])
    print(f"ANN+RL vs {LABELS[m]:<40}: temps de trajet moyen {'réduit' if g >= 0 else 'augmenté'} de {abs(g):.1f} %")
""")

code(r"""
# Une seule graine ne suffit pas : le trafic est chaotique (un petit changement de choix peut créer ou éviter un
# blocage). On répète la comparaison sur 2 autres graines (autres trajets, même demande) et on regarde la moyenne.
SEEDS = (42, 43, 44)
seed_tt = {m: [runs[m].metrics()["mean_tt"]] for m in LABELS}
for sd_ in SEEDS[1:]:
    for m in LABELS:
        seed_tt[m].append(run_method(m, seed=sd_).metrics()["mean_tt"])
multi = pd.DataFrame({LABELS[m]: {**{f"graine {s_}": round(v, 1) for s_, v in zip(SEEDS, seed_tt[m])},
                                  "moyenne": round(float(np.mean(seed_tt[m])), 1)} for m in LABELS}).T
display(multi)
""")

code(r"""
fig, axs = plt.subplots(1, 3, figsize=(17, 4))
ms = list(LABELS)
axs[0].bar(range(4), [runs[m].metrics()["mean_tt"] for m in ms], color=[COLORS[m] for m in ms])
axs[0].set_xticks(range(4), ["Statique", "Réactif", "ANN seul", "ANN+RL"]); axs[0].set_ylabel("s")
axs[0].set_title("Temps de trajet moyen")
for m in ms:
    s = runs[m].series
    axs[1].plot(np.array(s["t"]) / 60, s["active"], color=COLORS[m], label=LABELS[m])
    axs[2].plot(np.array(s["t"]) / 60, s["speed"], color=COLORS[m], label=LABELS[m])
axs[1].set_title("Véhicules sur le réseau"); axs[1].set_xlabel("minute"); axs[1].legend(fontsize=8)
axs[2].set_title("Vitesse moyenne / vitesse libre"); axs[2].set_xlabel("minute"); axs[2].set_ylim(0, 1.05)
plt.tight_layout(); plt.show()
""")

# =============================================================================
md(r"""
## 8. Les véhicules sont-ils mieux répartis ?

Occupation cumulée (véhicules × secondes) de chaque tronçon, et part des véhicules entrés dans le pôle ESPRIT /
Technopole par chacun de ses 3 accès. Un GPS statique envoie presque tout le monde par l'accès le plus court à vide
(le rond-point de l'avenue) et y crée un bouchon qui remonte dans le quartier. Les méthodes dynamiques reportent une
partie du flux sur les autres accès ; l'agent RL ne cherche pas la répartition la plus *uniforme* mais celle qui
minimise le temps total.
""")

code(r"""
fig, axs = plt.subplots(1, 4, figsize=(18, 5.5))
vmax = max(r.edge_vehtime.max() for r in runs.values())
for ax, m in zip(axs, ms):
    plot_city(ax, runs[m].edge_vehtime, vmax=vmax, title=f"{LABELS[m]}\n(occupation cumulée)")
plt.tight_layout(); plt.show()

bridge_cols = {LABELS[m]: gate_shares(runs[m]) for m in ms}
bdf = pd.DataFrame(bridge_cols).T.round(1)
bdf.plot.barh(stacked=True, figsize=(9, 3), color=["#f59e0b", "#ef4444", "#3b82f6"])
plt.xlabel("% des véhicules entrés dans le pôle"); plt.title("Répartition du trafic entre les accès au pôle ESPRIT"); plt.legend(loc="lower right"); plt.show()
display(bdf)
""")

md(r"""
### Robustesse : différents niveaux de demande, et un accident sur l'accès le plus emprunté

Le modèle RL n'a jamais vu ces scénarios précis (graines différentes).
""")

code(r"""
scen = [("demande ×1.0", 1.0, ()), ("demande ×1.3", 1.3, ()), ("demande ×1.5", 1.5, ())]
central = key_access_edge()
scen.append((f"×1.2 + accident {city.gate_names[city.e_gate[central]]}", 1.2, [(central, 900.0, 900.0)]))
if QUICK:
    scen = scen[1:2] + scen[3:]
rows = []
for name, sc, inc in scen:
    row = {"scénario": name}
    for m in ms:
        row[LABELS[m]] = round(run_method(m, sc, seed=99, incidents=inc).metrics()["mean_tt"], 1)
    rows.append(row); print(row)
rob = pd.DataFrame(rows).set_index("scénario")
display(rob)
rob.plot.bar(figsize=(10, 3.5), color=[COLORS[m] for m in ms], rot=0); plt.ylabel("temps moyen (s)"); plt.show()
""")

md(r"""
## 9. Le modèle comme service GPS

En plus de guider les véhicules dans la simulation, les modèles répondent à une requête « itinéraire de A vers B »,
comme un GPS. `SumoRun` expose une API **pas-à-pas** (`start()` / `step()` / `add_incident()` / `close()`) : on peut
arrêter la simulation à n'importe quel instant et interroger chaque méthode sur l'état courant du trafic.
C'est exactement ce que fait l'application web : elle exécute ces cellules (tag `neuroroute-lib`) et diffuse la
simulation en direct dans le navigateur.
""")

lib(r"""
def plan_route(sim, a_node, b_node, method):
    # Itinéraire de l'intersection a_node à b_node selon `method`, sur l'état courant du trafic de `sim`
    # (sim.info = service d'information trafic, sim.cnt = véhicules par tronçon).
    info = sim.info
    mode = {"static": "ff", "reactive": "now", "ann": "pred", "rl": "pred"}[method]
    cost = info.cost(mode)
    best = None
    for de in city.in_edges[b_node]:
        rem, _ = info.ctg(mode, de)
        for oe in city.out_edges[a_node]:
            c = cost[oe] + rem[oe]
            if np.isfinite(c) and (best is None or c < best[0]):
                best = (c, oe, de)
    if best is None:
        return None
    _, oe, de = best
    if method == "rl":
        # l'agent RL choisit lui-même chaque tronçon avec son réseau Q (prédictions ANN + charge planifiée)
        pol = RLPolicy(q)
        with torch.no_grad():
            cands = list(city.out_edges[a_node])
            e = cands[int(torch.argmin(q(torch.from_numpy(pol.features(sim, cands, de)))))]
            path = [e]
            while e != de and len(path) < 600:
                cands = candidates(e)
                e = cands[int(torch.argmin(q(torch.from_numpy(pol.features(sim, cands, de)))))]
                path.append(e)
        if path[-1] != de:
            path = [oe] + greedy_path(oe, de, "pred", info)
    else:
        path = [oe] + greedy_path(oe, de, mode, info)
    path = [int(x) for x in path]
    gates = [city.gate_names[city.e_gate[e]] for e in path if city.e_gate[e] >= 0]
    return {"method": method, "edges": path, "length_m": float(city.e_len[path].sum()),
            "eta_pred_s": float(info.cost("pred")[path].sum()), "eta_now_s": float(info.tt_now[path].sum()),
            "freeflow_s": float(city.e_ff[path].sum()), "gate": gates[0] if gates else None}


def json_safe(o):
    # numpy / NaN -> types JSON (pour le manifeste et l'API web)
    if isinstance(o, dict):
        return {str(k): json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [json_safe(v) for v in o]
    if isinstance(o, np.ndarray):
        return json_safe(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else float(o)
    return o


def save_bundle(folder, ann, mu, sd, q, manifest):
    # bundle = poids ANN + normalisation, poids DQN, manifeste (config + résultats) ; chargé par l'application web
    os.makedirs(folder, exist_ok=True)
    torch.save({"model": ann.state_dict(), "mu": torch.from_numpy(np.asarray(mu, np.float32)),
                "sd": torch.from_numpy(np.asarray(sd, np.float32)), "n_in": int(len(mu)),
                "hidden": int(ann.net[0].out_features), "K": int(K)}, f"{folder}/traffic_ann.pt")
    torch.save({"model": q.state_dict(), "F": int(F)}, f"{folder}/dqn_routing.pt")
    with open(f"{folder}/manifest.json", "w", encoding="utf-8") as f:
        json.dump(json_safe(manifest), f, ensure_ascii=False, indent=1)


def load_bundle(folder):
    # weights_only=True : aucun code arbitraire n'est exécuté au chargement (bundle importé depuis Colab)
    a = torch.load(f"{folder}/traffic_ann.pt", map_location="cpu", weights_only=True)
    model = TrafficANN(a["n_in"], a["K"], a["hidden"]); model.load_state_dict(a["model"])
    pred = Predictor(model, a["mu"].numpy(), a["sd"].numpy())
    d = torch.load(f"{folder}/dqn_routing.pt", map_location="cpu", weights_only=True)
    qn = QNet(); qn.load_state_dict(d["model"]); qn.eval()
    with open(f"{folder}/manifest.json", encoding="utf-8") as f:
        manifest = json.load(f)
    return pred, qn, manifest
""")

code(r"""
# Démo : on arrête la simulation (pilotée par l'ANN + RL) au cœur de l'heure de pointe et on demande un itinéraire
sim = SumoRun(make_trips(CFG["test_scale"], seed=5), RLPolicy(q), predictor, tag="gps_demo").start()
try:
    while sim.t < 1500 and sim.step():
        pass
    A, B = city.nearest_node(10.1745, 36.9045), city.nearest_node(*ESPRIT)
    plans = {m: plan_route(sim, A, B, m) for m in LABELS}
finally:
    sim.close()
display(pd.DataFrame({LABELS[m]: {"accès": p["gate"], "longueur (m)": round(p["length_m"]),
                                  "temps prévu ANN (s)": round(p["eta_pred_s"]), "temps actuel (s)": round(p["eta_now_s"])}
                      for m, p in plans.items()}).T)
fig, axs = plt.subplots(1, 4, figsize=(18, 5.5))
for ax, m in zip(axs, LABELS):
    v = np.zeros(city.E); v[plans[m]["edges"]] = 1
    plot_city(ax, v, cmap="Blues", vmax=1, title=LABELS[m])
plt.tight_layout(); plt.show()
""")

md(r"""
## 10. Export du bundle de modèles (consommé par l'application web)

`neuroroute_models/` contient `traffic_ann.pt` (ANN + normalisation), `dqn_routing.pt` (réseau Q) et `manifest.json`
(configuration, courbes d'apprentissage, évaluation, comparaison, robustesse). Sous Colab le zip est proposé au
téléchargement : importez-le dans l'application (onglet **Modèles → Importer un bundle**).
""")

code(r"""
manifest = {
    "format": "neuroroute-bundle", "version": NEUROROUTE_VERSION, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    "quick": QUICK, "sumo_backend": BACKEND, "torch": torch.__version__, "cfg": CFG,
    "city": {"N": city.N, "E": city.E, "signature": city.signature, "area": "Ariana Soghra (OpenStreetMap)"},
    "ann": {"architecture": [int(Xtr.shape[1]), 128, 128, K], "n_train": len(Xtr), "n_val": len(Xva),
            "loss": [{"epoch": i + 1, "train": a, "val": b} for i, (a, b) in enumerate(hist_loss)],
            "persistence_mse": float(persist_loss),   # référence « persistance » dans la même unité que la perte
            "loss_kind": "L1 pondérée (temps de parcours)",
            "mae": [{"horizon": 30 * (h + 1), "ann": err_a[h], "persistence": err_p[h]} for h in range(K)],
            "sample": ann_sample},
    "rl": {"episodes": [{"episode": r["épisode"], "eps": r["ε"], "scale": r["demande"],
                         "train_ctrl_tt": r["train: temps agents (s)"], "val_mean_tt": r["validation: temps moyen (s)"],
                         "loss": r["perte"], "duration_s": r["durée (s)"]} for r in rl_log],
           "lam": CFG["lam"], "features": F, "beta_load": BETA_LOAD, "prior_val_mean_tt": val0["mean_tt"],
           "best_episode": best_ep},
    "multi_seed": {"seeds": list(SEEDS), "mean_tt": {m: [float(x) for x in seed_tt[m]] for m in LABELS}},
    "comparison": {"scale": CFG["test_scale"], "seed": 42, "penetration": CFG["penetration"], "incident": False,
                   "methods": {m: {"label": LABELS[m], "color": COLORS[m], "metrics": runs[m].metrics(),
                                   "series": runs[m].series, "gates": gate_shares(runs[m]),
                                   "edge_vehtime": runs[m].edge_vehtime} for m in ms}},
    "robustness": [{"scenario": r["scénario"], **{m: r[LABELS[m]] for m in ms}} for r in rows],
}
save_bundle("neuroroute_models", ann, mu, sd, q, manifest)
shutil.make_archive("neuroroute_models", "zip", "neuroroute_models")
print(os.listdir("neuroroute_models"), "->", "neuroroute_models.zip")
check = load_bundle("neuroroute_models")          # vérification : le bundle se recharge
print("Bundle rechargé :", type(check[0]).__name__, type(check[1]).__name__)
try:
    from google.colab import files
    files.download("neuroroute_models.zip")
except Exception:
    pass
""")

md(r"""
## Conclusion

* L'**ANN** apprend à anticiper l'évolution du temps de parcours de chaque tronçon (formation et résorption des
  bouchons, propagation amont/aval). Entraîné avec une erreur absolue pondérée, il fait mieux que la persistance
  (« le trafic restera comme maintenant ») dès que l'horizon dépasse ~1 minute ; à +30 s la persistance reste très forte.
* Le guidage dynamique (réactif ou prédictif) supprime l'essentiel du bouchon créé par le GPS statique à l'entrée du
  pôle ESPRIT / Technopole : c'est le gain principal, très net sur toutes les graines.
* Une prédiction plus précise ne suffit pas : si tous les véhicules connectés suivent la même prédiction, ils se
  reportent ensemble sur le même accès. C'est pourquoi l'agent **RL** combine les prédictions de l'ANN avec les
  **intentions des autres agents** (a priori de Q) et une récompense qui compte la gêne imposée aux autres.
* Entre méthodes dynamiques (réactif, ANN seul, ANN + RL) les écarts sont de quelques pour cent et changent de signe
  selon la graine : il faut les lire sur la moyenne de plusieurs scénarios (tableau multi-graines), pas sur un seul.
* En mode `QUICK` (5 épisodes RL) l'apprentissage est court : utilisez `QUICK = False` (plus de données et d'épisodes)
  pour les résultats du rapport.

**Pistes** : graphe de neurones (GNN / LSTM) pour la prédiction, MARL avec communication explicite (QMIX, MAPPO),
demande calibrée sur des comptages réels (origines/destinations des étudiants et salariés du pôle), zone plus large
(autoroute, Ariana centre), visualisation avec `sumo-gui`.
""")


# =============================================================================
def build(path):
    nb = {"cells": [], "metadata": {
        "colab": {"provenance": [], "toc_visible": True},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
    raw = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "ariana_soghra_roads.osm.gz"), "rb").read()
    b64 = base64.b64encode(raw).decode()
    blob = "\n".join(f'    "{b64[i:i + 100]}"' for i in range(0, len(b64), 100))
    for kind, src, is_lib in CELLS:
        src = src.replace("__ROADS_B64__", blob)
        lines = src.split("\n")
        source = [l + "\n" for l in lines[:-1]] + [lines[-1]]
        cell = {"cell_type": kind, "metadata": {"tags": [LIB_TAG]} if is_lib else {}, "source": source}
        if kind == "code":
            cell.update({"execution_count": None, "outputs": []})
        nb["cells"].append(cell)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    print("écrit :", path, f"({len(CELLS)} cellules)")


if __name__ == "__main__":
    build(os.path.join(os.path.dirname(os.path.abspath(__file__)), "SmartRouting_ANN_RL_SUMO.ipynb"))
