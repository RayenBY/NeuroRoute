"""Réseau routier : une ville coupée par une rivière, traversable par 3 ponts.

    rangées 0..3  : quartiers nord (résidentiel)          ~~~ rivière ~~~
    rangées 4..7  : rive sud, avec le centre d'affaires (CBD)

  * Pont central : artère à 2 voies (70 km/h) -> le plus rapide « à vide ».
  * Ponts est/ouest : 1 voie (50 km/h).
  * Quais (rangées 3 et 4), boulevards (rangées 1 et 6) et avenue centrale : 2 voies.

À l'heure de pointe, beaucoup de trajets nord -> centre-ville doivent traverser la rivière.
Un GPS classique envoie tout le monde sur le pont central -> embouteillage. Le système
doit apprendre à répartir les véhicules entre les ponts en anticipant le trafic futur.
"""
from __future__ import annotations

import numpy as np

VEH_LEN = 7.5          # m occupés par véhicule dans un bouchon (densité de saturation)
SAT_FLOW = 0.5         # véh/s/voie : débit de sortie maximal d'un tronçon


class RoadNetwork:
    def __init__(self, rows: int = 8, cols: int = 7, block: float = 250.0, river_gap: float = 200.0,
                 bridges=(1, 3, 5)):
        self.rows, self.cols, self.block = rows, cols, block
        self.river_row = rows // 2 - 1          # rivière entre river_row et river_row + 1
        self.bridges = tuple(bridges)
        xy = []
        for r in range(rows):
            for c in range(cols):
                y = r * block + (river_gap if r > self.river_row else 0.0)
                xy.append((c * block, y))
        self.node_xy = np.array(xy, dtype=float)
        self.N = len(self.node_xy)
        self.river_y = (self.river_row * block + 8, self.river_row * block + block + river_gap - 8)

        mid_c = cols // 2
        art_rows = {1, self.river_row, self.river_row + 1, rows - 2}
        edges = []

        def nid(r, c):
            return r * cols + c

        def add(u, v, arterial):
            lanes = 2 if arterial else 1
            vf = 19.4 if arterial else 13.9         # 70 km/h / 50 km/h
            edges.append((u, v, lanes, vf))
            edges.append((v, u, lanes, vf))

        for r in range(rows):
            for c in range(cols):
                if c + 1 < cols:
                    add(nid(r, c), nid(r, c + 1), r in art_rows)
                if r + 1 < rows:
                    if r == self.river_row and c not in self.bridges:
                        continue                     # pas de pont ici
                    add(nid(r, c), nid(r + 1, c), c == mid_c)

        self.E = len(edges)
        self.e_from = np.array([e[0] for e in edges], dtype=int)
        self.e_to = np.array([e[1] for e in edges], dtype=int)
        self.e_lanes = np.array([e[2] for e in edges], dtype=float)
        self.e_vf = np.array([e[3] for e in edges], dtype=float)
        d = self.node_xy[self.e_to] - self.node_xy[self.e_from]
        self.e_len = np.hypot(d[:, 0], d[:, 1])
        self.e_cap = np.floor(self.e_len * self.e_lanes / VEH_LEN)      # véhicules max (bouchon)
        self.e_qout = SAT_FLOW * self.e_lanes                            # véh/s
        self.e_ff = self.e_len / self.e_vf                               # temps libre (s)
        self.e_arterial = self.e_lanes > 1
        rf = self.e_from // cols
        rt = self.e_to // cols
        self.e_bridge = ((rf == self.river_row) & (rt == self.river_row + 1)) | \
                        ((rt == self.river_row) & (rf == self.river_row + 1))

        self.out_edges = [[] for _ in range(self.N)]
        self.in_edges = [[] for _ in range(self.N)]
        for i in range(self.E):
            self.out_edges[self.e_from[i]].append(i)
            self.in_edges[self.e_to[i]].append(i)
        self.edge_id = {(int(self.e_from[i]), int(self.e_to[i])): i for i in range(self.E)}
        self.reverse = np.array([self.edge_id[(int(self.e_to[i]), int(self.e_from[i]))] for i in range(self.E)])

        # capacité des intersections (véh/s, tous mouvements confondus) : ~ feu tricolore
        self.node_q = np.array([0.55 * sum(self.e_lanes[e] for e in self.in_edges[n]) for n in range(self.N)])

        # voisinage amont/aval (pour les features de l'ANN)
        self.upstream = [[j for j in self.in_edges[self.e_from[i]] if j != self.reverse[i]] for i in range(self.E)]
        self.downstream = [[j for j in self.out_edges[self.e_to[i]] if j != self.reverse[i]] for i in range(self.E)]

        # zones
        self.north_nodes = [nid(r, c) for r in range(self.river_row + 1) for c in range(cols)]
        self.south_nodes = [nid(r, c) for r in range(self.river_row + 1, rows) for c in range(cols)]
        self.cbd_nodes = [nid(r, c) for r in (rows - 3, rows - 2) for c in (mid_c - 1, mid_c, mid_c + 1)]

    # ------------------------------------------------------------------
    def to_json(self):
        return {
            "nodes": [{"id": i, "x": float(x), "y": float(y)} for i, (x, y) in enumerate(self.node_xy)],
            "edges": [{"id": i, "from": int(self.e_from[i]), "to": int(self.e_to[i]),
                       "lanes": int(self.e_lanes[i]), "vf": float(self.e_vf[i]),
                       "len": float(self.e_len[i]), "bridge": bool(self.e_bridge[i])} for i in range(self.E)],
            "width": float(self.node_xy[:, 0].max()), "height": float(self.node_xy[:, 1].max()),
            "cbd": self.cbd_nodes, "river": list(self.river_y),
        }

    def path_nodes(self, edges):
        if not edges:
            return []
        return [int(self.e_from[edges[0]])] + [int(self.e_to[e]) for e in edges]
