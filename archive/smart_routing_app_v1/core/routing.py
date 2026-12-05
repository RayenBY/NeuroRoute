"""Politiques de choix d'itinéraire « classiques » (méthodes de référence).

  * StaticPolicy      : Dijkstra sur les temps en écoulement libre (GPS sans trafic).
  * ReactivePolicy    : Dijkstra sur le trafic ACTUEL, recalculé à chaque intersection
                        (comportement type Google Maps / Waze).
  * PredictivePolicy  : Dijkstra sur le trafic PRÉDIT par l'ANN (sans RL, sans coordination).
"""
from __future__ import annotations

import numpy as np


def pick(net, node, prev_edge, score_fn):
    """Choisit le tronçon sortant de score minimal en évitant le demi-tour si possible."""
    cands = net.out_edges[node]
    if prev_edge >= 0 and len(cands) > 1:
        rev = net.reverse[prev_edge]
        cands = [e for e in cands if e != rev]
    best, best_s = cands[0], np.inf
    for e in cands:
        s = score_fn(e)
        if s < best_s:
            best, best_s = e, s
    return best


class StaticPolicy:
    name = "static"
    label = "Statique (Dijkstra, sans trafic)"

    def choose(self, sim, v, node, prev):
        dist, _ = sim.info.ctg("ff", sim.dest[v])
        net = sim.net
        return pick(net, node, prev, lambda e: net.e_ff[e] + dist[net.e_to[e]])


class ReactivePolicy:
    name = "reactive"
    label = "Réactif (trafic actuel, type Google Maps)"

    def choose(self, sim, v, node, prev):
        info, net = sim.info, sim.net
        dist, _ = info.ctg("now", sim.dest[v])
        return pick(net, node, prev, lambda e: info.tt_now[e] + dist[net.e_to[e]])


class PredictivePolicy:
    name = "ann"
    label = "ANN prédictif (sans RL)"

    def choose(self, sim, v, node, prev):
        info, net = sim.info, sim.net
        dist, _ = info.ctg("pred", sim.dest[v])
        return pick(net, node, prev, lambda e: info.pred[e, 0] + dist[net.e_to[e]])


def route_preview(info, net, origin, dest, mode, max_len=200):
    """Itinéraire complet + temps estimé selon un mode de coût (pour l'interface)."""
    cost = info.edge_cost(mode)
    _, nxt = info.ctg(mode, dest)
    path, node, total = [], origin, 0.0
    while node != dest and len(path) < max_len:
        e = int(nxt[node])
        if e < 0:
            break
        path.append(e)
        total += float(cost[e])
        node = int(net.e_to[e])
    return path, total
