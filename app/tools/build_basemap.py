"""Fond de carte d'Ariana Soghra pour l'application : bâtiments (3D), rues, espaces verts, campus.

    python app/tools/build_basemap.py

Entrée : tools/osm_cache/ariana.osm.json (Overpass, © OpenStreetMap contributors, ODbL)
Sortie : server/geo/basemap.geojson

Le réseau simulé n'est PAS tracé ici : il vient du notebook (rues réelles importées dans SUMO, voir
notebook/make_roads_data.py) et sa géométrie est envoyée par le serveur (/api/network).
"""
from __future__ import annotations

import json
from pathlib import Path

APP = Path(__file__).resolve().parent.parent
OSM = APP / "tools" / "osm_cache" / "ariana.osm.json"
OUT = APP / "server" / "geo"
DRIVABLE = {"trunk", "primary", "secondary", "tertiary", "unclassified", "residential", "living_street", "service",
            "trunk_link", "primary_link", "secondary_link", "tertiary_link", "road"}


def main():
    d = json.loads(OSM.read_text(encoding="utf-8"))
    nodes = {e["id"]: [e["lon"], e["lat"]] for e in d["elements"] if e["type"] == "node" and "lat" in e}
    feats = []
    for w in (e for e in d["elements"] if e["type"] == "way"):
        t = w.get("tags", {})
        pts = [nodes[n] for n in w["nodes"] if n in nodes]
        if len(pts) < 2:
            continue
        closed = w["nodes"][0] == w["nodes"][-1] and len(pts) >= 4
        if "building" in t and closed:
            lv = t.get("building:levels")
            try:
                h = float(lv) * 3.2 if lv else None
            except ValueError:
                h = None
            if h is None:                          # hauteur plausible, stable par bâtiment
                h = 7 + (w["id"] * 2654435761 % 1000) / 1000 * 14
            if t.get("building") in ("university", "school", "commercial", "office", "industrial"):
                h *= 1.4
            feats.append({"type": "Feature", "properties": {"k": "building", "h": round(h, 1)},
                          "geometry": {"type": "Polygon", "coordinates": [pts]}})
        elif t.get("highway"):
            cls = t["highway"]
            k = "major" if cls.startswith(("tertiary", "secondary", "primary", "trunk")) else \
                "minor" if cls in DRIVABLE else "path"
            feats.append({"type": "Feature", "properties": {"k": "road", "c": k},
                          "geometry": {"type": "LineString", "coordinates": pts}})
        elif closed and (t.get("leisure") in ("park", "garden", "pitch", "playground")
                         or t.get("landuse") in ("grass", "meadow", "forest", "recreation_ground", "farmland", "orchard")
                         or t.get("natural") in ("scrub", "wood", "grassland")):
            feats.append({"type": "Feature", "properties": {"k": "green"}, "geometry": {"type": "Polygon", "coordinates": [pts]}})
        elif closed and t.get("amenity") in ("university", "school", "college"):
            feats.append({"type": "Feature", "properties": {"k": "campus"}, "geometry": {"type": "Polygon", "coordinates": [pts]}})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "basemap.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats},
                                                    separators=(",", ":")), encoding="utf-8")
    print(f"écrit : {OUT / 'basemap.geojson'} ({len(feats)} objets)")


if __name__ == "__main__":
    main()
