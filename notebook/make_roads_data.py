"""Extrait les rues carrossables d'Ariana Soghra (OpenStreetMap) -> data/ariana_soghra_roads.osm.gz.

Source : extraction Overpass mise en cache (app/tools/osm_cache/ariana.osm.json), © contributeurs OpenStreetMap (ODbL).
Les voies sont découpées au bord de la zone (bbox) ; seuls les attributs utiles à SUMO/netconvert sont gardés.
Le fichier produit est embarqué dans le notebook par build_notebook.py (le notebook reste autonome sous Colab).

    python make_roads_data.py
"""
import gzip
import json
from pathlib import Path
from xml.sax.saxutils import quoteattr

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "app" / "tools" / "osm_cache" / "ariana.osm.json"
OUT = HERE / "data" / "ariana_soghra_roads.osm.gz"
BBOX = (36.8890, 10.1700, 36.9110, 10.1990)          # sud, ouest, nord, est
DRIVE = {"trunk", "primary", "secondary", "tertiary", "unclassified", "residential", "living_street",
         "trunk_link", "primary_link", "secondary_link", "tertiary_link"}
KEEP_WAY = ("highway", "name", "name:fr", "oneway", "lanes", "maxspeed", "junction")
KEEP_NODE = ("highway",)                               # traffic_signals, stop, give_way...


def inside(n):
    return BBOX[0] <= n["lat"] <= BBOX[2] and BBOX[1] <= n["lon"] <= BBOX[3]


def main():
    d = json.loads(SRC.read_text(encoding="utf-8"))
    nodes = {e["id"]: e for e in d["elements"] if e["type"] == "node" and "lat" in e}
    ways = [e for e in d["elements"] if e["type"] == "way" and e.get("tags", {}).get("highway") in DRIVE]
    pieces = []                                        # voies découpées au bord de la zone
    for w in sorted(ways, key=lambda w: w["id"]):
        run = []
        for nid in w["nodes"] + [None]:
            if nid is not None and nid in nodes and inside(nodes[nid]):
                run.append(nid)
                continue
            if len(run) >= 2:
                pieces.append((w, run))
            run = []
    used = sorted({n for _, r in pieces for n in r})
    lines = ['<?xml version="1.0" encoding="UTF-8"?>',
             '<osm version="0.6" generator="neuroroute">',
             f'<bounds minlat="{BBOX[0]}" minlon="{BBOX[1]}" maxlat="{BBOX[2]}" maxlon="{BBOX[3]}"/>']
    for nid in used:
        n = nodes[nid]
        tags = {k: v for k, v in n.get("tags", {}).items() if k in KEEP_NODE}
        attrs = f'id="{nid}" lat="{n["lat"]:.7f}" lon="{n["lon"]:.7f}"'
        if tags:
            lines.append(f"<node {attrs}>" + "".join(f"<tag k={quoteattr(k)} v={quoteattr(v)}/>" for k, v in tags.items())
                         + "</node>")
        else:
            lines.append(f"<node {attrs}/>")
    for i, (w, run) in enumerate(pieces):
        tags = {k: v for k, v in w["tags"].items() if k in KEEP_WAY}
        # identifiant stable : id OSM * 10 + numéro du morceau
        k = sum(1 for ww, _ in pieces[:i] if ww is w)
        lines.append(f'<way id="{w["id"] * 10 + k}">' + "".join(f'<nd ref="{n}"/>' for n in run)
                     + "".join(f"<tag k={quoteattr(k2)} v={quoteattr(v)}/>" for k2, v in tags.items()) + "</way>")
    lines.append("</osm>")
    OUT.parent.mkdir(exist_ok=True)
    raw = ("\n".join(lines) + "\n").encode("utf-8")
    OUT.write_bytes(gzip.compress(raw, 9, mtime=0))
    print(f"{len(pieces)} voies, {len(used)} nœuds -> {OUT} ({len(raw) // 1024} Ko, gzip {OUT.stat().st_size // 1024} Ko)")


if __name__ == "__main__":
    main()
