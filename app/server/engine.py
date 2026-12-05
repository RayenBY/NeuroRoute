"""État du serveur : espace de noms du notebook, bundles de modèles, réseau."""
from __future__ import annotations

import io
import json
import shutil
import threading
import time
import traceback
import zipfile
from pathlib import Path

from .nb_loader import load_namespace
from .paths import ACTIVE_FILE, BUNDLES, RUNTIME

BUNDLE_FILES = ("traffic_ann.pt", "dqn_routing.pt", "manifest.json")
OPTIONAL_FILES = ("executed.ipynb",)
MAX_FILE = 80 * 1024 * 1024


class BundleError(ValueError):
    pass


class Engine:
    def __init__(self):
        self.ns: dict | None = None
        self.status = "loading"
        self.error: str | None = None
        self.bundle_id: str | None = None
        self.manifest: dict | None = None
        self.network: dict | None = None
        self.loaded_at: float | None = None
        self.lock = threading.RLock()

    # ------------------------------------------------------------------ chargement
    def load(self):
        try:
            t0 = time.time()
            self.ns = load_namespace(RUNTIME / "sumo_live")
            self.network = self._network()
            # bundle actif, sinon le plus récent compatible avec le réseau du notebook
            bid = ACTIVE_FILE.read_text().strip() if ACTIVE_FILE.exists() else None
            ids = [b["id"] for b in self.bundles()]
            for cand in ([bid] if bid in ids else []) + [i for i in ids if i != bid]:
                try:
                    self.activate(cand)
                    break
                except BundleError:
                    continue
            self.status = "ready" if self.bundle_id else "no-bundle"
            self.loaded_at = time.time() - t0
        except Exception:
            self.status, self.error = "error", traceback.format_exc()

    def _network(self) -> dict:
        """Réseau du notebook (rues réelles d'Ariana Soghra importées d'OpenStreetMap dans SUMO)."""
        ns = self.ns
        city, np = ns["city"], ns["np"]
        r6 = lambda a: np.round(np.asarray(a, float), 6).tolist()
        edges = []
        for i in range(city.E):
            g = int(city.e_gate[i])
            edges.append({"id": city.eids[i], "from": int(city.e_from[i]), "to": int(city.e_to[i]),
                          "lanes": int(city.e_lanes[i]), "vf": float(city.e_vf[i]), "len": round(float(city.e_len[i]), 1),
                          "ff": round(float(city.e_ff[i]), 2), "cap": float(city.e_cap[i]), "type": city.e_type[i],
                          "arterial": bool(city.e_arterial[i]), "gate": city.gate_names[g] if g >= 0 else None,
                          "reverse": int(city.reverse[i])})
        lo, la = city.ll[:, 0], city.ll[:, 1]
        esprit = ns["ESPRIT"]
        geo = {"source": "OpenStreetMap (rues carrossables, réseau SUMO du notebook)",
               "nodes": r6(city.ll), "edges": [r6(s) for s in city.e_shape],
               "edge_names": [n or None for n in city.e_name], "edge_real_len": [round(float(x), 1) for x in city.e_len],
               "center": [round(float(lo.mean()), 6), round(float(la.mean()), 6)], "bearing": 90.0,
               "bounds": [[float(lo.min()), float(la.min())], [float(lo.max()), float(la.max())]],
               "avenue": [list(p) for p in ns["AVENUE"]],
               "labels": [{"name": "Ariana Soghra", "lon": 10.1800, "lat": 36.9030, "kind": "place"},
                          {"name": "ESPRIT", "lon": esprit[0], "lat": esprit[1], "kind": "school"},
                          {"name": "Technopole El Ghazala", "lon": 10.1935, "lat": 36.8985, "kind": "place"}],
               "mapping": {"zone": "pôle ESPRIT / Technopole El Ghazala", "gates": list(city.gate_names)}}
        xy = city.xy
        return {"nodes": [[round(float(x), 1), round(float(-y), 1)] for x, y in xy],   # mètres, y vers le bas
                "edges": edges, "geo": geo, "tls_nodes": [int(n) for n in city.tls],
                "zone_nodes": [int(n) for n in city.zone_nodes], "gates": {k: v for k, v in city.gates.items()},
                "signature": city.signature, "methods": ns["LABELS"], "colors": ns["COLORS"],
                "cfg": ns["CFG"], "K": int(ns["K"]), "interval": int(ns["CFG"]["interval"]),
                "sumo_backend": ns["BACKEND"], "lib_cells": ns["__lib_cells__"]}

    # ------------------------------------------------------------------ bundles
    def bundles(self) -> list[dict]:
        out = []
        for d in BUNDLES.iterdir():
            mf = d / "manifest.json"
            if not (d.is_dir() and mf.exists()):
                continue
            try:
                m = json.loads(mf.read_text(encoding="utf-8"))
                src = json.loads((d / "source.json").read_text(encoding="utf-8")) if (d / "source.json").exists() else {}
            except ValueError:
                continue
            cmp = m.get("comparison", {}).get("methods", {})
            out.append({"id": d.name, "created": m.get("created"), "quick": m.get("quick"),
                        "version": m.get("version"), "origin": src.get("origin", "inconnu"),
                        "imported": src.get("imported"), "has_notebook": (d / "executed.ipynb").exists(),
                        "mean_tt": {k: v.get("metrics", {}).get("mean_tt") for k, v in cmp.items()},
                        "active": d.name == self.bundle_id})
        out.sort(key=lambda b: b["id"], reverse=True)
        return out

    def bundle_dir(self, bid: str) -> Path:
        d = (BUNDLES / bid).resolve()
        if d.parent != BUNDLES.resolve() or not d.is_dir():
            raise BundleError("bundle inconnu")
        return d

    def activate(self, bid: str):
        d = self.bundle_dir(bid)
        ns = self.ns
        with self.lock:
            m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
            if m.get("format") != "neuroroute-bundle" or m.get("version") != ns["NEUROROUTE_VERSION"]:
                raise BundleError(f"format de bundle incompatible (version {m.get('version')}, "
                                  f"attendu {ns['NEUROROUTE_VERSION']})")
            if m.get("city", {}).get("signature") != ns["city"].signature:
                raise BundleError("le bundle a été entraîné sur un autre réseau")
            pred, q, manifest = ns["load_bundle"](str(d))
            ns["predictor"], ns["q"] = pred, q
            self.bundle_id, self.manifest = bid, manifest
            ACTIVE_FILE.write_text(bid)
            self.status = "ready"

    def new_bundle_dir(self, origin: str) -> Path:
        bid = time.strftime("%Y%m%d-%H%M%S")
        d = BUNDLES / bid
        k = 1
        while d.exists():
            k += 1
            d = BUNDLES / f"{bid}-{k}"
        d.mkdir(parents=True)
        (d / "source.json").write_text(json.dumps({"origin": origin, "imported": time.strftime("%Y-%m-%d %H:%M:%S")}),
                                       encoding="utf-8")
        return d

    def import_folder(self, src: Path, origin: str, notebook: Path | None = None) -> str:
        d = self.new_bundle_dir(origin)
        for f in BUNDLE_FILES:
            shutil.copy2(src / f, d / f)
        if notebook and notebook.exists():
            shutil.copy2(notebook, d / "executed.ipynb")
        return self._validate_new(d)

    def import_zip(self, data: bytes, origin: str = "import (zip Colab)") -> str:
        """Importe neuroroute_models.zip. Seuls les fichiers attendus sont lus (jamais extraits par leur nom)."""
        try:
            zf = zipfile.ZipFile(io.BytesIO(data))
        except zipfile.BadZipFile:
            raise BundleError("le fichier n'est pas une archive zip valide")
        found: dict[str, zipfile.ZipInfo] = {}
        for info in zf.infolist():
            parts = [p for p in info.filename.replace("\\", "/").split("/") if p]
            if not parts or info.is_dir() or len(parts) > 2 or ".." in parts:
                continue
            name = parts[-1]
            if name in BUNDLE_FILES + OPTIONAL_FILES:
                if info.file_size > MAX_FILE:
                    raise BundleError(f"{name} est trop volumineux")
                found[name] = info
        missing = [f for f in BUNDLE_FILES if f not in found]
        if missing:
            raise BundleError("fichiers manquants dans le zip : " + ", ".join(missing))
        d = self.new_bundle_dir(origin)
        for name, info in found.items():
            (d / name).write_bytes(zf.read(info))
        return self._validate_new(d)

    def _validate_new(self, d: Path) -> str:
        try:
            m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
            if m.get("format") != "neuroroute-bundle":
                raise BundleError("manifest.json n'est pas un manifeste NeuroRoute")
            self.ns["load_bundle"](str(d))        # vérifie que les poids se chargent (weights_only)
        except BundleError:
            shutil.rmtree(d, ignore_errors=True)
            raise
        except Exception as exc:
            shutil.rmtree(d, ignore_errors=True)
            raise BundleError(f"bundle invalide : {exc}")
        return d.name

    def delete_bundle(self, bid: str):
        if bid == self.bundle_id:
            raise BundleError("impossible de supprimer le bundle actif")
        shutil.rmtree(self.bundle_dir(bid))

    def status_dict(self) -> dict:
        b = next((x for x in self.bundles() if x["active"]), None) if self.ns else None
        return {"status": self.status, "error": self.error, "bundle": b,
                "loaded_in_s": round(self.loaded_at, 1) if self.loaded_at else None,
                "lib_cells": self.ns["__lib_cells__"] if self.ns else [],
                "sumo_backend": self.ns["BACKEND"] if self.ns else None}
