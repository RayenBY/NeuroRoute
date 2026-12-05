"""API NeuroRoute (FastAPI). Le modèle = le notebook : voir nb_loader.py."""
from __future__ import annotations

import asyncio
import base64
import json
import re
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .engine import BundleError, Engine
from .jobs import Job, JobManager
from .live import LiveSim
from .nb_loader import LIB_TAG, cell_source, read_notebook
from .paths import GEO_DIR, NOTEBOOK, RUNTIME, WEB_DIST

engine = Engine()
live = LiveSim(engine)
jobs = JobManager()
RESULTS = RUNTIME / "results"
RESULTS.mkdir(exist_ok=True)


@asynccontextmanager
async def lifespan(_app):
    threading.Thread(target=engine.load, daemon=True).start()
    yield
    live.stop()


app = FastAPI(title="NeuroRoute", lifespan=lifespan)
app.add_middleware(GZipMiddleware, minimum_size=2048)


def need_ready(bundle=True):
    if engine.status == "loading":
        raise HTTPException(503, "chargement du notebook en cours")
    if engine.status == "error":
        raise HTTPException(500, "le notebook n'a pas pu être chargé")
    if bundle and not engine.bundle_id:
        raise HTTPException(409, "aucun bundle de modèles : exécutez le notebook ou importez un zip")


# ---------------------------------------------------------------------------- statut / réseau
@app.get("/api/status")
def status():
    return {**engine.status_dict(), "live": live.snapshot(),
            "jobs": {k: (j.to_dict() if (j := jobs.latest(k)) else None) for k in ("compare", "notebook")},
            "notebook": {"path": NOTEBOOK.relative_to(NOTEBOOK.parent.parent).as_posix(), "tag": LIB_TAG}}


@app.get("/api/network")
def network():
    need_ready(bundle=False)
    return engine.network


@app.get("/api/manifest")
def manifest():
    need_ready()
    return engine.manifest


# ---------------------------------------------------------------------------- simulation en direct
class LiveStart(BaseModel):
    method: str = "rl"
    scale: float = Field(1.3, ge=0.5, le=2.0)
    penetration: float = Field(0.8, ge=0.0, le=1.0)
    seed: int = Field(42, ge=0, le=10**6)
    speed: float = Field(15, ge=0.5, le=120)


class LiveControl(BaseModel):
    action: str
    speed: float | None = None


class Incident(BaseModel):
    edge: int
    duration: float = Field(600, ge=30, le=3600)
    severity: str = Field("block", pattern="^(slow|block)$")
    report: bool = True


class RouteReq(BaseModel):
    origin: int
    destination: int


@app.post("/api/live/start")
def live_start(p: LiveStart):
    need_ready()
    if p.method not in engine.ns["LABELS"]:
        raise HTTPException(400, "méthode inconnue")
    live.start(p.model_dump())
    return live.snapshot()


@app.post("/api/live/control")
def live_control(c: LiveControl):
    if c.action == "pause":
        live.paused = True
    elif c.action == "resume":
        live.paused = False
    elif c.action == "stop":
        live.stop()
    elif c.action == "speed" and c.speed is not None:
        live.set_speed(c.speed)
    else:
        raise HTTPException(400, "action inconnue")
    return live.snapshot()


@app.post("/api/live/incident")
def live_incident(i: Incident):
    need_ready()
    if not 0 <= i.edge < engine.ns["city"].E:
        raise HTTPException(400, "tronçon inconnu")
    try:
        live.incident(i.edge, i.duration, i.severity, i.report)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))
    return {"ok": True}


@app.post("/api/live/drive")
def live_drive(r: RouteReq):
    """Voiture GPS (joueur) de A à B, ajoutée à la simulation en cours et guidée par la méthode active."""
    need_ready()
    n = engine.ns["city"].N
    if not (0 <= r.origin < n and 0 <= r.destination < n) or r.origin == r.destination:
        raise HTTPException(400, "intersections invalides")
    try:
        return live.drive(r.origin, r.destination)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@app.delete("/api/live/drive")
def live_undrive():
    live.cancel_drive()
    return {"ok": True}


@app.get("/api/basemap")
def basemap():
    """Fond de carte vectoriel d'Ariana Soghra (© OpenStreetMap contributors, ODbL)."""
    f = GEO_DIR / "basemap.geojson"
    if not f.exists():
        raise HTTPException(404, "fond de carte absent : python app/tools/build_basemap.py")
    return FileResponse(f, media_type="application/geo+json", headers={"Cache-Control": "max-age=3600"})


@app.post("/api/route")
def route(r: RouteReq):
    need_ready()
    n = engine.ns["city"].N
    if not (0 <= r.origin < n and 0 <= r.destination < n) or r.origin == r.destination:
        raise HTTPException(400, "intersections invalides")
    return live.plan(r.origin, r.destination)


@app.websocket("/ws/live")
async def ws_live(ws: WebSocket):
    await ws.accept()
    last_seq, sent_hist = -1, 0
    try:
        await ws.send_json({"type": "hello", "live": live.snapshot(), "history": live.history})
        sent_hist = len(live.history)
        while True:
            if live.seq != last_seq:
                last_seq = live.seq
                if len(live.history) < sent_hist:      # nouvelle simulation
                    sent_hist = 0
                msg = {"type": "frame", "live": live.snapshot(), "frame": live.frame,
                       "history": live.history[sent_hist:], "reset": sent_hist == 0}
                sent_hist = len(live.history)
                await ws.send_json(msg)
            await asyncio.sleep(0.05)
    except (WebSocketDisconnect, RuntimeError):
        pass


# ---------------------------------------------------------------------------- comparaison (processus séparé)
class CompareReq(BaseModel):
    scale: float = Field(1.3, ge=0.5, le=2.0)
    seed: int = Field(42, ge=0, le=10**6)
    penetration: float = Field(0.8, ge=0.0, le=1.0)
    incident: bool = False


def _compare_event(job: Job, ev: dict):
    if "progress" in ev:
        job.progress = float(ev["progress"])
    t = ev.get("type")
    labels = engine.ns["LABELS"] if engine.ns else {}
    if t == "stage":
        job.message = ev["message"]
    elif t == "progress":
        job.message = f"Simulation SUMO : {labels.get(ev['method'], ev['method'])}"
    elif t == "method_done":
        job.message = f"{labels.get(ev['method'], ev['method'])} : {ev['mean_tt']:.0f} s"


@app.post("/api/compare")
def compare(c: CompareReq):
    need_ready()
    if jobs.running("compare"):
        raise HTTPException(409, "une comparaison est déjà en cours")
    out = RESULTS / f"compare_{int(time.time())}.json"
    bundle = engine.bundle_dir(engine.bundle_id)

    def done(job: Job):
        job.result = json.loads(out.read_text(encoding="utf-8"))
        job.result["bundle"] = engine.bundle_id

    args = ["server.workers.compare", "--bundle", str(bundle), "--out", str(out), "--scale", str(c.scale),
            "--seed", str(c.seed), "--pen", str(c.penetration)] + (["--incident"] if c.incident else [])
    job = jobs.start(Job("compare", args, done, meta=c.model_dump()), _compare_event)
    return job.to_dict()


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    j = jobs.jobs.get(job_id)
    if not j:
        raise HTTPException(404, "tâche inconnue")
    return j.to_dict()


@app.post("/api/jobs/{job_id}/cancel")
def job_cancel(job_id: str):
    return {"ok": jobs.cancel(job_id)}


# ---------------------------------------------------------------------------- notebook
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _outputs(cell: dict) -> list[dict]:
    out = []
    for o in cell.get("outputs", []):
        kind = o.get("output_type")
        if kind == "stream":
            out.append({"type": "text", "text": ANSI.sub("", "".join(o.get("text", "")))[-6000:]})
        elif kind in ("execute_result", "display_data"):
            data = o.get("data", {})
            if "image/png" in data:
                png = data["image/png"]
                out.append({"type": "image", "data": "".join(png) if isinstance(png, list) else png})
            elif "text/plain" in data:
                txt = data["text/plain"]
                out.append({"type": "text", "text": ("".join(txt) if isinstance(txt, list) else txt)[-6000:]})
        elif kind == "error":
            out.append({"type": "error", "text": ANSI.sub("", f"{o.get('ename')}: {o.get('evalue')}")})
    return out


@app.get("/api/notebook")
def notebook():
    executed, source = None, "source"
    if engine.bundle_id:
        p = engine.bundle_dir(engine.bundle_id) / "executed.ipynb"
        if p.exists():
            executed, source = p, "executed"
    run = jobs.running("notebook")
    nb = read_notebook(executed or NOTEBOOK)
    cells = []
    for i, c in enumerate(nb["cells"]):
        tags = c.get("metadata", {}).get("tags", [])
        cells.append({"index": i, "type": c["cell_type"], "source": cell_source(c), "lib": LIB_TAG in tags,
                      "outputs": _outputs(c) if c["cell_type"] == "code" else []})
    return {"source": source, "bundle": engine.bundle_id, "path": NOTEBOOK.name, "cells": cells,
            "running": run.to_dict() if run else None}


@app.get("/api/notebook/download")
def notebook_download():
    return FileResponse(NOTEBOOK, filename=NOTEBOOK.name, media_type="application/x-ipynb+json")


class NotebookRun(BaseModel):
    full: bool = False


def _nb_event(job: Job, ev: dict):
    if ev.get("type") == "cell":
        job.progress = ev["index"] / max(ev["n"], 1)
        title = ev.get("title") or ""
        job.message = f"Cellule {ev['index'] + 1}/{ev['n']}" + (f" — {title}" if title else "")
    elif ev.get("type") == "done":
        job.message = "Import du bundle produit par le notebook"


@app.post("/api/notebook/run")
def notebook_run(r: NotebookRun):
    need_ready(bundle=False)
    if jobs.running("notebook"):
        raise HTTPException(409, "le notebook est déjà en cours d'exécution")
    run_dir = RUNTIME / f"nbrun_{time.strftime('%Y%m%d-%H%M%S')}"

    def done(job: Job):
        bid = engine.import_folder(run_dir / "neuroroute_models", "exécution du notebook (application)",
                                   run_dir / "executed.ipynb")
        engine.activate(bid)
        job.result = {"bundle": bid}
        job.message = "Bundle importé et activé"

    args = ["server.workers.run_notebook", "--out", str(run_dir)] + (["--full"] if r.full else [])
    job = jobs.start(Job("notebook", args, done, meta={"full": r.full}), _nb_event)
    return job.to_dict()


# ---------------------------------------------------------------------------- bundles
@app.get("/api/bundles")
def bundles():
    need_ready(bundle=False)
    return engine.bundles()


@app.post("/api/bundles/upload")
async def bundle_upload(file: UploadFile = File(...)):
    need_ready(bundle=False)
    data = await file.read(200 * 1024 * 1024 + 1)
    if len(data) > 200 * 1024 * 1024:
        raise HTTPException(413, "archive trop volumineuse")
    try:
        bid = engine.import_zip(data)
        engine.activate(bid)
    except BundleError as exc:
        raise HTTPException(400, str(exc))
    return {"bundle": bid}


@app.post("/api/bundles/{bid}/activate")
def bundle_activate(bid: str):
    need_ready(bundle=False)
    try:
        engine.activate(bid)
    except BundleError as exc:
        raise HTTPException(400, str(exc))
    return {"bundle": bid}


@app.delete("/api/bundles/{bid}")
def bundle_delete(bid: str):
    need_ready(bundle=False)
    try:
        engine.delete_bundle(bid)
    except BundleError as exc:
        raise HTTPException(400, str(exc))
    return {"ok": True}


@app.get("/api/bundles/{bid}/download")
def bundle_download(bid: str):
    import io
    import zipfile

    from fastapi.responses import Response

    try:
        d = engine.bundle_dir(bid)
    except BundleError as exc:
        raise HTTPException(404, str(exc))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in d.iterdir():
            if f.name != "source.json":
                z.write(f, f.name)
    return Response(buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="neuroroute_models_{bid}.zip"'})


# ---------------------------------------------------------------------------- interface web (build Vite)
if WEB_DIST.exists():
    app.mount("/assets", StaticFiles(directory=WEB_DIST / "assets"), name="assets")


@app.get("/{path:path}", include_in_schema=False)
def spa(path: str):
    if path.startswith("api/"):
        raise HTTPException(404)
    f = (WEB_DIST / path).resolve()
    if path and f.is_file() and WEB_DIST.resolve() in f.parents:
        return FileResponse(f)
    index = WEB_DIST / "index.html"
    if index.exists():   # jamais en cache : il référence les fichiers JS (noms hachés) du dernier build
        return FileResponse(index, headers={"Cache-Control": "no-cache"})
    return JSONResponse({"detail": "interface non construite : cd app/web && npm install && npm run build"}, 404)
