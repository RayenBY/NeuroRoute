"""Exécute le notebook Colab de bout en bout (headless, nbclient) et produit un bundle de modèles.

    python -m server.workers.run_notebook --out runtime/nbrun_xxx [--full]

Chaque ligne commençant par « @@ » est un événement JSON lu par le serveur (progression par cellule).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

from ..paths import NOTEBOOK

KERNEL = "neuroroute-sumo"


sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def emit(**kw):
    print("@@" + json.dumps(kw, ensure_ascii=False), flush=True)


def ensure_kernel():
    # kernel Jupyter pointant sur l'interpréteur courant (le venv de l'application), lancé via kernel_launch.py
    # (pré-charge libsumo) ; réécrit à chaque fois pour suivre l'emplacement du projet.
    d = Path(sys.prefix) / "share" / "jupyter" / "kernels" / KERNEL
    d.mkdir(parents=True, exist_ok=True)
    spec = {"argv": [sys.executable, "-Xfrozen_modules=off", str(Path(__file__).with_name("kernel_launch.py")),
                     "-f", "{connection_file}"],
            "display_name": "NeuroRoute (venv + libsumo)", "language": "python"}
    (d / "kernel.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--full", action="store_true")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.environ["NEUROROUTE_QUICK"] = "0" if a.full else "1"
    os.environ["NEUROROUTE_WORK"] = "sumo_city"
    os.environ["MPLBACKEND"] = "module://matplotlib_inline.backend_inline"
    ensure_kernel()
    if sys.platform == "win32":
        import asyncio
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    nb = nbformat.read(NOTEBOOK, as_version=4)
    n = len(nb.cells)
    client = NotebookClient(nb, timeout=None, kernel_name=KERNEL, resources={"metadata": {"path": str(out)}})
    t0 = time.time()
    emit(type="start", n=n, quick=not a.full)
    try:
        with client.setup_kernel():
            for i, cell in enumerate(nb.cells):
                first = cell.source.strip().splitlines()[0][:90] if cell.source.strip() else ""
                emit(type="cell", index=i, n=n, kind=cell.cell_type, title=first, elapsed=round(time.time() - t0))
                if cell.cell_type == "code":
                    client.execute_cell(cell, i)
                    nbformat.write(nb, out / "executed.ipynb")
    except Exception as exc:                      # erreur dans une cellule : on garde le notebook partiel
        nbformat.write(nb, out / "executed.ipynb")
        emit(type="error", message=str(exc)[-2000:])
        sys.exit(1)
    nbformat.write(nb, out / "executed.ipynb")
    emit(type="done", bundle=str(out / "neuroroute_models"), elapsed=round(time.time() - t0))


if __name__ == "__main__":
    main()
