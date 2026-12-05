"""Charge le notebook Colab comme bibliothèque : exécute ses cellules tagguées `neuroroute-lib`.

Le serveur n'a aucune copie du code des modèles : la ville, le couplage SUMO, l'ANN, l'agent RL et le
planificateur d'itinéraire viennent directement de `notebook/SmartRouting_ANN_RL_SUMO.ipynb`.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from .paths import NOTEBOOK

LIB_TAG = "neuroroute-lib"


def read_notebook(path: Path = NOTEBOOK) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def cell_source(cell: dict) -> str:
    src = cell.get("source", "")
    return "".join(src) if isinstance(src, list) else src


def is_lib(cell: dict) -> bool:
    return cell.get("cell_type") == "code" and LIB_TAG in cell.get("metadata", {}).get("tags", [])


def lib_cells(path: Path = NOTEBOOK) -> list[tuple[int, str]]:
    nb = read_notebook(path)
    return [(i, cell_source(c)) for i, c in enumerate(nb["cells"]) if is_lib(c)]


def load_namespace(work_dir: Path, path: Path = NOTEBOOK) -> dict:
    """Exécute les cellules `neuroroute-lib` dans un espace de noms isolé et le renvoie."""
    work_dir.mkdir(parents=True, exist_ok=True)
    os.environ["NEUROROUTE_WORK"] = str(work_dir)
    os.environ.setdefault("MPLBACKEND", "Agg")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ns: dict = {"__name__": "neuroroute_notebook", "display": lambda *a, **k: None}
    cells = lib_cells(path)
    if not cells:
        raise RuntimeError(f"aucune cellule taggée '{LIB_TAG}' dans {path}")
    for idx, src in cells:
        # les « magics » IPython (%pip, !cmd) n'ont pas de sens hors d'un kernel
        body = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith(("%", "!")))
        exec(compile(body, f"<notebook cell {idx}>", "exec"), ns)
    plt.close("all")
    ns["__lib_cells__"] = [i for i, _ in cells]
    return ns
