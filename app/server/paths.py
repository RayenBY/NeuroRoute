from pathlib import Path

APP = Path(__file__).resolve().parent.parent          # app/
ROOT = APP.parent                                      # dossier du projet
NOTEBOOK = ROOT / "notebook" / "SmartRouting_ANN_RL_SUMO.ipynb"
MODELS = APP / "models"                                # bundles de modèles (sortie du notebook)
BUNDLES = MODELS / "bundles"
ACTIVE_FILE = MODELS / "active.txt"
RUNTIME = APP / "runtime"                              # fichiers SUMO, exécutions du notebook, résultats
WEB_DIST = APP / "web" / "dist"
GEO_DIR = APP / "server" / "geo"                       # fond de carte OpenStreetMap (tools/build_basemap.py)

for p in (BUNDLES, RUNTIME):
    p.mkdir(parents=True, exist_ok=True)
