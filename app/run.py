"""Lance NeuroRoute : API FastAPI + interface React (déjà construite dans web/dist).

    python app/run.py [--port 8000] [--no-browser]
"""
import argparse
import os
import sys
import threading
import webbrowser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    import uvicorn

    if not a.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(f"http://localhost:{a.port}")).start()
    os.chdir(Path(__file__).resolve().parent)
    uvicorn.run("server.main:app", host=a.host, port=a.port, log_level="warning")
