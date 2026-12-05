"""Lanceur du kernel Jupyter de l'application.

Sous Windows, `libsumo` (SUMO chargé en bibliothèque, ~4x plus rapide que TraCI) doit être importé AVANT pyzmq,
sinon le chargement de sa DLL échoue (« procédure introuvable ») et le notebook se rabat sur TraCI.
"""
import os

try:
    import sumo

    os.environ.setdefault("SUMO_HOME", sumo.SUMO_HOME)
    import libsumo  # noqa: F401
except Exception:  # pas de libsumo : le notebook utilisera TraCI
    pass

from ipykernel import kernelapp

if __name__ == "__main__":
    kernelapp.launch_new_instance()
