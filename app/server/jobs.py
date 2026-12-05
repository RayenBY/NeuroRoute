"""Tâches longues exécutées dans des processus séparés (comparaison SUMO, exécution complète du notebook)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import uuid
from typing import Callable

from .paths import APP


class Job:
    def __init__(self, kind: str, args: list[str], on_done: Callable[["Job"], None] | None = None, meta=None):
        self.id = uuid.uuid4().hex[:10]
        self.kind, self.args, self.on_done = kind, args, on_done
        self.meta = meta or {}
        self.status = "running"
        self.progress = 0.0
        self.message = "Démarrage…"
        self.events: list[dict] = []
        self.log: list[str] = []
        self.result: dict | None = None
        self.error: str | None = None
        self.started = time.time()
        self.ended: float | None = None
        self.proc: subprocess.Popen | None = None

    def to_dict(self):
        return {"id": self.id, "kind": self.kind, "status": self.status, "progress": round(self.progress, 4),
                "message": self.message, "error": self.error, "meta": self.meta, "result": self.result,
                "started": self.started, "elapsed": round((self.ended or time.time()) - self.started, 1),
                "events": self.events[-60:], "log": self.log[-40:]}


class JobManager:
    def __init__(self):
        self.jobs: dict[str, Job] = {}
        self.lock = threading.Lock()

    def running(self, kind: str) -> Job | None:
        with self.lock:
            return next((j for j in self.jobs.values() if j.kind == kind and j.status == "running"), None)

    def latest(self, kind: str) -> Job | None:
        with self.lock:
            js = [j for j in self.jobs.values() if j.kind == kind]
        return max(js, key=lambda j: j.started) if js else None

    def start(self, job: Job, handler: Callable[[Job, dict], None]) -> Job:
        with self.lock:
            self.jobs[job.id] = job
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        job.proc = subprocess.Popen([sys.executable, "-m", *job.args], cwd=str(APP), env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                    encoding="utf-8", errors="replace", bufsize=1)
        threading.Thread(target=self._pump, args=(job, handler), daemon=True).start()
        return job

    def _pump(self, job: Job, handler):
        assert job.proc and job.proc.stdout
        for line in job.proc.stdout:
            line = line.rstrip("\n")
            if line.startswith("@@"):
                try:
                    ev = json.loads(line[2:])
                except ValueError:
                    continue
                job.events.append(ev)
                if ev.get("type") == "error":
                    job.error = ev.get("message")
                handler(job, ev)
            elif line.strip():
                job.log.append(line[-400:])
        code = job.proc.wait()
        job.ended = time.time()
        if job.status == "running":
            job.status = "done" if code == 0 and not job.error else ("cancelled" if code < 0 else "error")
            if job.status == "error" and not job.error:
                job.error = "\n".join(job.log[-8:]) or f"code de sortie {code}"
        if job.status == "done":
            job.progress = 1.0
            if job.on_done:
                try:
                    job.on_done(job)
                except Exception as exc:          # pragma: no cover - remonté à l'interface
                    job.status, job.error = "error", str(exc)

    def cancel(self, job_id: str) -> bool:
        job = self.jobs.get(job_id)
        if not job or job.status != "running" or not job.proc:
            return False
        job.status = "cancelled"
        job.message = "Annulé"
        job.proc.kill()
        return True
