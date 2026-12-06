"""Local web UI: pick or drop a source and an AI plate, Check, Fix, compare. Nothing leaves the machine.

    frame-fixer ui [--source S] [--plate P] [--clip C] [--port 8765] [--no-open]

Starts the server in the background if it is not running yet (so an agent's command returns at once),
prints {"ok": true, "url": ...} and opens the browser. The server listens on 127.0.0.1 only.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import cli

HOST = "127.0.0.1"
DEFAULT_PORT = 8765
HOME = Path.home()
WORK = Path(os.environ.get("FRAME_FIXER_WORK", HOME / "frame-fixer-runs"))
VIDEO_EXT = {".mov", ".mp4", ".mxf", ".mkv", ".avi", ".m4v", ".webm"}
PAGE = Path(__file__).with_name("ui.html")

JOBS: dict[str, dict] = {}


def _stamp() -> str:
    """Changes whenever the installed code changes, so `frame-fixer ui` can replace an outdated server."""
    pkg = Path(__file__).parent
    return str(max(int(f.stat().st_mtime) for f in pkg.glob("*.py")))


STAMP = _stamp()
LOCK = threading.Lock()


def _args(**kw) -> argparse.Namespace:
    base = dict(out=None, interp="auto", rife_dir=None, codec="prores", no_viewer=False, force=False,
                check_only=False, size="plate", fill_jumps=False)
    base.update(kw)
    return argparse.Namespace(**base)


def _run_job(jid: str, body: dict) -> None:
    out = WORK / jid
    try:
        mode = body.get("mode", "plate-sync")
        check = bool(body.get("check_only"))
        if mode == "repair":
            res = cli.cmd_repair(_args(clip=body["clip"], out=str(out), check_only=check,
                                       fill_jumps=bool(body.get("fill_jumps"))))
        else:
            res = cli.cmd_plate_sync(_args(source=body["source"], plate=body["plate"], out=str(out),
                                           check_only=check, size=body.get("size", "plate")))
        viewer = res.get("outputs", {}).get("viewer")
        if viewer:
            res["viewer_url"] = f"/runs/{jid}/viewer/index.html"
        state = {"status": "done", "result": res}
    except Exception as e:  # noqa: BLE001
        state = {"status": "error", "error": f"{type(e).__name__}: {e}"}
    with LOCK:
        JOBS[jid].update(state, finished=time.time())


class Handler(BaseHTTPRequestHandler):
    server_version = "frame-fixer-ui"

    def log_message(self, *a):  # keep the terminal quiet
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj, default=str).encode(), "application/json")

    def _local_only(self) -> bool:
        host = (self.headers.get("Host") or "").split(":")[0]
        if host not in ("127.0.0.1", "localhost"):
            self._json({"error": "local only"}, 403)
            return False
        return True

    def do_GET(self):  # noqa: N802
        if not self._local_only():
            return
        u = urllib.parse.urlparse(self.path)
        q = urllib.parse.parse_qs(u.query)
        if u.path in ("/", "/index.html"):
            return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        if u.path == "/api/ls":
            p = Path(q.get("path", [str(HOME)])[0]).expanduser()
            if not p.is_dir():
                p = p.parent if p.parent.is_dir() else HOME
            try:
                items = sorted(p.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower()))
            except PermissionError:
                return self._json({"error": f"cannot read {p}"}, 403)
            return self._json({"path": str(p), "parent": str(p.parent),
                               "dirs": [x.name for x in items if x.is_dir() and not x.name.startswith(".")],
                               "videos": [x.name for x in items if x.is_file() and x.suffix.lower() in VIDEO_EXT]})
        if u.path.startswith("/api/job/"):
            jid = u.path.rsplit("/", 1)[-1]
            with LOCK:
                job = dict(JOBS.get(jid) or {"status": "unknown"})
            if job.get("status") == "running":
                job["elapsed"] = round(time.time() - job["started"], 1)
            return self._json(job)
        if u.path == "/api/ping":
            return self._json({"ok": True, "stamp": STAMP, "pid": os.getpid()})
        if u.path.startswith("/runs/"):
            rel = urllib.parse.unquote(u.path[len("/runs/"):])
            f = (WORK / rel).resolve()
            if WORK.resolve() not in f.parents or not f.is_file():
                return self._send(404, b"not found", "text/plain")
            ctype = {".html": "text/html; charset=utf-8", ".js": "text/javascript", ".jpg": "image/jpeg",
                     ".png": "image/png", ".json": "application/json"}.get(f.suffix, "application/octet-stream")
            return self._send(200, f.read_bytes(), ctype)
        self._send(404, b"not found", "text/plain")

    def do_POST(self):  # noqa: N802
        if not self._local_only():
            return
        u = urllib.parse.urlparse(self.path)
        n = int(self.headers.get("Content-Length") or 0)
        if u.path == "/api/upload":
            name = Path(urllib.parse.parse_qs(u.query).get("name", ["upload.mov"])[0]).name
            dest = WORK / "uploads" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("wb") as f:
                left = n
                while left > 0:
                    chunk = self.rfile.read(min(left, 1 << 20))
                    if not chunk:
                        break
                    f.write(chunk)
                    left -= len(chunk)
            return self._json({"path": str(dest)})
        body = json.loads(self.rfile.read(n) or b"{}")
        if u.path == "/api/run":
            need = ["clip"] if body.get("mode") == "repair" else ["source", "plate"]
            for k in need:
                if not body.get(k) or not Path(body[k]).expanduser().is_file():
                    return self._json({"error": f"{k} not found: {body.get(k)}"}, 400)
                body[k] = str(Path(body[k]).expanduser().resolve())
            jid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
            with LOCK:
                JOBS[jid] = {"status": "running", "started": time.time(), "request": body}
            threading.Thread(target=_run_job, args=(jid, body), daemon=True).start()
            return self._json({"job": jid})
        self._send(404, b"not found", "text/plain")


def serve(port: int) -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    ThreadingHTTPServer((HOST, port), Handler).serve_forever()


def _ping(port: int) -> dict | None:
    try:
        with urllib.request.urlopen(f"http://{HOST}:{port}/api/ping", timeout=1) as r:
            return json.loads(r.read())
    except Exception:  # noqa: BLE001
        return None


def _alive(port: int) -> bool:
    return _ping(port) is not None


def launch(args) -> dict:
    """Start the server in the background if needed, open the page with any paths filled in."""
    port = args.port
    old = _ping(port)
    if old and old.get("stamp") != _stamp() and old.get("pid"):
        import signal
        try:  # an older version of this server is running: replace it so updates show up
            os.kill(int(old["pid"]), signal.SIGTERM)
        except OSError:
            pass
        for _ in range(25):
            if not _alive(port):
                break
            time.sleep(0.2)
    if not _alive(port):
        log = WORK / "ui.log"
        WORK.mkdir(parents=True, exist_ok=True)
        subprocess.Popen([sys.executable, "-m", "frame_fixer.ui", "serve", "--port", str(port)],
                         stdout=log.open("ab"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         start_new_session=True)
        for _ in range(50):
            if _alive(port):
                break
            time.sleep(0.2)
        else:
            return {"ok": False, "command": "ui", "error": f"server did not start, see {log}"}
    q = {k: str(Path(v).expanduser().resolve()) for k, v in
         (("source", args.source), ("plate", args.plate), ("clip", args.clip)) if v}
    url = f"http://{HOST}:{port}/" + (("?" + urllib.parse.urlencode(q)) if q else "")
    opened = False
    if not args.no_open:
        opener = shutil.which("xdg-open")
        if opener:
            subprocess.Popen([opener, url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             start_new_session=True)
            opened = True
        else:
            opened = webbrowser.open(url)
    return {"ok": True, "command": "ui", "url": url, "opened_browser": opened, "runs_folder": str(WORK),
            "note": "Local page on this machine only (127.0.0.1). Check analyses, Fix writes the synced plate."}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="frame-fixer-ui")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, default=DEFAULT_PORT)
    a = ap.parse_args(argv)
    serve(a.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
