"""Local helper for the Room Twin Simulator: photo in, 3D room out, using your own Kaggle account.

Start it with "Start simulator.bat". It serves docs/index.html on this computer only and gives the page a small API.
For each photo it:
  1. uploads the photo to a private Kaggle dataset,
  2. runs phase1/room_twin_kaggle.ipynb as a private Kaggle notebook on a GPU,
  3. downloads the result zip into inputs/rooms/ (ignored by git), where the page opens it.

Kaggle's own `kaggle` package does the sign-in. The key is never sent to the page, written here or put in a notebook.
"""
from __future__ import annotations

import contextlib
import io
import json
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import webbrowser
import zipfile
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DOCS = REPO / "docs"
NOTEBOOK = REPO / "phase1" / "room_twin_kaggle.ipynb"
ROOMS = REPO / "inputs" / "rooms"

PORT = 8765
DATASET = "room-twin-photo"          # private dataset, holds only the latest photo
KERNEL = "room-twin-from-photo"      # private notebook, one version per photo
KERNEL_TITLE = "Room twin from photo"
GPU = "NvidiaTeslaT4"
RUN_LIMIT_S = 2 * 3600               # a stuck run must not eat the weekly GPU hours
MAX_PHOTO = 40 * 1024 * 1024
POLL_S = 20
ACTIVE = ("uploading", "starting", "queued", "running", "downloading")


class UserError(Exception):
    """A problem the person can do something about. The text is shown on the page."""


# ---------- Photo and notebook ----------
def photo_type(data: bytes) -> str:
    """File ending for a photo, from its content."""
    if data[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    if data[4:8] == b"ftyp" and data[8:12] in (b"heic", b"heix", b"hevc", b"mif1", b"msf1"):
        raise UserError("This is an iPhone HEIC photo. Save it as JPG first, or set the iPhone camera to 'Most Compatible'.")
    raise UserError("This file is not a JPG, PNG or WebP photo.")


def prepare_notebook(text: str, photo_name: str) -> str:
    """The room notebook with its Settings cell pointed at one uploaded photo."""
    nb = json.loads(text)
    cell = next((c for c in nb["cells"] if c["cell_type"] == "code" and "SOURCE = " in "".join(c["source"])), None)
    if cell is None:
        raise UserError("The room notebook has no Settings cell. Update your copy of the project.")
    src = "".join(cell["source"])
    for key, value in (("SOURCE", "kaggle_input"), ("INPUT_IMAGE", photo_name)):
        src, n = re.subn(rf'^{key} = "[^"\n]*"', lambda _m: f"{key} = {json.dumps(value)}", src, flags=re.M)
        if n != 1:
            raise UserError(f"The room notebook has no {key} setting. Update your copy of the project.")
    cell["source"] = src
    return json.dumps(nb)


def explain_log(log: str) -> str:
    """The most useful line of a failed run's log."""
    try:
        text = "".join(e.get("data", "") for e in json.loads(log))
    except (ValueError, AttributeError, TypeError):
        text = log or ""
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    if "No GPU found" in text:
        return "Kaggle gave this run no GPU. Check that your phone number is verified and that you have GPU hours left."
    if "No internet." in text:
        return "Kaggle gave this run no internet. Verify your phone number in the Kaggle settings."
    if "out of memory" in text.lower():
        return "Kaggle's GPU ran out of memory."
    hits = [ln.strip() for ln in text.splitlines() if re.match(r"\s*(\w+\.)*\w*(Error|Exception|SystemExit)\b", ln)]
    return hits[-1][:300] if hits else "The notebook stopped with an error."


# ---------- Kaggle ----------
def http_code(err: Exception):
    return getattr(getattr(err, "response", None), "status_code", None)


def plain_error(err: BaseException) -> str:
    code = http_code(err)
    if code == 401:
        return "Kaggle did not accept your key. See 'Kaggle key problems' in helper/README.md."
    if code == 403:
        return "Kaggle refused this request. Check that your phone number is verified in the Kaggle settings."
    if code == 429:
        return "Kaggle says there were too many requests. Wait a few minutes and try again."
    if type(err).__name__ in ("ConnectionError", "ConnectTimeout", "ReadTimeout", "SSLError", "ProxyError"):
        return "Kaggle could not be reached. Check your internet connection."
    return f"{type(err).__name__}: {err}"[:400] if str(err) else type(err).__name__


class Kaggle:
    """The few Kaggle calls the helper needs, on top of the official package."""

    def __init__(self, api):
        self.api = api
        self.user = api.get_config_value("username")

    def gpu_hours_left(self):
        q = self.api.quota_view().gpu_quota
        return round(max(0.0, (q.total_time_allowed - q.time_used).total_seconds() / 3600), 1) if q else None

    def upload_photo(self, name: str, data: bytes):
        ref = f"{self.user}/{DATASET}"
        try:
            self.api.dataset_status(ref)
            exists = True
        except Exception as err:
            if http_code(err) not in (403, 404):
                raise
            exists = False
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / name).write_bytes(data)
            (folder / "dataset-metadata.json").write_text(json.dumps(
                {"id": ref, "title": "Room twin photo", "licenses": [{"name": "other"}]}), encoding="utf-8")
            if exists:
                r = self.api.dataset_create_version(tmp, "New photo", quiet=True, delete_old_versions=True)
            else:
                r = self.api.dataset_create_new(tmp, public=False, quiet=True)
        if r.error:
            raise UserError(f"Kaggle did not take the photo: {r.error}")

    def photo_ready(self, name: str) -> bool:
        ref = f"{self.user}/{DATASET}"
        try:
            status = self.api.dataset_status(ref)
            if status == "failed":
                raise UserError("Kaggle could not process the photo. Try again.")
            return status == "ready" and any(f.name == name for f in self.api.dataset_list_files(ref).dataset_files)
        except UserError:
            raise
        except Exception as err:
            if http_code(err) in (403, 404):   # a new dataset takes a moment to appear
                return False
            raise

    def start(self, notebook: str):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "notebook.ipynb").write_text(notebook, encoding="utf-8")
            (folder / "kernel-metadata.json").write_text(json.dumps({
                "id": f"{self.user}/{KERNEL}", "title": KERNEL_TITLE, "code_file": "notebook.ipynb",
                "language": "python", "kernel_type": "notebook", "is_private": True,
                "enable_gpu": True, "enable_internet": True, "machine_shape": GPU,
                "dataset_sources": [f"{self.user}/{DATASET}"]}), encoding="utf-8")
            r = self.api.kernels_push(tmp, timeout=str(RUN_LIMIT_S))
        if r.error:
            hint = " Kaggle may already be running another GPU notebook: stop it or wait for it." if "session" in r.error.lower() else ""
            raise UserError(f"Kaggle did not start the notebook: {r.error}{hint}")
        if r.invalid_dataset_sources:
            raise UserError("Kaggle could not attach the photo to the notebook. Try again.")
        if not r.version_number:
            raise UserError("Kaggle did not say which run it started. Check your notebooks on kaggle.com.")
        return r.version_number

    def _run(self, version) -> str:
        return f"{self.user}/{KERNEL}/{version}"   # always ask for this version, never "the latest"

    def status(self, version):
        s = self.api.kernels_status(self._run(version))
        return s.status.name.lower(), s.failure_message or ""

    def log(self, version) -> str:
        return self.api.kernels_logs(self._run(version))

    def download(self, version, folder: Path) -> Path:
        self.api.kernels_output(self._run(version), str(folder), file_pattern=r"^room_twin_[^/]*\.zip$", force=True, quiet=True)
        zips = sorted(folder.glob("room_twin_*.zip"))
        if not zips:
            raise UserError("The Kaggle run finished but made no room file.")
        return zips[-1]


def sign_in() -> Kaggle:
    """Use the Kaggle key on this computer, or open Kaggle's own sign-in page once."""

    def attempt():
        with contextlib.redirect_stdout(io.StringIO()):   # its long help text for command-line users
            from kaggle.api.kaggle_api_extended import KaggleApi
            api = KaggleApi()
            try:
                api.authenticate()
            except SystemExit:
                return None
        return Kaggle(api) if api.get_config_value("username") else None

    k = attempt()
    if k is None:
        print("\nNo Kaggle sign-in found on this computer. Your browser will open: sign in to Kaggle and allow access.\n")
        tool = Path(sys.executable).with_name("kaggle.exe" if sys.platform == "win32" else "kaggle")
        subprocess.run([str(tool), "auth", "login"], check=False)
        k = attempt()
    if k is None:
        raise UserError("Kaggle sign-in did not finish. Close this window and start the simulator again.")
    return k


# ---------- One photo at a time ----------
class Jobs:
    def __init__(self, kaggle, rooms: Path = ROOMS, notebook: Path = NOTEBOOK, poll_s: float = POLL_S):
        self.kaggle, self.rooms, self.notebook, self.poll_s = kaggle, rooms, notebook, poll_s
        self.lock = threading.Lock()
        self.rooms.mkdir(parents=True, exist_ok=True)
        self.file = self.rooms / "job.json"
        try:
            self.job = json.loads(self.file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.job = None
        if self.job and self.job["stage"] in ACTIVE:
            if self.job.get("version"):   # Kaggle kept working while the helper was closed
                self._spawn(self._follow)
            else:
                self._set(stage="error", error="The helper was closed before Kaggle started. Add the photo again.")

    def _spawn(self, fn, *args):
        threading.Thread(target=self._guard, args=(fn, *args), daemon=True).start()

    def _guard(self, fn, *args):
        try:
            fn(*args)
        except (Exception, SystemExit) as err:
            self._set(stage="error", error=str(err) if isinstance(err, UserError) else plain_error(err), note="")
            print("Stopped:", self.job["error"])

    def _set(self, **changes):
        with self.lock:
            self.job = {**(self.job or {}), **changes}
            self.file.write_text(json.dumps(self.job), encoding="utf-8")

    def add(self, data: bytes):
        ending = photo_type(data)
        with self.lock:
            if self.job and self.job["stage"] in ACTIVE:
                raise UserError("A photo is already being turned into 3D. Wait for it to finish.")
            stamp = time.strftime("%Y%m%d_%H%M%S")
            self.job = {"id": stamp, "stage": "uploading", "started": time.time(), "error": "", "note": "",
                        "url": f"https://www.kaggle.com/code/{self.kaggle.user}/{KERNEL}"}
        self._set()
        self._spawn(self._convert, f"photo_{stamp}{ending}", data)

    def _convert(self, name: str, data: bytes):
        notebook = prepare_notebook(self.notebook.read_text(encoding="utf-8"), name)
        self.kaggle.upload_photo(name, data)
        for _ in range(60):
            if self.kaggle.photo_ready(name):
                break
            time.sleep(self.poll_s / 4)
        else:
            raise UserError("Kaggle is taking too long to accept the photo. Try again in a few minutes.")
        self._set(stage="starting")
        version = self.kaggle.start(notebook)
        self._set(stage="queued", version=version)
        print(f"Kaggle run {version} started.")
        self._follow()

    def _follow(self):
        version = self.job["version"]
        while True:
            try:
                status, message = self.kaggle.status(version)
            except Exception as err:
                if http_code(err) in (401, 403, 404):
                    raise
                self._set(note=plain_error(err) + " Trying again.")   # Kaggle keeps running meanwhile
                time.sleep(self.poll_s)
                continue
            if status == "complete":
                break
            if status == "error":
                try:
                    why = explain_log(self.kaggle.log(version))
                except Exception:
                    why = message or "The notebook stopped with an error."
                raise UserError(why)
            if status.startswith("cancel"):
                raise UserError("The Kaggle run was cancelled.")
            self._set(stage="running" if status == "running" else "queued", note="")
            time.sleep(self.poll_s)
        self._set(stage="downloading", note="")
        with tempfile.TemporaryDirectory() as tmp:
            for tries in range(3):
                try:
                    got = self.kaggle.download(version, Path(tmp))
                    break
                except UserError:
                    raise
                except Exception:
                    if tries == 2:
                        raise
                    time.sleep(self.poll_s)
            segmentation = check_room(got)
            part = self.rooms / f"{self.job['id']}.part"
            part.write_bytes(got.read_bytes())
            part.replace(self.rooms / f"{self.job['id']}.zip")
        self._set(stage="done", segmentation=segmentation, finished=time.time())
        print("Room ready.")

    def public(self):
        with self.lock:
            job = dict(self.job) if self.job else None
        if job:
            job["elapsed"] = round((job.get("finished") or time.time()) - job["started"])
        return job

    def list_rooms(self):
        return [p.stem for p in sorted(self.rooms.glob("*.zip"), reverse=True) if re.fullmatch(r"\d{8}_\d{6}", p.stem)]


def check_room(path: Path) -> str:
    """Make sure the zip holds a room; return which model found the objects."""
    try:
        with zipfile.ZipFile(path) as z:
            scene = json.loads(z.read("room_scene.json"))
        scene["objects"]
    except (zipfile.BadZipFile, KeyError, ValueError) as err:
        raise UserError("The room file from Kaggle is damaged. Try again.") from err
    return str(scene.get("twin", {}).get("source", {}).get("segmentation", ""))


# ---------- Web server, this computer only ----------
class Handler(SimpleHTTPRequestHandler):
    jobs: Jobs = None
    problem: str = ""
    gpu_hours = None

    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(DOCS), **kw)

    def log_message(self, *a):
        pass

    def _json(self, body, code=200):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def _allowed(self):
        """Other websites open in the browser must not reach this helper (also not through a renamed host)."""
        port = self.server.server_port
        hosts = (f"127.0.0.1:{port}", f"localhost:{port}")
        origin = self.headers.get("Origin")
        ok = self.headers.get("Host") in hosts and (origin is None or origin in [f"http://{h}" for h in hosts])
        if not ok:
            self.close_connection = True
            self._json({"error": "Not allowed."}, 403)
        return ok

    def do_HEAD(self):
        if self._allowed():
            super().do_HEAD()

    def do_GET(self):
        if not self._allowed():
            return
        path = urllib.parse.urlsplit(self.path).path
        if path == "/api/status":
            self._json({"helper": 1, "problem": self.problem, "gpu_hours": self.gpu_hours,
                        "job": self.jobs.public() if self.jobs else None, "rooms": self.jobs.list_rooms() if self.jobs else []})
        elif m := re.fullmatch(r"/api/rooms/(\d{8}_\d{6})\.zip", path):
            f = self.jobs.rooms / f"{m[1]}.zip" if self.jobs else None
            if not f or not f.is_file():
                return self._json({"error": "That room is no longer on this computer."}, 404)
            data = f.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif path.startswith("/api/"):
            self._json({"error": "Not found."}, 404)
        else:
            super().do_GET()

    def do_POST(self):
        self.close_connection = True
        if not self._allowed():
            return
        # A custom header can't be sent by a plain form on another site.
        if self.path != "/api/photo" or self.headers.get("X-Room-Helper") != "1":
            return self._json({"error": "Not found."}, 404)
        try:
            if not self.jobs:
                raise UserError(self.problem or "Kaggle is not connected.")
            size = int(self.headers.get("Content-Length") or 0)
            if not 0 < size <= MAX_PHOTO:
                raise UserError("The photo must be smaller than 40 MB.")
            data = self.rfile.read(size)
            if len(data) != size:
                raise UserError("The photo did not arrive completely. Try again.")
            self.jobs.add(data)
            self._json({"job": self.jobs.public()})
        except (UserError, ValueError) as err:
            self._json({"error": str(err)}, 400)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = sys.platform != "win32"   # on Windows this would let two helpers share one port


def already_running(url: str) -> bool:
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url + "api/status", timeout=3) as r:
            return json.load(r).get("helper") == 1
    except (OSError, ValueError):
        return False


def main():
    url = f"http://127.0.0.1:{PORT}/"
    if already_running(url):
        print("The simulator is already running. Opening it.")
        webbrowser.open(url)
        return
    try:
        server = Server(("127.0.0.1", PORT), Handler)
    except OSError:
        print(f"Another program is using port {PORT}. Close it and start the simulator again.")
        return
    print("Checking your Kaggle sign-in...")
    try:
        kaggle = sign_in()
        Handler.gpu_hours = kaggle.gpu_hours_left()   # also proves that the key works
        Handler.jobs = Jobs(kaggle)
        print("Signed in to Kaggle.")
    except (Exception, SystemExit) as err:
        Handler.problem = str(err) if isinstance(err, UserError) else plain_error(err)
        print("Kaggle:", Handler.problem)
    print(f"\nSimulator: {url}\nKeep this window open while you use it. Press Ctrl+C to stop.\n")
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
