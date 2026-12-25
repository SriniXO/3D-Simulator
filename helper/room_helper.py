"""Local helper for the Room Twin Simulator: photo in, 3D room out, on this PC's own GPU or your own Kaggle account.

Start it with "Start simulator.bat". It starts the page in frontend/ and gives it a small API, on this computer only.

If local-gpu/ is set up, everything happens on this PC and the photo never leaves it (GpuJobs):
  1. local-gpu/make_room.py measures the room and finds the objects,
  2. local-gpu/sam3d/ gives each object its real shape with SAM 3D, in WSL,
  3. both results go into one zip in inputs/rooms/ (ignored by git), where the page opens it.

Otherwise, or with --kaggle, it uses Kaggle (Jobs):
  1. uploads the photo to a private Kaggle dataset,
  2. runs room-reconstruction/room_twin_kaggle.ipynb as a private Kaggle notebook on a GPU,
  3. downloads the result zip into inputs/rooms/ (ignored by git), where the page opens it.

Kaggle's own `kaggle` package does the sign-in. The key is never sent to the page, written here or put in a notebook.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import webbrowser
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
NOTEBOOK = REPO / "room-reconstruction" / "room_twin_kaggle.ipynb"
ROOMS = REPO / "inputs" / "rooms"
LOCAL = REPO / "local-gpu"
FRONTEND = REPO / "frontend"

sys.path.append(str(LOCAL))
import gpu_config               # settings that depend on the graphics card

PORT = 8765
PAGE = "http://localhost:5173/"         # the page; the port is set in frontend/vite.config.js
DATASET = "room-twin-photo"          # private dataset, holds only the latest photo
KERNEL = "room-twin-from-photo"      # private notebook, one version per photo
KERNEL_TITLE = "Room twin from photo"
GPU = "NvidiaTeslaT4"
RUN_LIMIT_S = 2 * 3600               # a stuck run must not eat the weekly GPU hours
MAX_PHOTO = 40 * 1024 * 1024
POLL_S = 20
ACTIVE = ("uploading", "starting", "queued", "running", "downloading",   # Kaggle
          "measuring", "shaping", "packing")                             # this PC's GPU
CORNER_M = 0.3                       # smaller things that the photo cuts off are left out if they got no real shape
MAX_SHAPES = 12                      # objects that get a real shape, biggest first; about a minute each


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
    if "No GPU found" in text:
        return "Kaggle gave this run no GPU. Check that your phone number is verified and that you have GPU hours left."
    if "No internet." in text:
        return "Kaggle gave this run no internet. Verify your phone number in the Kaggle settings."
    if "out of memory" in text.lower():
        return "Kaggle's GPU ran out of memory."
    return last_error(text) or "The notebook stopped with an error."


def last_error(text: str) -> str:
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    hits = [ln.strip() for ln in text.splitlines() if re.match(r"\s*(\w+\.)*\w*(Error|Exception|SystemExit)\b", ln)]
    return hits[-1][:300] if hits else ""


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
    mode = "kaggle"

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
            self._resume()

    def _resume(self):
        if self.job.get("version"):   # Kaggle kept working while the helper was closed
            self._spawn(self._follow)
        else:
            self._set(stage="error", error="The helper was closed before Kaggle started. Add the photo again.")

    def _new_job(self, desk: bool) -> dict:
        return {"stage": "uploading", "url": f"https://www.kaggle.com/code/{self.kaggle.user}/{KERNEL}"}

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

    def add(self, data: bytes, desk: bool = False):
        ending = photo_type(data)
        with self.lock:
            if self.job and self.job["stage"] in ACTIVE:
                raise UserError("A photo is already being turned into 3D. Wait for it to finish.")
            stamp = time.strftime("%Y%m%d_%H%M%S")
            self.job = {"id": stamp, "mode": self.mode, "started": time.time(), "error": "", "note": "", **self._new_job(desk)}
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
            self._keep(got.read_bytes())
        self._set(stage="done", segmentation=segmentation, finished=time.time())
        print("Room ready.")

    def _keep(self, data: bytes):
        part = self.rooms / f"{self.job['id']}.part"
        part.write_bytes(data)
        part.replace(self.rooms / f"{self.job['id']}.zip")

    def public(self):
        with self.lock:
            job = dict(self.job) if self.job else None
        if job:
            job["elapsed"] = round((job.get("finished") or time.time()) - job["started"])
        return job

    def list_rooms(self):
        return [p.stem for p in sorted(self.rooms.glob("*.zip"), reverse=True) if re.fullmatch(r"\d{8}_\d{6}", p.stem)]


class LocalGpu:
    """Runs the scripts of local-gpu/ and reads their progress."""

    def __init__(self, folder: Path = LOCAL):
        self.folder = folder
        self.python = folder / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
        self.distro = os.environ.get("WSL_DISTRO", "Ubuntu")
        self.card = gpu_config.detect()          # None: could not be read, so go on as before
        hub = folder / "cache" / "hf" / "hub"
        self.has_sam3 = any(hub.glob("models--facebook--sam3/snapshots/*/*.safetensors"))
        self.sam3 = self.has_sam3 or bool(os.environ.get("HF_TOKEN"))
        self.offline = self.has_sam3 and any(hub.glob("models--depth-anything--DA3METRIC-LARGE/snapshots/*/*.safetensors"))

    def installed(self) -> bool:
        return self.python.is_file()

    def shapes_ready(self) -> bool:
        """Is SAM 3D set up in WSL, and the card big enough? Its six model parts are the last thing the setup makes."""
        if self.card and not self.card["shapes"]:
            return False
        try:
            return subprocess.run(["wsl", "-d", self.distro, "--exec", "bash", "-c",
                                   "test -x ~/sam3d/env/bin/python && ls ~/sam3d/ckpt/parts/*.pt"],
                                  stdin=subprocess.DEVNULL, capture_output=True, timeout=90).returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            return False

    def _run(self, cmd, on_line, env=None):
        """Run one script, hand each line to on_line, and return (exit code, all text)."""
        p = subprocess.Popen([str(c) for c in cmd], cwd=self.folder, env={**os.environ, **(env or {})}, text=True,
                             stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             encoding="utf-8", errors="replace")

        def stop():
            if sys.platform == "win32":   # also the scripts it started
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
            p.kill()
        timer = threading.Timer(RUN_LIMIT_S, stop)
        timer.daemon = True
        timer.start()
        lines = []
        try:
            for line in p.stdout:
                lines.append(line)
                on_line(line.strip())
            return p.wait(), "".join(lines)
        finally:
            timer.cancel()

    def make_room(self, photo: Path, desk: bool, on_line) -> Path:
        """Photo to a room with simple shapes. Returns the folder with the result."""
        cmd = [self.python, self.folder / "make_room.py", photo, "--name", "photo",
               "--finder", "sam3" if self.sam3 else "mask2former"] + (["--desk"] if desk else [])
        code, text = self._run(cmd, on_line, {"PYTHONUTF8": "1", **({"HF_HUB_OFFLINE": "1"} if self.offline else {})})
        made = re.findall(r"^zip: (.+\.zip)\s*$", text, flags=re.M)
        if code or not made:
            if "out of memory" in text.lower():
                raise UserError("Your GPU ran out of memory. Close games and other programs that use the GPU, then try again.")
            raise UserError(f"The room could not be made: {last_error(text) or 'the script stopped'}. "
                            "The details are in local-gpu/room_log.txt.")
        return Path(made[-1]).with_suffix("")

    def make_shapes(self, room: Path, on_line) -> Path:
        """SAM 3D shapes for the objects of a room. Returns the folder with the .glb files."""
        out = room.with_name(room.name + "_shapes")
        cmd = ["wsl", "-d", self.distro, "--cd", self.folder / "sam3d", "--exec", "timeout", "-k", "10", RUN_LIMIT_S,
               "bash", "run.sh", f"../runs/{room.name}.zip", f"../runs/{out.name}",
               "--max_actors", MAX_SHAPES, "--min_pixels", 800]
        _, text = self._run(cmd, on_line)
        out.mkdir(exist_ok=True)
        (out / "log.txt").write_text(text, encoding="utf-8")
        if "RUN_DONE" not in text:
            raise UserError("out of memory" if "out of memory" in text.lower() else last_error(text) or "the script stopped")
        return out / "result"

    def tidy(self, room: Path):
        """Remove what this photo left in runs/. The finished room is already in inputs/rooms/."""
        shutil.rmtree(room, ignore_errors=True)
        shutil.rmtree(room.with_name(room.name + "_shapes"), ignore_errors=True)
        room.with_name(room.name + ".zip").unlink(missing_ok=True)


@contextlib.contextmanager
def stay_awake():
    """Windows must not go to sleep in the middle of a room. A closed lid still wins."""
    if sys.platform != "win32":
        yield
        return
    import ctypes
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)   # continuous, system required
    try:
        yield
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


def leftovers(scene: dict, meshes: dict) -> set:
    """Small things cut off by the photo's edge that got no real shape: only a corner was seen, so their box says nothing.
    Big furniture stays, and so does anything that something else rests on."""
    shaped = {a.get("room_label") for a in meshes.get("actors", []) if a.get("mesh", {}).get("source", "box_proxy") != "box_proxy"}
    rests_on = {o.get("support") for o in scene["objects"]}
    gone = {o["label"] for o in scene["objects"] if o.get("cut_by_photo_edge") and max(o["size"]) < CORNER_M
            and o["label"] not in shaped | rests_on}
    under = {o["support"] for o in scene["objects"] if o["label"] in gone and str(o.get("support")).startswith("unseen support")}
    return gone | {u for u in under if all(o["label"] in gone for o in scene["objects"] if o.get("support") == u)}


def pack(room: Path, shapes: Path | None) -> bytes:
    """One zip with everything the page needs: the room, the photo and the shapes."""
    files = [(room / n, n) for n in ("room_scene.json", "image.png", "camera.json", "local_run.json")]
    if shapes:
        files += [(shapes / n, n) for n in ("scene_meshes.json", "mesh_overlay.png")]
        files += [(p, f"meshes/{p.name}") for p in sorted((shapes / "meshes").glob("*.glb"))]
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
        gone, unused = set(), set()
        if shapes and (shapes / "scene_meshes.json").is_file():
            scene = json.loads((room / "room_scene.json").read_text(encoding="utf-8"))
            meshes = json.loads((shapes / "scene_meshes.json").read_text(encoding="utf-8"))
            gone = leftovers(scene, meshes)
            if gone:
                for part in ("objects", "furniture"):
                    scene[part] = [o for o in scene[part] if o["label"] not in gone]
                scene["twin"].setdefault("notes", []).append(
                    f"{', '.join(sorted(gone))}: left out, only a small piece at the photo's edge was seen.")
                unused = {a["mesh"].get("file") for a in meshes["actors"] if a["room_label"] in gone}
                meshes["actors"] = [a for a in meshes["actors"] if a["room_label"] not in gone]
        for path, name in files:
            if gone and name in ("room_scene.json", "scene_meshes.json"):
                z.writestr(name, json.dumps(scene if name == "room_scene.json" else meshes, indent=1))
            elif path.is_file() and name not in unused:
                z.write(path, name)
    return b.getvalue()


class GpuJobs(Jobs):
    """The same one-photo-at-a-time queue, but on this PC's GPU."""
    mode = "gpu"

    def __init__(self, gpu, rooms: Path = ROOMS):
        self.gpu, self.shapes = gpu, gpu.shapes_ready()
        super().__init__(None, rooms)

    def _resume(self):
        self._set(stage="error", note="", error="The simulator window was closed while the room was being made. Add the photo again.")

    def _new_job(self, desk):
        if desk and not self.gpu.sam3:
            raise UserError("Desk close-ups need SAM 3, which is not set up on this PC. See local-gpu/README.md.")
        return {"stage": "measuring", "desk": desk, "shapes": self.shapes}

    def _convert(self, name, data):
        with stay_awake(), tempfile.TemporaryDirectory() as tmp:
            photo = Path(tmp) / name
            photo.write_bytes(data)
            print("Measuring the room and finding the objects...")
            room = self.gpu.make_room(photo, self.job["desk"], lambda line: None)
            scene = json.loads((room / "room_scene.json").read_text(encoding="utf-8"))
            shapes, note = None, ""
            if not self.shapes:
                note = "The objects have simple shapes, because SAM 3D is not set up on this PC. See local-gpu/sam3d/README.md."
            elif scene["objects"] or scene["furniture"]:
                self._set(stage="shaping")
                progress = ShapeProgress(self._set)
                try:
                    shapes = self.gpu.make_shapes(room, progress.line)
                    if progress.failed:
                        note = f"No real shape for: {', '.join(progress.failed)}. They stay simple shapes, or are left out if the photo cuts them off."
                except UserError as err:   # a room with simple shapes is better than none
                    note = f"The room is ready, but SAM 3D could not make the real shapes ({err})."
            self._set(stage="packing", note="")
            self._keep(pack(room, shapes))
        self._set(stage="done", segmentation=check_room(self.rooms / f"{self.job['id']}.zip"), note=note, finished=time.time())
        if not note or not self.shapes:   # after a problem, keep the files so that it can be looked into
            self.gpu.tidy(room)
        print("Room ready.", note)


class ShapeProgress:
    """Turns the lines of sam3d/room_meshes.py into "Object 2 of 6: laptop"."""

    def __init__(self, tell):
        self.tell, self.todo, self.done, self.failed = tell, [], 0, []

    def line(self, line: str):
        if line.startswith("to do: "):
            self.todo = re.findall(r"\(\d+, '([^']*)'\)", line)
        elif self.done < len(self.todo) and line.startswith(self.todo[self.done] + ' {"id"'):
            if '"status": "ok"' not in line:
                self.failed.append(self._name(self.done))
            self.done += 1
        else:
            return
        if self.done < len(self.todo):
            text = f"Object {self.done + 1} of {len(self.todo)}: {self._name(self.done)}"
            self.tell(note=text)
            print(text)

    def _name(self, i):
        return self.todo[i].replace("_", " ")


def check_room(path: Path) -> str:
    """Make sure the zip holds a room; return which model found the objects."""
    try:
        with zipfile.ZipFile(path) as z:
            scene = json.loads(z.read("room_scene.json"))
        scene["objects"]
    except (zipfile.BadZipFile, KeyError, ValueError) as err:
        raise UserError("The room file is damaged. Try again.") from err
    return str(scene.get("twin", {}).get("source", {}).get("segmentation", ""))


# ---------- Web server, this computer only ----------
class Handler(BaseHTTPRequestHandler):
    jobs: Jobs = None
    problem: str = ""
    gpu_hours = None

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

    def do_GET(self):
        if not self._allowed():
            return
        path = urllib.parse.urlsplit(self.path).path
        if path == "/api/status":
            self._json({"helper": 1, "problem": self.problem, "gpu_hours": self.gpu_hours,
                        "mode": self.jobs.mode if self.jobs else "", "desk": bool(self.jobs and self.jobs.mode == "gpu" and self.jobs.gpu.sam3),
                        "shapes": bool(self.jobs and self.jobs.mode == "gpu" and self.jobs.shapes),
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
        elif path == "/":                # an old bookmark
            self.send_response(302)
            self.send_header("Location", PAGE)
            self.send_header("Content-Length", "0")
            self.end_headers()
        else:
            self._json({"error": "Not found."}, 404)

    def _refuse(self, text, code, left):
        """Say no to a photo. Windows can drop the answer if part of the photo is still unread, so read it away first."""
        self.connection.settimeout(5)
        left = min(left, 3 * MAX_PHOTO)
        try:
            while left > 0 and (part := self.rfile.read(min(left, 1 << 20))):
                left -= len(part)
        except OSError:
            pass
        self._json({"error": text}, code)

    def do_POST(self):
        self.close_connection = True
        length = self.headers.get("Content-Length") or "0"
        left = int(length) if length.isdecimal() else 0
        if not self._allowed():
            return
        # A custom header can't be sent by a plain form on another site.
        if self.path != "/api/photo" or self.headers.get("X-Room-Helper") != "1":
            return self._refuse("Not found.", 404, left)
        try:
            if not self.jobs:
                raise UserError(self.problem or "Kaggle is not connected.")
            size = int(self.headers.get("Content-Length") or 0)
            if not 0 < size <= MAX_PHOTO:
                raise UserError("The photo must be smaller than 40 MB.")
            data, left = self.rfile.read(size), 0
            if len(data) != size:
                raise UserError("The photo did not arrive completely. Try again.")
            self.jobs.add(data, desk=self.headers.get("X-Desk") == "1")
            self._json({"job": self.jobs.public()})
        except (UserError, ValueError) as err:
            self._refuse(str(err), 400, left)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = sys.platform != "win32"   # on Windows this would let two helpers share one port

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], ConnectionError):   # a closed tab is no problem worth showing
            super().handle_error(request, client_address)


def already_running(url: str) -> bool:
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url + "api/status", timeout=3) as r:
            return json.load(r).get("helper") == 1
    except (OSError, ValueError):
        return False


def start_frontend():
    """Start the page in frontend/ and return its process."""
    node, npm = shutil.which("node"), shutil.which("npm")
    if not node or not npm:
        raise UserError("Node.js was not found. Install it from https://nodejs.org/ (version 22.12 or newer), then start the simulator again.")
    vite = FRONTEND / "node_modules" / "vite" / "bin" / "vite.js"
    if not vite.is_file():
        print("First start: installing the page's packages. This takes a minute or two.")
        if subprocess.run([npm, "ci", "--no-audit", "--no-fund"], cwd=FRONTEND, stdin=subprocess.DEVNULL).returncode:
            raise UserError("The page's packages could not be installed. Check your internet connection and start the simulator again.")
    # Node directly, not through npm, so that stopping this process really stops the page's server.
    return subprocess.Popen([node, str(vite), "--clearScreen", "false", "--logLevel", "warn"], cwd=FRONTEND, stdin=subprocess.DEVNULL)


def open_page(wait_s: float = 60):
    """Open the page, and start it first if needed. Returns the process if it was started here.

    The page counts as up only when it reaches this helper, so another program on its port is never opened.
    """
    page = None
    if not already_running(PAGE):       # it may have been started by hand with `npm run dev`
        page = start_frontend()
        end = time.time() + wait_s
        while not already_running(PAGE):
            if page.poll() is not None or time.time() > end:
                page.terminate()
                raise UserError(f"The page at {PAGE} did not start. Another program may be using that address. The reason is above, if there is one.")
            time.sleep(0.3)
    print(f"\nSimulator: {PAGE}\nKeep this window open while you use it. Press Ctrl+C to stop.\n")
    webbrowser.open(PAGE)
    return page


def start_helper():
    """Answer the page's /api requests in the background. Returns False if the port is taken."""
    try:
        server = Server(("127.0.0.1", PORT), Handler)
    except OSError:
        print(f"Another program is using port {PORT}. Close it and start the simulator again.")
        return False
    gpu = LocalGpu()
    if gpu.installed() and "--kaggle" not in sys.argv:
        print("Checking your GPU setup...")
        if gpu.card:
            print(gpu_config.describe(gpu.card))
            if gpu.card["low_memory"]:
                print("Little GPU memory is free. Close games and other programs that use the GPU before you add a photo.")
        Handler.jobs = GpuJobs(gpu)
        print("Photos are turned into 3D on this PC's own GPU.",
              "" if Handler.jobs.shapes else "SAM 3D is not set up, so objects get simple shapes.")
    else:
        print("Checking your Kaggle sign-in...")
        try:
            kaggle = sign_in()
            Handler.gpu_hours = kaggle.gpu_hours_left()   # also proves that the key works
            Handler.jobs = Jobs(kaggle)
            print("Signed in to Kaggle.")
        except (Exception, SystemExit) as err:
            Handler.problem = str(err) if isinstance(err, UserError) else plain_error(err)
            print("Kaggle:", Handler.problem)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return True


def main():
    running = already_running(f"http://127.0.0.1:{PORT}/")
    if running:
        print("The helper is already running in another window.")
    elif not start_helper():
        return
    page = None
    try:
        page = open_page()
        while page or not running:      # nothing to keep open if both were running already
            time.sleep(1)
    except UserError as err:
        print(err)
    except KeyboardInterrupt:
        pass
    finally:
        if page:
            page.terminate()


if __name__ == "__main__":
    main()
