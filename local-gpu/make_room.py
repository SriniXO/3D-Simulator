"""One room photo -> room_scene.json and a zip, on this PC's own GPU (6 GB or more), no Kaggle.

  .venv\\Scripts\\python.exe make_room.py photo.jpg [--name desk] [--f35 26]

Same steps as room-reconstruction/room_twin_kaggle.ipynb with LOW_VRAM on, and Mask2Former or SAM 3. The depth stage is read out of that
notebook, the other two stages are the files in room-reconstruction/. One model at a time: each stage is its own process.
"""
import argparse, json, math, os, re, shutil, subprocess, sys, threading, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
(HERE / "tmp").mkdir(exist_ok=True)
os.environ.setdefault("HF_HOME", str(HERE / "cache" / "hf"))
os.environ.update({"TORCH_HOME": str(HERE / "cache" / "torch"),
                   "TMP": str(HERE / "tmp"), "TEMP": str(HERE / "tmp"), "PYTHONUTF8": "1", "MPLBACKEND": "Agg",
                   "HF_HUB_DISABLE_SYMLINKS_WARNING": "1", "HF_HUB_DISABLE_TELEMETRY": "1"})
import numpy as np
import gpu_config
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from PIL import ExifTags, Image, ImageOps

ap = argparse.ArgumentParser()
ap.add_argument("photo")
ap.add_argument("--name", default="")
ap.add_argument("--f35", type=float, default=0, help="35 mm-equivalent focal length; 0 = from the photo, else 30")
ap.add_argument("--process-res", type=int, default=504)
ap.add_argument("--finder", default="mask2former", choices=["mask2former", "sam3"],
                help="sam3 also finds small things such as laptops and bottles; needs HF_TOKEN for its first download")
ap.add_argument("--desk", action="store_true",
                help="close-up of a desk top with no floor in view: the desk top is the ground (needs --finder sam3)")
ap.add_argument("--no-word-list", action="store_true", help="don't let the AI suggest search words")
a = ap.parse_args()
if a.desk and a.finder != "sam3":
    ap.error("--desk needs --finder sam3")
os.environ["ROOM_DESK"] = "1" if a.desk else "0"

DEPTH_MODEL = "depth-anything/DA3METRIC-LARGE"
M2F_MODEL = "facebook/mask2former-swin-large-ade-panoptic"
name = a.name or Path(a.photo).stem
OUT = HERE / "runs" / f"{re.sub(r'[^A-Za-z0-9_-]+', '_', name)}_{time.strftime('%Y%m%d_%H%M%S')}"
OUT.mkdir(parents=True)


LOG = open(HERE / "room_log.txt", "a", encoding="utf-8", buffering=1)


def print(*parts, **_):
    """Every line goes to the screen and, with the time, to room_log.txt."""
    for line in " ".join(str(x) for x in parts).splitlines() or [""]:
        sys.stdout.write(line + "\n"); sys.stdout.flush()
        LOG.write(f"{time.strftime('%H:%M:%S')}  {line}\n")


def gpu_used_mb():
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True)
    return int(r.stdout.split()[0])


def stage(label, cmd):
    """Run one stage and note its time and the highest whole-GPU memory seen (Windows included)."""
    print(f"\n== {label}", flush=True)
    peak, stop = [gpu_used_mb()], threading.Event()

    def watch():
        while not stop.wait(0.5):
            peak.append(gpu_used_mb())
    th = threading.Thread(target=watch, daemon=True); th.start()
    t0 = time.time()
    try:
        p = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             encoding="utf-8", errors="replace")
        last = 0.0
        for line in p.stdout:                 # progress bars: one line every 5 s is enough
            if "%|" in line and "100%|" not in line and time.time() - last < 5:
                continue
            last = time.time() if "%|" in line else last
            if line.strip():
                print("  ", line.rstrip())
        if p.wait():
            raise SystemExit(f"{label} failed with exit code {p.returncode}")
    finally:
        stop.set(); th.join()
    res = {"seconds": round(time.time() - t0, 1), "gpu_before_gb": round(peak[0] / 1024, 2),
           "whole_gpu_peak_gb": round(max(peak) / 1024, 2)}
    print("  ", res, flush=True)
    return res


t_all = time.time()
print(f"==== New room from {Path(a.photo).name} ====")
gpu = gpu_config.detect()
print(gpu_config.describe(gpu) if gpu else "The graphics card could not be read; going on with the usual settings.")
nb = json.loads((REPO / "room-reconstruction" / "room_twin_kaggle.ipynb").read_text(encoding="utf-8"))
src = next(s for s in ("".join(c["source"]) for c in nb["cells"]) if s.startswith("%%writefile") and "depth_stage.py" in s[:80])
(HERE / "tmp" / "depth_stage.py").write_text(src.split("\n", 1)[1], encoding="utf-8")

# Photo and focal length, as in cell 5 of the notebook
img = Image.open(a.photo)
exif = {ExifTags.TAGS.get(k, k): v for k, v in img.getexif().get_ifd(0x8769).items()}
if a.f35 > 0:
    f35, source = a.f35, "override"
else:
    f35, source = exif.get("FocalLengthIn35mmFilm") or exif.get("FocalLenIn35mmFilm"), "exif_35mm"
    if not f35 or float(f35) < 1:
        f35, source = exif.get("FocalLength"), "exif_focal"
        if f35 is None:
            f35, source = 30.0, "default_30mm"
        elif float(f35) < 10:
            f35, source = float(f35) * 8.4, "exif_focal_x8.4"
f35 = float(f35)
img = ImageOps.exif_transpose(img).convert("RGB")
large = img                      # for looking closer at small things; more would only cost time
large.thumbnail((3840, 3840), Image.LANCZOS)
s = min(1.0, 1280 / max(img.size))
W, H = (int(round(img.width * s)) // 2 * 2, int(round(img.height * s)) // 2 * 2)
img = img.resize((W, H), Image.LANCZOS)
img.save(OUT / "image.png")
if large.width > 1.1 * W:        # SAM 3D takes small things from here; it is not in the finished room
    large.save(OUT / "large.jpg", quality=95)
f_px = f35 * math.hypot(W, H) / math.hypot(36, 24)
camera = {"width": W, "height": H, "f_px": f_px, "cx": W / 2, "cy": H / 2, "f35_mm": f35, "focal_source": source,
          "hfov_deg": math.degrees(2 * math.atan(W / (2 * f_px)))}
(OUT / "camera.json").write_text(json.dumps(camera, indent=2))
print(camera)

times = {}
times["depth"] = stage("Depth", [sys.executable, HERE / "tmp" / "depth_stage.py", "--image", OUT / "image.png",
                                 "--camera", OUT / "camera.json", "--out", OUT / "depth", "--model", DEPTH_MODEL,
                                 "--process-res", a.process_res])
# An AI looks at the photo and suggests search words. Only if its model was downloaded (see README.md); SAM 3's own list always works.
extra, LARGE = [], HERE / "tmp" / "large_photo.png"
if a.finder == "sam3" and not a.desk and not a.no_word_list and (not gpu or gpu["word_list"]) and any(
        Path(os.environ["HF_HOME"], "hub", "models--Qwen--Qwen3.5-2B", "snapshots").glob("*/*.safetensors")):
    try:
        large.save(LARGE)
        times["words"] = stage("Listing what is in the photo", [sys.executable, HERE / "scripts" / "word_list.py", "--image",
                                                                LARGE, "--out", OUT / "words.json"])
        extra = ["--words", OUT / "words.json", "--zoom", LARGE]
    except SystemExit as err:
        print(f"   {err}; going on with the fixed list")
times["segmentation"] = stage("Finding objects", [sys.executable, HERE / "scripts" / "sam3_finder.py" if a.finder == "sam3"
                                                  else REPO / "room-reconstruction" / "seg_indoor_stage.py",
                                                  "--image", OUT / "image.png", "--out", OUT / "segmentation",
                                                  "--backend", a.finder, "--m2f-model", M2F_MODEL, *extra])
if extra:                        # what was found while zooming in gets a name, and handles, buttons and the like are left out
    look = [sys.executable, HERE / "scripts" / "name_things.py", "--image", LARGE, "--found", OUT / "segmentation"]
    try:
        times["names"] = stage("Looking closer at small things", look)
    except SystemExit as err:
        print(f"   {err}; keeping only the sure finds, without names")
        stage("Keeping the sure finds", look + ["--no-ai"])
    LARGE.unlink(missing_ok=True)

t0 = time.time()
sys.dont_write_bytecode = True
sys.path.insert(0, str(REPO / "room-reconstruction"))
import room_twin
depth = np.load(OUT / "depth" / "depth.npz")["depth"]
masks = np.load(OUT / "segmentation" / "masks.npz")
seg = json.loads((OUT / "segmentation" / "instances.json").read_text())
scene = room_twin.build_room_twin(depth, camera, masks["semantic"], masks["instance"], seg["objects"],
                                  rgb=np.asarray(img), name=f"Room twin ({name})", cam_height_guess=1.4,
                                  default_ceiling=2.6, find_tall_furniture=True, drop_beyond_wall=True, max_room_m=10.0)
if a.desk:
    sys.path.insert(0, str(HERE / "scripts"))
    import desk_scene
    scene = desk_scene.rebuild(scene, depth, camera, masks["instance"], seg["objects"], np.asarray(img), log=print)
peak = {"depth": json.loads((OUT / "depth" / "depth_stats.json").read_text())["gpu_peak_gb"],
        "segmentation": seg["gpu_peak_gb"]}
scene["twin"]["source"] = {"image": "image.png", "segmentation": seg["backend"], "depth_model": DEPTH_MODEL,
                           "focal": {"f35_mm": f35, "source": source}, "gpu_peak_gb": peak, "made_on": "local GPU"}
(OUT / "room_scene.json").write_text(json.dumps(scene, indent=2))
times["room"] = {"seconds": round(time.time() - t0, 1)}

times["total_seconds"] = round(time.time() - t_all, 1)
(OUT / "local_run.json").write_text(json.dumps({"times": times, "model_peak_gb": peak}, indent=2))
zip_path = shutil.make_archive(str(OUT), "zip", OUT)

r = scene["room"]
print(f"\nRoom {r['width']} x {r['depth']} x {r['height']} m, reliable: {scene['twin']['room_extent']['reliable']}, "
      f"camera {scene['twin']['camera']['height_m']} m; overlap check ok: {scene['twin']['validation']['ok']}")
for n_ in scene["twin"]["notes"] + scene["twin"]["room_extent"]["warnings"]:
    print("  note:", n_)
for it in scene["furniture"] + scene["objects"]:
    print(f"  {it['label']:<18}{' x '.join(f'{v:.2f}' for v in it['size'])} m")
print(json.dumps({"times": times, "model_peak_gb": peak}, indent=2))
print("zip:", zip_path)
