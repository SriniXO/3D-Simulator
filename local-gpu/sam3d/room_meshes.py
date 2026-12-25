"""Make SAM 3D meshes for the objects of a room on a GPU with 6 GB or more.

usage: room_meshes.py <room .zip> <out folder> [--labels chair] [--max_actors 1] [--steps 25] [--limit_gb 5.0]

Without --limit_gb the limit follows the graphics card and the memory that is free (../gpu_config.py).
"""
import argparse, json, shutil, subprocess, sys, tempfile, time, traceback, zipfile
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("room"); ap.add_argument("out")
ap.add_argument("--labels", default="")
ap.add_argument("--max_actors", type=int, default=6)
ap.add_argument("--min_pixels", type=int, default=1500)
ap.add_argument("--steps", type=int, default=25)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--keep_neighbours", action="store_true", help="give SAM 3D the photo as it is, with the things around each object")
ap.add_argument("--limit_gb", type=float, default=0, help="0 = by graphics card. A hard cap: going over it is an error, never a silent spill to RAM")
a = ap.parse_args()
t_all = time.time()

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage
import looks, lowmem, torch
from adapter import room_to_phase0
from pytorch3d.transforms import quaternion_to_matrix
from sam3d_objects.data.dataset.tdfy.transforms_3d import compose_transform

sys.path.append(str(Path(__file__).resolve().parents[1]))
import gpu_config
total = torch.cuda.get_device_properties(0).total_memory / 2**30
if not a.limit_gb:
    a.limit_gb = gpu_config.shape_limit_gb(total, torch.cuda.mem_get_info()[0] / 2**30)
print(f"GPU: {torch.cuda.get_device_name(0)}, {total:.1f} GB, limit {a.limit_gb:.1f} GB", flush=True)
torch.cuda.set_per_process_memory_fraction(min(1.0, a.limit_gb / total))
out = Path(a.out); work = out / "work"
shutil.rmtree(work, ignore_errors=True); work.mkdir(parents=True)
with zipfile.ZipFile(a.room) as z:
    z.extractall(work / "room")
p0 = room_to_phase0(next((work / "room").rglob("room_scene.json")).parent, work / "p0")
scene = json.loads((p0 / "scene.json").read_text()); cam = scene["camera"]
rgb = np.array(Image.open(p0 / "image.png").convert("RGB")); H, W = rgb.shape[:2]
instance = np.load(p0 / "segmentation" / "masks.npz")["instance"]
dz = np.load(p0 / "depth" / "depth.npz"); Z, sky = dz["depth"].astype(np.float32), dz["sky"]
uu, vv = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
P = np.stack([(uu - cam["cx"]) * Z / cam["f_px"], (vv - cam["cy"]) * Z / cam["f_px"], Z], -1)
P[sky | ~np.isfinite(Z) | (Z <= 0.1)] = np.nan

labels = set(filter(None, a.labels.split(",")))
one_each = {x["id"]: x for x in reversed(scene["actors"])}.values()      # a sofa and its back are one object in the photo
todo = sorted((x for x in one_each if (not labels or x["label"] in labels) and x["pixels"] >= a.min_pixels
               and x["label"] != "ledge"),
              key=lambda x: -x["pixels"])
todo = [x for x in todo if not (x.get("cloth") and x.get("rests_on"))]      # assemble.py lays a cloth over what is under it
real = [x["id"] for x in todo if x["label"] not in looks.FLAT][: a.max_actors]      # flat ones need no AI, so they take nobody's place
todo = [x for x in todo if x["label"] in looks.FLAT or x["id"] in real]
print("in the room:", [(x["id"], x["label"], x["pixels"]) for x in scene["actors"]])
print("to do:", [(x["id"], x["label"]) for x in todo], flush=True)

SMALL = 400      # pixels: SAM 3D sees 518 per side, so bigger things gain nothing from a sharper photo
OPEN = {"chair", "armchair", "stool", "bench", "sofa", "bed", "table", "shelf"}      # you can see through or past parts of these


def alone(aid):
    """The photo, mask and points for one object without the things around it.

    SAM 3D sees a square of the photo around the object, not only the object. A bag in a chair came out with a
    chair-coloured shell. So other objects become grey, and a strip that something nearer covers in the middle of this
    object (a chair's arm across the bag) is filled in from both sides. Not for OPEN things: their gaps would be filled."""
    own = instance == aid
    own_z = np.median(Z[own])
    others, front = np.zeros_like(own), np.zeros_like(own)
    for j in np.unique(instance):
        if j not in (0, aid):
            m = instance == j
            others |= m
            if np.median(Z[m]) < 1.1 * own_z:
                front |= m
    k = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
    grow = lambda m, n: cv2.dilate(m.astype(np.uint8), k(n)).astype(bool)
    pic, pts, mask = rgb.copy(), P.copy(), own.copy()
    ys, xs = np.nonzero(own)
    reach = max(3, int(0.35 * min(np.ptp(ys), np.ptp(xs)))) | 1
    y0, y1, x0, x1 = max(ys.min() - reach, 0), ys.max() + reach, max(xs.min() - reach, 0), xs.max() + reach
    part = own[y0:y1, x0:x1].astype(np.uint8)
    pad = cv2.copyMakeBorder(part, reach, reach, reach, reach, cv2.BORDER_CONSTANT)
    closed = cv2.morphologyEx(pad, cv2.MORPH_CLOSE, k(reach))[reach:-reach, reach:-reach].astype(bool)
    hole = np.zeros_like(own)
    hole[y0:y1, x0:x1] = closed & ~own[y0:y1, x0:x1] & grow(front, 5)[y0:y1, x0:x1]
    # pixels at the edge carry the neighbour's colour, so they and the hole get the colour from further inside
    inner = own & ~grow(others, 13)
    if inner.sum() > 0.3 * own.sum():
        _, (iy, ix) = ndimage.distance_transform_edt(~inner, return_indices=True)
        fill = hole | (own & grow(others, 9))
        pic[fill] = cv2.medianBlur(rgb, 7)[iy[fill], ix[fill]]
        z = Z[iy[hole], ix[hole]]
        pts[hole] = np.stack([(uu[hole] - cam["cx"]) * z / cam["f_px"], (vv[hole] - cam["cy"]) * z / cam["f_px"], z], -1)
        mask |= hole
    gone = grow(others, 5) & ~mask
    pic[gone] = 128
    pts[gone] = np.nan
    return pic, mask, pts


big = next((work / "room").rglob("large.jpg"), None)
big = np.array(Image.open(big).convert("RGB")) if big else None


def pixels(mask):
    ys, xs = np.nonzero(mask)
    return max(np.ptp(ys), np.ptp(xs)) + 1


here = Path.home() / "sam3d" / "ckpt"
pipe = lowmem.LowMemPipeline(here / "raw", here / "parts", steps=a.steps)
obj = work / "objects"; obj.mkdir()
results = []
for act in todo:
    t = time.time(); pipe.stats = {}
    try:
        if act["label"] in looks.FLAT:      # no AI needed: a thin panel with the photo on it
            T = np.array(scene["T_cam_to_world"])
            v, f, c = looks.panel(rgb, instance == act["id"], P, cam, T[1, :3], plane=looks.on_wall(act, T) if act["label"] == "window" else None)
            np.savez_compressed(obj / f"actor_{act['id']:02d}.npz", verts_cam=v, faces=f, colors=c)
            results.append({"id": act["id"], "status": "ok", "seconds": round(time.time() - t, 1), "faces": len(f), "stages": {}})
            print(act["label"], json.dumps(results[-1]), flush=True)
            continue
        pic, mask, pts = (rgb, instance == act["id"], P) if a.keep_neighbours or act["label"] in OPEN else alone(act["id"])
        if big is not None and pixels(mask) < SMALL:
            pic, mask, pts = looks.sharper(pic, mask, pts, rgb, big)
            print(f"  #{act['id']} {act['label']}: cut from the larger photo, {pic.shape[1] / W:.2f} times the pixels per side", flush=True)
        rgba = np.concatenate([pic, (mask * 255).astype(np.uint8)[..., None]], -1)
        o = pipe.run(rgba, None, a.seed, with_mesh_postprocess=False, with_texture_baking=False, use_vertex_color=True,
                     pointmap=torch.from_numpy(pts * np.array([-1, -1, 1], np.float32)),      # PyTorch3D camera frame
                     decode_formats=["mesh"])
        rm = o["raw_mesh"]
        scl = o["scale"].float().cpu().expand(-1, 3) if o["scale"].shape[-1] == 1 else o["scale"].float().cpu()
        quat, trans = o["rotation"].float().cpu(), o["translation"].float().cpu()
        tfm = compose_transform(scale=scl, rotation=quaternion_to_matrix(quat), translation=trans)
        v = tfm.transform_points(torch.from_numpy(rm["vertices"]).float()[None])[0].numpy()
        np.savez_compressed(obj / f"actor_{act['id']:02d}.npz", verts_cam=(v * [-1, -1, 1]).astype(np.float32),
                            faces=rm["faces"], colors=looks.like_photo(rm["colors"], rgb[instance == act["id"]]), verts_local=rm["vertices"],
                            rotation=quat.numpy(), translation=trans.numpy(), scale=scl.numpy())
        results.append({"id": act["id"], "status": "ok", "seconds": round(time.time() - t, 1), "faces": len(rm["faces"]),
                        "peak_gpu_gb": max(s["peak_gb"] for s in pipe.stats.values() if isinstance(s, dict)), "stages": pipe.stats})
    except torch.cuda.OutOfMemoryError as e:
        results.append({"id": act["id"], "status": "oom", "error": str(e)[:300], "stages": pipe.stats})
        pipe.free()
    except Exception as e:
        traceback.print_exc()
        results.append({"id": act["id"], "status": "failed", "error": repr(e)[:300], "stages": pipe.stats})
        pipe.free()
    print(act["label"], json.dumps(results[-1]), flush=True)
done = {x["id"] for x in todo}
(obj / "objects_results.json").write_text(json.dumps({"results": results, "dtype": "float16", "steps": a.steps,
                                                      "skipped": [x["id"] for x in scene["actors"] if x["id"] not in done]}, indent=2))
del pipe; torch.cuda.empty_cache()
import assemble
res = out / "result"; shutil.rmtree(res, ignore_errors=True); res.mkdir()
_, report = assemble.assemble(p0, work / "body", obj, res, max_faces=60000)
shutil.copy(obj / "objects_results.json", res); shutil.copy(p0 / "image.png", res)
for aid, lab, info in report:
    print(aid, lab, info["source"], "outline match", info.get("mask_iou"))
print(f"RUN_DONE in {time.time() - t_all:.0f}s")
