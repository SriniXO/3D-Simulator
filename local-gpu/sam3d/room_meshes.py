"""Make SAM 3D meshes for the objects of a room on a 6 GB GPU.

usage: room_meshes.py <room .zip> <out folder> [--labels chair] [--max_actors 1] [--steps 25] [--limit_gb 5.0]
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
ap.add_argument("--limit_gb", type=float, default=5.0, help="hard cap: going over it is an error, never a silent spill to RAM")
a = ap.parse_args()
t_all = time.time()

import numpy as np
from PIL import Image
import lowmem, torch
from adapter import room_to_phase0
from pytorch3d.transforms import quaternion_to_matrix
from sam3d_objects.data.dataset.tdfy.transforms_3d import compose_transform

total = torch.cuda.get_device_properties(0).total_memory / 2**30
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
pointmap = torch.from_numpy(P * np.array([-1, -1, 1], np.float32))      # PyTorch3D camera frame

labels = set(filter(None, a.labels.split(",")))
one_each = {x["id"]: x for x in reversed(scene["actors"])}.values()      # a sofa and its back are one object in the photo
todo = sorted((x for x in one_each if (not labels or x["label"] in labels) and x["pixels"] >= a.min_pixels),
              key=lambda x: -x["pixels"])[: a.max_actors]
print("in the room:", [(x["id"], x["label"], x["pixels"]) for x in scene["actors"]])
print("to do:", [(x["id"], x["label"]) for x in todo], flush=True)

here = Path.home() / "sam3d" / "ckpt"
pipe = lowmem.LowMemPipeline(here / "raw", here / "parts", steps=a.steps)
obj = work / "objects"; obj.mkdir()
results = []
for act in todo:
    t = time.time(); pipe.stats = {}
    try:
        rgba = np.concatenate([rgb, ((instance == act["id"]) * 255).astype(np.uint8)[..., None]], -1)
        o = pipe.run(rgba, None, a.seed, with_mesh_postprocess=False, with_texture_baking=False, use_vertex_color=True,
                     pointmap=pointmap, decode_formats=["mesh"])
        rm = o["raw_mesh"]
        scl = o["scale"].float().cpu().expand(-1, 3) if o["scale"].shape[-1] == 1 else o["scale"].float().cpu()
        quat, trans = o["rotation"].float().cpu(), o["translation"].float().cpu()
        tfm = compose_transform(scale=scl, rotation=quaternion_to_matrix(quat), translation=trans)
        v = tfm.transform_points(torch.from_numpy(rm["vertices"]).float()[None])[0].numpy()
        np.savez_compressed(obj / f"actor_{act['id']:02d}.npz", verts_cam=(v * [-1, -1, 1]).astype(np.float32),
                            faces=rm["faces"], colors=rm["colors"], verts_local=rm["vertices"],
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
