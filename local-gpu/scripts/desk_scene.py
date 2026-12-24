"""Rebuild the objects of a close-up desk scene at desk scale. Used by make_room.py --desk.

build_room_twin() gives the frame (desk top at y = 0, wall, camera), but its object rules are made for furniture:
things a few centimetres thick get dropped or distorted. Here each object is measured straight from its own points.
Check: .venv/Scripts/python.exe scripts/desk_scene.py runs/<run folder>   (prints, writes nothing)
"""
import json, sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "room-reconstruction"))
import room_twin as rt

MIN_PIXELS = 4000        # of a 1280 px wide photo: smaller pieces are scraps or cut off by the photo edge
# guessed weight range (kg) per kind; anything else uses the room builder's class table
MASS = {"laptop": (1.5, 2.6), "keyboard": (0.5, 1.0), "mouse": (0.08, 0.15), "calculator": (0.1, 0.25),
        "watch": (0.04, 0.08), "wallet": (0.08, 0.2), "book": (0.2, 0.8), "envelope": (0.03, 0.3),
        "cup": (0.05, 0.15), "phone stand": (0.08, 0.2), "earbuds case": (0.04, 0.07), "soft": (0.1, 0.5)}


def fit(P, cylinder, cam_xz):
    y0, y1 = np.percentile(P[:, 1], [2, 98])
    Q = P[:, [0, 2]]
    c = np.median(Q, axis=0)
    r = np.linalg.norm(Q - c, axis=1)
    Q = Q[r <= np.percentile(r, 98)]
    if cylinder:                                   # only the front is seen: round, so depth = width
        w = float(np.subtract(*np.percentile(Q[:, 0], [98, 2])))
        away = c - cam_xz; away /= np.linalg.norm(away)
        front = np.percentile((Q - cam_xz) @ away, 5)
        side = np.array([-away[1], away[0]])
        mid = cam_xz + away * (front + w / 2) + side * np.median((Q - cam_xz) @ side)
        return [w, y1 - y0], mid, 0.0, y0, y1
    best = None                                    # smallest rectangle, on trimmed extents
    for deg in np.arange(-45, 45, 1.0):
        u, v = rt._local(Q[:, 0], Q[:, 1], deg)
        (a0, a1), (b0, b1) = np.percentile(u, [1, 99]), np.percentile(v, [1, 99])
        if best is None or (a1 - a0) * (b1 - b0) < best[0]:
            best = ((a1 - a0) * (b1 - b0), deg, a0, a1, b0, b1)
    _, deg, a0, a1, b0, b1 = best
    x, z = rt._world((a0 + a1) / 2, (b0 + b1) / 2, deg)
    return [a1 - a0, y1 - y0, b1 - b0], np.array([x, z], float), float(deg), y0, y1


def rebuild(scene, depth, cam, instance, objects, rgb, log=print):
    c = scene["twin"]["camera"]
    P = rt.backproject(depth.astype(float), cam) @ np.array(c["R_cam_to_room"]).T + np.array(c["t_cam_to_room"])
    valid = (depth > 0.1) & (depth < 20) & ~rt.depth_edges(depth)
    cam_xz = np.array([c["position"][0], c["position"][2]])
    wall = min((w["at_m"] for w in scene["twin"]["walls"] if w["side"] == "zmin"), default=None)
    wall = None if wall is None else wall + cam_xz[1]
    dyn, skipped = [], []
    for ob in objects:
        m = rt.erode(instance == ob["id"]) & valid
        if ob["pixels"] < MIN_PIXELS or m.sum() < 500:
            skipped.append(ob["label"] + " (too small)"); continue
        if wall is not None and np.median(P[m][:, 2]) < wall - 0.05:
            skipped.append(ob["label"] + " (behind the wall)"); continue
        info = rt.class_info(ob["class"])
        cyl = info.get("shape") == "cylinder"
        size, xz, yaw, y0, y1 = fit(P[m], cyl, cam_xz)
        full = instance == ob["id"]
        cut = bool(full[:2].any() or full[-2:].any() or full[:, :2].any() or full[:, -2:].any())
        dyn.append({"label": ob["label"], "class": ob["class"], "material": info["material"],
                    "confidence": round(float(ob["score"]) * (0.8 if cut else 1), 2), "pixels": int(m.sum()),
                    "mask_id": int(ob["id"]), "cut_by_photo_edge": cut, "shape": "cylinder" if cyl else "box",
                    "size": [float(v) for v in size], "position": [float(xz[0]), float(y0), float(xz[1])],
                    "yaw": round(yaw, 1), "movable": True, "_top": float(y1),
                    "color": "#%02x%02x%02x" % tuple(int(v) for v in np.median(rgb[m].reshape(-1, 3), axis=0))})
    # Stack: an object rests on another one only if most of it is over it and it was seen at that height.
    dyn.sort(key=lambda o: o["position"][1])
    for i, o in enumerate(dyn):
        best = (0.0, "floor", None)
        for s in dyn[:i]:
            top = s["position"][1] + s["size"][1]
            if s["size"][1] < 0.06 and best[0] < top < o["position"][1] + 0.02 and \
                    rt.inside_frac(rt.obb(o), rt.obb(s)) >= 0.5:
                best = (top, s["label"], s)
        o["position"][1], o["support"] = best[0], best[1]
        o["size"][1] = max(o.pop("_top") - best[0], 0.01)
        if best[2]:
            o["_support_fp"] = rt.footprint(best[2])
    before = {o["label"]: np.array(o["position"]) for o in dyn}
    # the clean-up measures "further away" from the camera at x = z = 0
    for o in dyn:
        o["position"][0] -= cam_xz[0]; o["position"][2] -= cam_xz[1]
    rt.resolve_overlaps(dyn, [], log)
    overlaps = rt.find_overlaps(dyn, [])
    for o in dyn:
        o["position"][0] += cam_xz[0]; o["position"][2] += cam_xz[1]
        o["moved_m"] = round(float(np.linalg.norm(np.array(o["position"]) - before[o["label"]])), 3)
        info = dict(rt.class_info(o["class"]))
        lo, hi = MASS.get(o["class"], info["mass_range"])
        w, h, d = rt.obj_dims(o)
        vol = w * h * d * (np.pi / 4 if o["shape"] == "cylinder" else 1)
        o["mass"] = round(float(np.clip(info["density"] * vol, lo, hi)), 3)
        o["mass_source"] = f"guess for a {o['class']}, kept within {lo} to {hi} kg"
        o["friction"], o["restitution"] = info["friction"], info["restitution"]
        o["push_estimate"] = rt.push_estimate(o, w, h, d, info)
        o.pop("_support_fp", None)
        o["position"] = [round(float(v), 3) for v in o["position"]]
        o["size"] = [round(float(v), 3) for v in o["size"]]
    scene["objects"], scene["furniture"] = dyn, []
    tallest = max((o["position"][1] + rt.obj_dims(o)[1] for o in dyn), default=0.4)
    scene["room"]["height"] = round(max(0.7, tallest + 0.2), 2)
    tw = scene["twin"]
    tw["scene_type"] = "desk top"
    tw["notes"] = ["Close-up of a desk: the floor of this scene is the desk top."] + \
                  (["Left out: " + ", ".join(skipped) + "."] if skipped else [])
    tw["room_extent"]["warnings"] = [w for w in tw["room_extent"]["warnings"] if "very small" not in w]
    tw["validation"] = {"overlaps_after_cleanup": [list(o) for o in overlaps], "ok": not overlaps}
    return scene


if __name__ == "__main__":
    from PIL import Image
    D = Path(sys.argv[1])
    s = json.loads((D / "room_scene.json").read_text())
    s = rebuild(s, np.load(D / "depth" / "depth.npz")["depth"], json.loads((D / "camera.json").read_text()),
                np.load(D / "segmentation" / "masks.npz")["instance"],
                json.loads((D / "segmentation" / "instances.json").read_text())["objects"],
                np.asarray(Image.open(D / "image.png").convert("RGB")))
    for o in s["objects"]:
        print(f"{o['label']:<14}{str(o['size']):<24}at {str(o['position']):<26}yaw {o['yaw']:>6} on {o['support']:<11}"
              f"{o['mass']:>6} kg  moved {o['moved_m']}")
    print(s["twin"]["notes"], s["twin"]["validation"], s["room"])
