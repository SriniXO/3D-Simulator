"""A room -> the scene layout that assemble.py reads (called Phase 0, after an older notebook)."""
import json, shutil
from pathlib import Path

import numpy as np


CLOTH = {"cloth", "clothes", "towel", "blanket", "bedsheet", "shirt", "jacket", "apparel"}


def cloths(room_dir):
    """Ids of the things that the finder called a cloth. Its class "soft" also holds cushions, which are solid."""
    f = Path(room_dir) / "segmentation" / "instances.json"
    found = json.loads(f.read_text(encoding="utf-8"))["objects"] if f.is_file() else []
    return {o["id"] for o in found if o["class"] == "soft" and str(o.get("raw_label", "")).split(" (")[0] in CLOTH}


def chair_under(it, room):
    """The chair something lies in, or None. room_twin.py puts a hidden block on the chair and lets the thing rest on it."""
    kinds = {i["label"]: i["class"] for i in room["furniture"] + room["objects"]}
    if "rests_on" in it and kinds.get(it.get("support")) == "unseen support":
        return it["rests_on"] if kinds.get(it["rests_on"]) in ("chair", "armchair") else None
    if not any(f["label"] == it.get("support") and f.get("hidden") for f in room["furniture"]):
        return None
    x, _, z = it["position"]
    near = [(abs(c["position"][0] - x) + abs(c["position"][2] - z), c["label"]) for c in room["furniture"] + room["objects"]
            if c["class"] in ("chair", "armchair") and abs(c["position"][0] - x) < 0.5 and abs(c["position"][2] - z) < 0.5]
    return min(near)[1] if near else None


def room_to_phase0(room_dir, dst):
    """Adapter: write a room twin in the Phase 0 layout, so the stages below need no changes.

    A room stores the camera pose for a y-up camera; Phase 0 uses OpenCV (y down, z forward). The room frame
    (y up, floor at y = 0) is kept as the world frame, so meshes land in room_scene.json coordinates.
    """
    room_dir, dst = Path(room_dir), Path(dst)
    room = json.loads((room_dir / "room_scene.json").read_text())
    cam = room["twin"]["camera"]
    W_, H_ = cam["image_wh"]
    U, _, Vt = np.linalg.svd(np.array(cam["R_cam_to_room"], float))       # the file rounds to 3 decimals
    R = (U @ Vt) @ np.diag([1.0, -1.0, -1.0])
    t = np.array(cam["t_cam_to_room"], float)
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t
    instance = np.load(room_dir / "segmentation" / "masks.npz")["instance"]
    dz = np.load(room_dir / "depth" / "depth.npz")
    actors, used, cloth = [], {int(instance.max())}, cloths(room_dir)
    for it in room["furniture"] + room["objects"]:
        aid = int(it.get("mask_id") or 0)
        m = (instance == aid) if aid else np.zeros_like(instance, bool)
        if not m.any():                            # found from depth or added by room_twin.py: no mask, so it stays a box
            aid = max(used) + 1
            box, n_px = [0, 0, 0, 0], 0
        else:
            ys, xs = np.nonzero(m)
            box, n_px = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())], int(m.sum())
        used.add(aid)
        size = it["size"]
        w, h, l = (size[0], size[0], size[0]) if it.get("shape") == "sphere" else \
                  (size[0], size[1], size[0]) if it.get("shape") == "cylinder" else size
        pos = np.array(it["position"], float)
        actors.append({"id": aid, "label": it["class"].replace(" ", "_"), "room_label": it["label"], "pixels": n_px,
                       "bbox_xyxy": box, "position_world": it["position"],
                       "position_cam": [round(float(v), 3) for v in R.T @ (pos - t)],
                       "width_m": w, "height_m": h, "length_m": l, "yaw_deg": it.get("yaw") or 0.0,
                       "on_floor": bool(it.get("support", "floor") == "floor" and abs(pos[1]) < 0.02)})
        if not it.get("mounted") and (it.get("fixed_to") is None or "rests_on" in it):      # what it must touch (rooms before 2026-12-25: support)
            actors[-1]["rests_on"] = it.get("rests_on") or it.get("support") or ("floor" if abs(pos[1]) < 0.02 else None)
        if n_px >= 1500 and aid in cloth:          # smaller ones are scraps
            actors[-1]["cloth"] = True
        if it.get("fixed_to") or it.get("mounted"):
            actors[-1]["fixed_to"] = it.get("fixed_to") or "wall"
        if chair := chair_under(it, room):
            actors[-1]["in_chair"] = actors[-1]["rests_on"] = chair
    out = {"version": "0.1", "source_image": "image.png", "from": "room_scene.json",
           "camera": {"width": W_, "height": H_, "f_px": cam["f_px"], "cx": W_ / 2, "cy": H_ / 2},
           "ground_plane": {"from": "floor", "normal_cam": [float(v) for v in R[1]], "d": float(t[1]),
                            "camera_height_m": float(t[1])},
           "T_cam_to_world": T.tolist(), "actors": actors}
    shutil.rmtree(dst, ignore_errors=True)
    (dst / "segmentation").mkdir(parents=True); (dst / "depth").mkdir()
    shutil.copy(room_dir / "image.png", dst / "image.png")
    shutil.copy(room_dir / "segmentation" / "masks.npz", dst / "segmentation" / "masks.npz")
    np.savez_compressed(dst / "depth" / "depth.npz", depth=dz["depth"],
                        sky=dz["sky"] if "sky" in dz else np.zeros(dz["depth"].shape, bool))
    (dst / "scene.json").write_text(json.dumps(out, indent=2))
    return dst
