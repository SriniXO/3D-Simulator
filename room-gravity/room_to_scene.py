"""
room_to_scene.py: turn a single room photo's depth map + object masks into a physics scene
that index.html (Room Gravity Lab) can load.

Inputs (what the Phase 0 notebook already produces, or close to it):
  - depth: HxW numpy array of *metric* depth in meters (e.g. Depth Anything metric / DA3 Metric)
  - intrinsics: fx, fy, cx, cy in pixels (or just a horizontal field of view guess)
  - masks: one boolean HxW mask per object (e.g. from SAM), each with a class name and a label.
           Include one mask with class "floor" so the floor plane (= gravity direction) can be found.

Output: scene JSON in the same format as sample_room.json.

What a single photo can and can't tell us:
  - Position and visible size: yes (from depth).
  - Thickness away from the camera: only the front surface is seen, so it is guessed.
  - Mass / friction: no. They come from the class name (see MATERIALS in index.html).

Use from Python / Colab:
    from room_to_scene import build_scene
    scene = build_scene(depth, (fx, fy, cx, cy), [("mug", "mug 1", mask1), ("floor", "floor", floor_mask), ...])
    json.dump(scene, open("room_scene.json", "w"), indent=2)

Or from the command line, with masks saved as PNGs named  <class>__<label>.png :
    python room_to_scene.py --depth depth.npy --hfov 70 --masks masks_dir --out room_scene.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

CYLINDER_CLASSES = {"mug", "cup", "bottle", "vase", "candle", "plant", "lamp", "can", "glass"}
SPHERE_CLASSES = {"ball"}
TABLE_CLASSES = {"table", "desk", "coffee table", "dining table"}
SHELF_CLASSES = {"shelf", "bookshelf", "bookcase"}
SOLID_FURNITURE = {"cabinet", "sofa", "couch", "bed", "chair", "dresser", "tv stand", "counter", "ledge"}
FLOOR_CLASSES = {"floor", "ground", "rug", "carpet"}


def intrinsics_from_hfov(width: int, height: int, hfov_deg: float):
    fx = (width / 2) / math.tan(math.radians(hfov_deg) / 2)
    return fx, fx, width / 2, height / 2


def backproject(depth: np.ndarray, K) -> np.ndarray:
    """HxW depth -> HxWx3 points in a y-up camera frame (x right, y up, camera looks along -z)."""
    fx, fy, cx, cy = K
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    x = (u - cx) * depth / fx
    y = (v - cy) * depth / fy
    return np.stack([x, -y, -depth], axis=-1)


def erode(mask: np.ndarray, r: int = 2) -> np.ndarray:
    """Shrink a mask a little so depth 'bleeding' at object edges doesn't stretch the boxes."""
    m = mask.copy()
    for _ in range(r):
        m[1:, :] &= m[:-1, :]; m[:-1, :] &= m[1:, :]
        m[:, 1:] &= m[:, :-1]; m[:, :-1] &= m[:, 1:]
    return m if m.sum() > 30 else mask


def floor_alignment(floor_pts: np.ndarray):
    """Fit a plane to floor points; return (R, t) mapping camera-frame points into a frame
    where the floor is y = 0 and y points up (i.e. against gravity)."""
    c = np.median(floor_pts, axis=0)
    _, _, vt = np.linalg.svd(floor_pts - floor_pts.mean(axis=0), full_matrices=False)
    n = vt[2]
    if n[1] < 0:            # make the normal point up (towards where the camera is)
        n = -n
    # Rotation taking n to +y (Rodrigues).
    up = np.array([0.0, 1.0, 0.0])
    v = np.cross(n, up); s = np.linalg.norm(v); cth = float(n @ up)
    if s < 1e-8:
        R = np.eye(3)
    else:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R = np.eye(3) + vx + vx @ vx * ((1 - cth) / s**2)
    c_r = R @ c
    t = np.array([-c_r[0], -(R @ floor_pts.T).T[:, 1].mean(), -c_r[2]])
    return R, t


def extent(pts: np.ndarray, lo=2, hi=98):
    a = np.percentile(pts, lo, axis=0)
    b = np.percentile(pts, hi, axis=0)
    return a, b


def build_scene(depth: np.ndarray, K, masks, room_height: float = 2.8, name: str = "Reconstructed room"):
    """masks: list of (class_name, label, bool HxW array)."""
    P = backproject(depth.astype(np.float64), K)
    valid = np.isfinite(depth) & (depth > 0.05)

    floor = [m for c, _, m in masks if c.lower() in FLOOR_CLASSES]
    if floor:
        fm = np.any(np.stack(floor), axis=0) & valid
        R, t = floor_alignment(P[fm])
    else:
        # No floor mask: assume a level camera 1.5 m above the floor.
        R, t = np.eye(3), np.array([0.0, 1.5, 0.0])
        fm = None

    def to_room(pts):
        return pts @ R.T + t

    furniture, objects = [], []
    for cls, label, mask in masks:
        c = cls.lower()
        if c in FLOOR_CLASSES:
            continue
        m = erode(mask.astype(bool)) & valid
        if m.sum() < 20:
            continue
        pts = to_room(P[m])
        a, b = extent(pts)
        w, h, d = (b - a)
        # Only the front surface is visible, so the depth extent is too thin. Guess thickness.
        d = max(d, 0.6 * w if c not in SHELF_CLASSES else 0.3)
        cx_, cz_ = (a[0] + b[0]) / 2, b[2] - d / 2    # front surface is at max z; extend away from camera
        bottom = max(a[1], 0.0)
        if c in TABLE_CLASSES or c in SHELF_CLASSES or c in SOLID_FURNITURE:
            item = {"label": label, "kind": "table" if c in TABLE_CLASSES else "shelf" if c in SHELF_CLASSES else "box",
                    "size": [round(w, 3), round(b[1], 3), round(d, 3)], "position": [round(cx_, 3), 0, round(cz_, 3)], "yaw": 0}
            if c in SOLID_FURNITURE:   # e.g. a wall ledge doesn't stand on the floor
                item["size"][1] = round(b[1] - bottom, 3)
                item["position"][1] = round(bottom, 3)
            furniture.append(item)
        else:
            if c in SPHERE_CLASSES:
                shape, size = "sphere", [round(max(w, h), 3)]
            elif c in CYLINDER_CLASSES:
                shape, size = "cylinder", [round(w, 3), round(h, 3)]
            else:
                shape, size = "box", [round(w, 3), round(h, 3), round(max(d, 0.01), 3)]
            objects.append({"label": label, "class": c, "shape": shape, "size": size,
                            "position": [round(cx_, 3), round(bottom, 3), round(cz_, 3)]})

    # Shelves: boards at the heights where objects inside them rest (+ a bottom board).
    for f in furniture:
        if f["kind"] != "shelf":
            continue
        x0, x1 = f["position"][0] - f["size"][0] / 2, f["position"][0] + f["size"][0] / 2
        z0, z1 = f["position"][2] - f["size"][2] / 2, f["position"][2] + f["size"][2] / 2
        heights = sorted(o["position"][1] for o in objects
                         if x0 < o["position"][0] < x1 and z0 - 0.1 < o["position"][2] < z1 + 0.1)
        boards = [0.05]
        for y in heights:
            if y > 0.1 and all(abs(y - bb) > 0.05 for bb in boards):
                boards.append(round(y, 3))
        f["boards"] = boards

    # Snap each object onto the surface below it (table top, shelf board, ledge or floor),
    # so depth noise doesn't leave things floating or sunk into furniture.
    def surfaces():
        yield 0.0, None
        for f in furniture:
            x, _, z = f["position"]; w, h, d = f["size"]
            fp = (x - w / 2, x + w / 2, z - d / 2, z + d / 2)
            if f["kind"] == "shelf":
                for bb in f["boards"]:
                    yield bb, fp
                yield h, fp
            else:
                yield f["position"][1] + h, fp

    for o in objects:
        x, y, z = o["position"]
        best = 0.0
        for sy, fp in surfaces():
            inside = fp is None or (fp[0] <= x <= fp[1] and fp[2] - 0.1 <= z <= fp[3] + 0.1)
            if inside and sy <= y + 0.08 and sy > best:
                best = sy
        o["position"][1] = round(best, 3)

    # Room box around everything seen on the floor.
    pts = to_room(P[fm]) if fm is not None else to_room(P[valid])
    a, b = extent(pts, 1, 99)
    width = float(max(abs(a[0]), abs(b[0])) * 2 + 0.4)
    depth_ = float(max(abs(a[2]), abs(b[2])) * 2 + 0.4)
    return {
        "name": name,
        "units": "meters, y is up, floor at y = 0. Positions are the bottom-center of each item.",
        "room": {"width": round(width, 2), "depth": round(depth_, 2), "height": room_height},
        "furniture": furniture,
        "objects": objects,
    }


def _load_mask(path: Path) -> np.ndarray:
    if path.suffix == ".npy":
        return np.load(path).astype(bool)
    from PIL import Image
    return np.array(Image.open(path).convert("L")) > 127


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--depth", required=True, help=".npy metric depth map (meters)")
    ap.add_argument("--masks", required=True, help="folder of <class>__<label>.png (or .npy) masks")
    ap.add_argument("--hfov", type=float, default=70, help="horizontal field of view in degrees (if no intrinsics)")
    ap.add_argument("--K", type=float, nargs=4, metavar=("FX", "FY", "CX", "CY"), help="camera intrinsics in pixels")
    ap.add_argument("--out", default="room_scene.json")
    args = ap.parse_args()

    depth = np.load(args.depth)
    K = args.K or intrinsics_from_hfov(depth.shape[1], depth.shape[0], args.hfov)
    masks = []
    for p in sorted(Path(args.masks).iterdir()):
        if p.suffix.lower() in (".png", ".jpg", ".npy") and "__" in p.stem:
            cls, label = p.stem.split("__", 1)
            masks.append((cls.replace("_", " "), label.replace("_", " "), _load_mask(p)))
    scene = build_scene(depth, K, masks)
    Path(args.out).write_text(json.dumps(scene, indent=2))
    print(f"wrote {args.out}: {len(scene['furniture'])} furniture, {len(scene['objects'])} objects")


if __name__ == "__main__":
    main()
