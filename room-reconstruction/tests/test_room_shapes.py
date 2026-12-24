# Run: python room-reconstruction/tests/test_room_shapes.py [out.json]   (CPU only, NumPy, ~20 s)
"""Synthetic room that has the problems seen on real photos, rendered to depth + masks, then rebuilt:

  - a see-through chair (gaps in the back show the wall behind it)  -> box must not be too deep
  - a doorway to a second room with a cabinet and a bottle in it      -> left out, room ends at the wall
  - three bottles close together on a cabinet, a plate and a cup on a table -> on top, no overlaps
  - a sofa and a cushion on it
  - a TV on the back wall above a desk                                  -> fixed on the wall, not on the desk
  - one cabinet split into two masks (upper doors + the rest)           -> merged into one box
"""
import json, math, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import room_twin as rt

W, H, F = 640, 480, 500.0
CAM_H, PITCH = 1.4, -15.0
BIG = 99.0
# (name, class, xmin, xmax, ymin, ymax, zmin, zmax, solid parts or None = solid box)
chair_parts = [(-0.3, 0.2, 0.42, 0.47, -2.5, -2.0)] + \
              [(x, x + 0.04, 0.0, 0.42, z, z + 0.04) for x in (-0.3, 0.16) for z in (-2.5, -2.04)] + \
              [(x, x + 0.05, 0.47, 1.0, -2.5, -2.46) for x in (-0.3, -0.075, 0.15)] + [(-0.3, 0.2, 0.95, 1.0, -2.5, -2.46)]
OBJECTS = [
    ("chair 1", "chair", -0.3, 0.2, 0.0, 1.0, -2.5, -2.0, chair_parts),
    ("cabinet 1", "cabinet", -1.95, -0.95, 0.0, 0.9, -4.0, -3.55, None),
    ("bottle 1", "bottle", -1.62, -1.54, 0.9, 1.15, -3.82, -3.74, None),
    ("bottle 2", "bottle", -1.51, -1.43, 0.9, 1.12, -3.80, -3.72, None),
    ("bottle 3", "bottle", -1.40, -1.32, 0.9, 1.18, -3.83, -3.75, None),
    ("table 1", "table", 0.3, 1.3, 0.0, 0.75, -3.2, -2.6, [(0.3, 1.3, 0.71, 0.75, -3.2, -2.6)] +
        [(x, x + 0.05, 0.0, 0.71, z, z + 0.05) for x in (0.3, 1.25) for z in (-3.2, -2.65)]),
    ("plate 1", "plate", 0.45, 0.7, 0.75, 0.78, -2.95, -2.7, None),
    ("cup 1", "cup", 0.95, 1.04, 0.75, 0.85, -2.9, -2.81, None),
    ("sofa 1", "sofa", -1.7, -0.6, 0.0, 0.8, -3.3, -2.7, [(-1.7, -0.6, 0.0, 0.45, -3.3, -2.7), (-1.7, -0.6, 0.45, 0.8, -3.3, -3.12)]),
    ("cushion 1", "soft", -1.25, -0.95, 0.45, 0.75, -3.12, -2.97, None),
    ("monitor 1", "monitor", -0.6, 0.3, 1.3, 1.8, -4.0, -3.94, None),
    # second room, seen through the doorway in the back wall
    ("cabinet 2", "cabinet", 0.7, 1.3, 0.0, 0.9, -6.5, -6.1, None),
    ("bottle 4", "bottle", 0.95, 1.03, 0.9, 1.15, -6.35, -6.27, None),
]


def render():
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    d = np.stack([(u - W / 2) / F, -(v - H / 2) / F, -np.ones_like(u)], -1)
    p = math.radians(PITCH)
    Rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    dw = d @ Rx.T
    o = np.array([0.0, CAM_H, 0.0])
    t = np.full((H, W), np.inf); sem = np.zeros((H, W), np.uint8); inst = np.zeros((H, W), np.int32)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / dw

    def box_hit(b):
        x0, x1, y0, y1, z0, z1 = b
        lo = (np.array([x0, y0, z0]) - o) * inv; hi = (np.array([x1, y1, z1]) - o) * inv
        tn = np.nanmax(np.minimum(lo, hi), axis=-1); tf = np.nanmin(np.maximum(lo, hi), axis=-1)
        return np.where((tn <= tf) & (tf > 0), np.maximum(tn, 0), np.inf)

    def put(tt, s_val, i_val=0):
        nonlocal t, sem, inst
        ok = tt < t
        t = np.where(ok, tt, t); sem = np.where(ok, s_val, sem); inst = np.where(ok, i_val, inst)

    # room 1: x -2..2, z -4..(behind camera), ceiling 2.6; doorway x 0.6..1.4, y < 2.0 in the back wall
    put(box_hit((-BIG, BIG, -1, 0, -BIG, BIG)), 1)                      # floor
    put(box_hit((-BIG, BIG, 2.6, 3.6, -BIG, BIG)), 3)                   # ceiling
    for b in ((-3, -2, 0, 2.6, -8, 3), (2, 3, 0, 2.6, -8, 3),           # side walls
              (-2, 0.6, 0, 2.6, -4.1, -4.0), (1.4, 2, 0, 2.6, -4.1, -4.0), (0.6, 1.4, 2.0, 2.6, -4.1, -4.0),
              (-2, 2, 0, 2.6, -7.1, -7.0)):                             # back wall with a doorway, next room's wall
        put(box_hit(b), 2)
    masks = {}
    for k, (name, cls, x0, x1, y0, y1, z0, z1, parts) in enumerate(OBJECTS, start=1):
        hit = np.full((H, W), np.inf)
        for pb in (parts or [(x0, x1, y0, y1, z0, z1)]):
            hit = np.minimum(hit, box_hit(pb))
        put(hit, 0, k)
        masks[k] = box_hit((x0, x1, y0, y1, z0, z1)) < np.inf               # the mask covers gaps too
    # segmentation masks cover see-through gaps (only where the object's box is the first thing in view)
    for k, m in masks.items():
        name, cls, x0, x1, y0, y1, z0, z1, parts = OBJECTS[k - 1]
        if parts:
            front = box_hit((x0, x1, y0, y1, z0, z1))
            own = m & (front <= t + 1e-6) | (inst == k)
            gap = own & (inst != k) & (inst == 0)
            inst[gap] = k; sem[gap] = 0
    # the segmentation finds cabinet 1's upper part as a separate "cabinet" (as SAM 3 did on a real photo)
    k = [n for n, *_r in OBJECTS].index("cabinet 1") + 1
    rows = np.nonzero((inst == k).any(axis=1))[0]
    upper = (inst == k) & (np.arange(H)[:, None] < rows.min() + (rows.max() - rows.min()) // 3)
    inst[upper] = len(OBJECTS) + 1
    return (t * 1.0).astype(np.float32), sem, inst     # z-depth = t (ray z component is -1)


def main():
    depth, sem, inst = render()
    objs = [{"id": k, "class": c, "label": n, "score": 0.9} for k, (n, c, *_r) in enumerate(OBJECTS, start=1)
            if (inst == k).sum() > 0]
    objs.append({"id": len(OBJECTS) + 1, "class": "cabinet", "label": "cabinet 1 doors", "score": 0.8})
    depth = depth + np.random.default_rng(2).normal(0, 0.004, depth.shape).astype(np.float32) * depth
    cam = {"width": W, "height": H, "f_px": F, "cx": W / 2, "cy": H / 2}
    s = rt.build_room_twin(depth, cam, sem, inst, objs, name="Synthetic shapes test")
    by = {it["label"]: it for it in s["furniture"] + s["objects"]}
    checks = []
    CAB1 = ("cabinet 1", "cabinet 1 doors")     # after the merge one of the two names is kept

    def check(name, ok, info=""):
        checks.append(ok); print(("PASS" if ok else "FAIL") + f": {name} {info}")

    ch = by.get("chair 1")
    check("chair found", ch is not None)
    if ch:
        check("chair box not too deep (true 0.5 m)", ch["size"][2] <= 0.65 and ch["size"][0] <= 0.65, ch["size"])
    left = [b["label"] for b in s["twin"]["room_extent"]["left_out_behind_wall"]]
    check("next-room cabinet and bottle left out", {"cabinet 2", "bottle 4"} <= set(left), left)
    check("room depth ends at the back wall (4 m + 0.6 m behind camera)", s["room"]["depth"] <= 4.8, s["room"])
    check("room width about 4 m", 3.6 <= s["room"]["width"] <= 4.4, s["room"])
    for b in ("bottle 1", "bottle 2", "bottle 3"):
        o = by.get(b)
        check(f"{b} stands on cabinet 1", o is not None and o["support"] in CAB1 and
              abs(o["position"][1] - 0.9) < 0.05, o and (o["support"], o["position"]))
    for b in ("plate 1", "cup 1"):
        o = by.get(b)
        check(f"{b} stands on the table", o is not None and o["support"] == "table 1", o and (o["support"], o["position"]))
    o = by.get("cushion 1")
    check("cushion is on the sofa, not on the floor", o is not None and o["support"] == "sofa 1", o and o["support"])
    tv = by.get("monitor 1")
    check("TV fixed on the wall at its height", tv is not None and tv.get("mounted") == "wall" and
          abs(tv["position"][1] - 1.3) < 0.1, tv and (tv.get("mounted"), tv["position"]))
    check("cabinet 1 found once (its two masks merged)", len([k for k in by if k in CAB1]) == 1,
          [k for k in by if k.startswith("cabinet")])
    check("no overlaps left", s["twin"]["validation"]["ok"], s["twin"]["validation"])
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(s, indent=1))
    print(f"{sum(checks)}/{len(checks)} checks passed")
    return all(checks)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
