# Run: python room-reconstruction/tests/test_on_walls.py   (CPU only, NumPy, a few seconds)
"""A calendar over a sofa hangs on the wall, and a roll and a small thing on a window ledge stay on the ledge.
A window is a flat panel on its wall, although the depth on its glass is wrong."""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_room_shapes as t

t.OBJECTS = [
    ("sofa 1", "sofa", -0.6, 1.2, 0.0, 0.85, -3.98, -3.2, [(-0.6, 1.2, 0.0, 0.45, -3.98, -3.2), (-0.6, 1.2, 0.45, 0.85, -3.98, -3.8)]),
    ("calendar 1", "calendar", 0.2, 0.8, 0.95, 1.7, -4.0, -3.98, None),
    ("ledge 1", "ledge", -1.95, -0.85, 0.72, 0.76, -4.0, -3.85, None),
    ("roll 1", "roll", -1.7, -1.2, 0.76, 0.82, -3.96, -3.88, None),
    ("small thing 1", "small thing", -1.05, -0.93, 0.76, 0.84, -3.95, -3.87, None),
    ("cabinet 1", "cabinet", 1.4, 1.95, 0.0, 0.9, -4.0, -3.55, None),      # the drawing code expects one
]


def main():
    depth, sem, inst = t.render()
    objs = [{"id": k, "class": c, "label": n, "score": 0.9} for k, (n, c, *_r) in enumerate(t.OBJECTS, start=1)]
    v, u = np.mgrid[0:t.H, 0:t.W] + 0.5                 # the window: x -1.8 to -1.1, y 0.9 to 1.7 on the back wall
    ray, p = np.stack([(u - t.W / 2) / t.F, -(v - t.H / 2) / t.F, -np.ones_like(u)], -1), math.radians(t.PITCH)
    ray = ray @ np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]]).T
    hit = ray * (-4.0 / ray[..., 2:]) + [0, t.CAM_H, 0]
    pane = (inst == 0) & (hit[..., 0] > -1.8) & (hit[..., 0] < -1.1) & (hit[..., 1] > 0.9) & (hit[..., 1] < 1.7)
    inst[pane], depth[pane], sem[pane] = 99, depth[pane] * 1.3, 2
    objs.append({"id": 99, "class": "window", "label": "window 1", "score": 0.9})
    cam = {"width": t.W, "height": t.H, "f_px": t.F, "cx": t.W / 2, "cy": t.H / 2}
    s = t.rt.build_room_twin(depth, cam, sem, inst, objs, name="Walls test")
    by = {it["label"]: it for it in s["furniture"] + s["objects"]}
    cal, roll, ledge, small = by.get("calendar 1"), by.get("roll 1"), by.get("ledge 1"), by.get("small thing 1")
    win = by.get("window 1")
    pair = [dict(id=k, label=f"{c} {k}", shape="box", position=[0.0, 0.0, 0.0], size=[z, 0.1, z], yaw=0, pixels=99, **{"class": c})
            for c in ("small thing", "bag") for k, z in ((1, 0.3), (2, 0.1))]
    t.rt.merge_duplicates([], pair, [], lambda *_a: None)
    left = [p["class"] for p in pair]
    win2 = dict(win, position=[-1.4, 0.8, win["position"][2]], size=[1.0, 0.8, 0.012])       # a window right above the ledge
    shelf = dict(ledge, position=[-1.4, 0.72, win["position"][2] + 0.08], size=[1.0, 0.04, 0.15])
    front = dict(cal, label="thing at window", position=[-1.4, 1.0, win["position"][2] + 0.02], size=[0.3, 0.4, 0.03])
    t.rt.add_links([win2, shelf, front], [])
    links = {i["label"]: i.get("fixed_to") for i in (win2, shelf, front)}
    checks = [("calendar hangs on the wall", cal is not None and cal.get("mounted") == "wall" and abs(cal["position"][1] - 0.95) < 0.12),
              ("ledge at its height, not a block from the floor", ledge is not None and abs(ledge["position"][1] - 0.72) < 0.08 and ledge["size"][1] < 0.15),
              ("roll lies on the ledge", roll is not None and roll.get("support") == "ledge 1"),
              ("small thing lies on the ledge", small is not None and small.get("support") == "ledge 1"),
              ("two small things are never merged, two bags still are", left.count("small thing") == 2 and left.count("bag") == 1),
              ("window is flat on its wall, in its place", win is not None and win["size"][2] < 0.03 and abs(win["size"][0] - 0.7) < 0.06
               and abs(win["size"][1] - 0.8) < 0.06 and abs(win["position"][1] - 0.9) < 0.06 and win["position"][2] < ledge["position"][2]),
              ("the window is in the wall, a calendar elsewhere hangs on the wall", win.get("fixed_to") == "wall" and cal.get("fixed_to") == "wall"),
              ("things on the ledge rest on the ledge, not on the wall", roll.get("rests_on") == small.get("rests_on") == "ledge 1" and "fixed_to" not in small),
              ("the ledge belongs to the window above it, not to the wall", links["ledge 1"] == "window 1"),
              ("a curtain-like thing in front of the window is fixed to the window", links["thing at window"] == "window 1"),
              ("the sofa rests on the floor", by["sofa 1"].get("rests_on") == "floor"),
              ("no made-up block", not any("unseen" in k for k in by)), ("no overlaps", s["twin"]["validation"]["ok"])]
    for name, ok in checks:
        print("PASS" if ok else "FAIL", name)
    print({k: (v["size"], v["position"], v.get("support")) for k, v in by.items()})
    return all(ok for _n, ok in checks)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
