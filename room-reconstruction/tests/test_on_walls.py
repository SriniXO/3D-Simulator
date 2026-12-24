# Run: python room-reconstruction/tests/test_on_walls.py   (CPU only, NumPy, a few seconds)
"""A calendar over a sofa hangs on the wall, and a roll and a small thing on a window ledge stay on the ledge."""
import sys
from pathlib import Path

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
    cam = {"width": t.W, "height": t.H, "f_px": t.F, "cx": t.W / 2, "cy": t.H / 2}
    s = t.rt.build_room_twin(depth, cam, sem, inst, objs, name="Walls test")
    by = {it["label"]: it for it in s["furniture"] + s["objects"]}
    cal, roll, ledge, small = by.get("calendar 1"), by.get("roll 1"), by.get("ledge 1"), by.get("small thing 1")
    pair = [dict(id=k, label=f"{c} {k}", shape="box", position=[0.0, 0.0, 0.0], size=[z, 0.1, z], yaw=0, pixels=99, **{"class": c})
            for c in ("small thing", "bag") for k, z in ((1, 0.3), (2, 0.1))]
    t.rt.merge_duplicates([], pair, [], lambda *_a: None)
    left = [p["class"] for p in pair]
    checks = [("calendar hangs on the wall", cal is not None and cal.get("mounted") == "wall" and abs(cal["position"][1] - 0.95) < 0.12),
              ("ledge at its height, not a block from the floor", ledge is not None and abs(ledge["position"][1] - 0.72) < 0.08 and ledge["size"][1] < 0.15),
              ("roll lies on the ledge", roll is not None and roll.get("support") == "ledge 1"),
              ("small thing lies on the ledge", small is not None and small.get("support") == "ledge 1"),
              ("two small things are never merged, two bags still are", left.count("small thing") == 2 and left.count("bag") == 1),
              ("no made-up block", not any("unseen" in k for k in by)), ("no overlaps", s["twin"]["validation"]["ok"])]
    for name, ok in checks:
        print("PASS" if ok else "FAIL", name)
    print({k: (v["size"], v["position"], v.get("support")) for k, v in by.items()})
    return all(ok for _n, ok in checks)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
