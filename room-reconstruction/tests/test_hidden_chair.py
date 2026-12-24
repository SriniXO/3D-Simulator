# Run: python room-reconstruction/tests/test_hidden_chair.py   (CPU only, NumPy, a few seconds)
"""A chair whose legs are hidden behind a nearer chair stands on the floor, not on a made-up block."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_room_shapes as t

# only the top half of the far chair is seen above the near one
t.OBJECTS = [
    ("chair 1", "chair", -0.35, 0.35, 0.0, 0.75, -2.0, -1.5, None),
    ("chair 2", "chair", -0.3, 0.3, 0.0, 1.0, -3.0, -2.5, None),
    ("cabinet 1", "cabinet", -1.95, -0.95, 0.0, 0.9, -4.0, -3.55, None),
]


def main():
    depth, sem, inst = t.render()
    objs = [{"id": k, "class": c, "label": n, "score": 0.9} for k, (n, c, *_r) in enumerate(t.OBJECTS, start=1)]
    cam = {"width": t.W, "height": t.H, "f_px": t.F, "cx": t.W / 2, "cy": t.H / 2}
    s = t.rt.build_room_twin(depth, cam, sem, inst, objs, name="Hidden chair test")
    by = {it["label"]: it for it in s["furniture"] + s["objects"]}
    ch = by.get("chair 2")
    checks = [("far chair found", ch is not None),
              ("it stands on the floor", ch is not None and abs(ch["position"][1]) < 0.02),
              ("its top is at about 1 m", ch is not None and abs(ch["size"][1] - 1.0) < 0.08),
              ("no made-up block", not any("unseen" in k for k in by))]
    for name, ok in checks:
        print("PASS" if ok else "FAIL", name)
    print({k: (v["size"], v["position"]) for k, v in by.items()})
    return all(ok for _n, ok in checks)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
