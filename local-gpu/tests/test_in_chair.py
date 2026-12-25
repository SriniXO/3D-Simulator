# Run: python local-gpu/tests/test_in_chair.py   (no GPU; needs what sam3d/assemble.py imports: opencv, trimesh, SciPy, Pillow)
"""A bag in a chair ends on the seat, stays inside the back and the arms, and things that lie elsewhere are left alone."""
import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sam3d"))
import adapter
import assemble


def block(size, at):
    m = trimesh.creation.box(extents=size)
    m.apply_translation(at)
    for _ in range(3):
        m = m.subdivide()
    return m


def main():
    legs = [block([0.05, 0.4, 0.05], [x, 0.2, z]) for x in (-0.25, 0.25) for z in (-0.25, 0.25)]
    arms = [block([0.05, 0.2, 0.5], [x, 0.54, 0]) for x in (-0.25, 0.25)]
    chair = trimesh.util.concatenate(legs + arms + [block([0.5, 0.04, 0.5], [0, 0.42, 0]), block([0.5, 0.4, 0.04], [0, 0.64, -0.25])])
    seat = assemble.seat_height(np.asarray(chair.vertices), np.asarray(chair.faces))

    # The camera looks at the chair from the front. The bag was guessed too low and too far back, as SAM 3D's was.
    K = np.array([[600.0, 0, 320], [0, 600, 240], [0, 0, 1]])
    T = np.eye(4); T[:3, :3] = np.diag([1.0, -1, -1]); T[:3, 3] = [0, 0.9, 2.5]
    n, d = np.array([0.0, -1, 0]), 0.9
    to_cam = lambda v: (np.asarray(v) - T[:3, 3]) @ T[:3, :3]
    bag = block([0.28, 0.36, 0.2], [0, 0.62, -0.1])
    low = block([0.28, 0.48, 0.3], [0, 0.54, -0.2])
    f = np.asarray(bag.faces)
    c = {"seat": seat, "past": assemble.chair_room(np.asarray(chair.vertices), seat), "T": T, "v_cam": to_cam(chair.vertices), "faces": np.asarray(chair.faces)}
    zb, zc = (assemble.render_depth(v, g, K, (480, 640)) for v, g in ((to_cam(bag.vertices), f), (c["v_cam"], c["faces"])))
    mask = (zb > 0) & ((zc == 0) | (zb < zc))
    c["mask"] = (zc > 0) & ~mask
    depth = np.where(mask, zb, np.where(zc > 0, zc, 4.0)).astype(np.float32)
    v, fit = assemble.fit_pose(to_cam(low.vertices), f, K, mask, np.zeros_like(mask), depth, n, d, False, chair=c)
    w = v @ T[:3, :3].T + T[:3, 3]

    room = {"furniture": [{"label": "unseen support 1", "class": "unseen support", "hidden": True, "position": [0, 0, 0]},
                          {"label": "table 1", "class": "table", "position": [2, 0, 0]}],
            "objects": [{"label": "chair 1", "class": "chair", "position": [2, 0, 0]}, {"label": "chair 2", "class": "chair", "position": [0.1, 0, 0]}]}
    under = lambda s: adapter.chair_under({"support": s, "position": [0, 0.43, 0]}, room)
    past = c["past"](np.array([[0, 0.6, 0], [0, 0.6, -0.4], [0.4, 0.55, 0], [0, 0.6, 0.4]]))
    checks = [("the seat is found", abs(seat - 0.42) < 0.03),
              ("behind the back and past an arm is out, in front is not", past[0] == 0 and past[1] > 0.1 and past[2] > 0.1 and past[3] == 0),
              ("the bag ends on the seat", abs(w[:, 1].min() - seat) < 0.005),
              ("the bag stays in front of the back", w[:, 2].min() > -0.27),
              ("the bag still matches the photo", fit["outline_match_after"] > 0.85),
              ("a bag on the hidden block is in the nearest chair", under("unseen support 1") == "chair 2"),
              ("a thing on a table or the floor is in no chair", under("table 1") is None and under("floor") is None)]
    for name, ok in checks:
        print("PASS" if ok else "FAIL", name)
    if not all(ok for _n, ok in checks):
        print(seat, past, w.min(0), w.max(0), fit)
    return all(ok for _n, ok in checks)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
