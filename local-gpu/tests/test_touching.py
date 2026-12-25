# Run: python local-gpu/tests/test_touching.py   (no GPU; needs what sam3d/assemble.py imports: opencv, trimesh, SciPy, Pillow)
"""Rule 1: a thing touches what it rests on. It does not float and does not sink in, and it keeps its place in the photo."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_in_chair as t
from test_in_chair import assemble, block


def main():
    sofa = t.trimesh.util.concatenate([block([1.6, 0.41, 0.8], [0, 0.205, 0]), block([1.6, 0.45, 0.2], [0, 0.625, -0.3])])
    below = (np.asarray(sofa.vertices), np.asarray(sofa.faces))
    cushion = lambda y, z=0.1: np.asarray(block([0.3, 0.26, 0.2], [0, y + 0.13, z]).vertices)
    want = [assemble.on_top(cushion(y), below, 0.45) for y in (0.35, 0.45)]
    at_back = assemble.on_top(cushion(0.35, -0.12), below, 0.45)         # a part of it is over the sofa's back

    n, d = np.array([0.0, -1, 0]), 1.3                                    # camera 1.3 m up, y down, z forward
    low = np.asarray(block([0.1, 0.05, 0.1], [0.2, 0.9, 2.0]).vertices)  # height 0.375 to 0.425
    moved = assemble.slide(low, n, d, 0.41, 0.3)
    little = assemble.slide(low, n, d, 0.41, 0.02)

    h = np.array([-0.09, 0.0, 0.3, 0.41, 0.85])                          # a sofa 9 cm in the floor
    up = h + assemble.reach(h, 0.0)
    thin = np.array([0.40, 0.41])
    flat = thin + assemble.reach(thin, 0.45)

    turn = lambda v, a, axis: (v - v.mean(0)) @ t.trimesh.transformations.rotation_matrix(np.radians(a), axis)[:3, :3].T + v.mean(0)
    up_ = np.array([0, 1.0, 0])
    legs = t.trimesh.util.concatenate([block([0.05, 0.4, 0.05], [x, 0.2, z]) for x in (-0.25, 0.25) for z in (-0.2, 0.2)] + [block([0.55, 0.05, 0.45], [0, 0.42, 0])])
    table = np.asarray(legs.vertices)
    corner = [np.argmin(np.abs(table - [x, 0, z]).sum(1)) for x in (-0.25, 0.25) for z in (-0.2, 0.2)]
    stood, angle = assemble.upright(turn(table, 9, [1, 0, 0.4]), up_)
    lying = turn(table, 60, [1, 0, 0])
    tv = np.asarray(block([0.9, 0.5, 0.05], [0, 1.4, 0]).vertices)
    hung, _ = assemble.flat_on_wall(turn(turn(tv, 15, [1, 0, 0]), 5, [0, 0, 1]), up_)
    sheet = turn(np.asarray(block([0.6, 0.7, 0.02], [0, 0.35, 0]).vertices), -20, [1, 0, 0])         # it leans on a wall
    level, _ = assemble.upright(turn(sheet, 8, [0, 0, 1]), up_, leaning=True)
    from_front = np.ptp(level[:, 2])

    # a cloth seen from the front: half of it on the seat, half hanging over the edge at z = 0.4
    K, T = np.array([[600.0, 0, 320], [0, 600, 240], [0, 0, 1]]), np.eye(4)
    T[:3, :3], T[:3, 3] = np.diag([1.0, -1, -1]), [0, 1.0, 2.0]
    mask = np.zeros((480, 640), bool); mask[395:500, 280:400] = True
    pic = np.full((480, 640, 3), 30, np.uint8)
    v, f, c = assemble.sheet(mask, np.full(mask.shape, 1.7, np.float32), pic, K, T, below, 0.45)
    w = v @ T[:3, :3].T + T[:3, 3]
    on_seat, hangs = w[:, 2] < 0.35, w[:, 1] < 0.38
    uv = v[:, :2] / v[:, 2:] * 600 + [320, 240]
    paper = assemble.sheet(mask, np.full(mask.shape, 1.7, np.float32), pic, K, T, below, 0.45, stiff=True)[0] @ T[:3, :3].T + T[:3, 3]

    pad = block([0.3, 0.004, 0.3], [0, 0.75, 0])
    pad = (np.asarray(pad.vertices), np.asarray(pad.faces)[np.abs(pad.triangles_center[:, 0]) > 0.07])
    mouse = assemble.on_top(np.asarray(block([0.06, 0.03, 0.09], [0, 0.8, 0]).vertices), pad, 0.78)

    desk = block([1.0, 0.04, 0.6], [0, 0.72, 0])
    shapes = {"table 1": (np.asarray(desk.vertices), np.asarray(desk.faces)), "mousepad 1": pad}
    case = np.asarray(block([0.06, 0.03, 0.06], [0, 0.8, -0.24]).vertices)      # behind the pad
    lies, lies_on = assemble.under_it(case, "mousepad 1", shapes, {"mousepad 1": "table 1", "table 1": "floor"}, 0.78)

    bag = np.linspace(0.40, 0.80, 9)
    sat = bag + assemble.settle(bag, 0.40)

    acts = [{"room_label": l, "rests_on": r, "pixels": p} for l, r, p in
            (("cup", "book", 9), ("book", "table", 20), ("bag", "floor", 5), ("table", "floor", 90), ("picture", None, 7))]
    order = [a["room_label"] for a in assemble.rest_order(acts)]
    checks = [("sunk and floating cushions both belong on the seat", all(w is not None and abs(w - 0.41) < 0.01 for w in want)),
              ("the sofa's back does not count as its seat", at_back is not None and abs(at_back - 0.41) < 0.01),
              ("a thing beside the sofa is not on it", assemble.on_top(cushion(0.4) + [2, 0, 0], below, 0.45) is None),
              ("sliding reaches the height", abs((moved @ n + d).min() - 0.41) < 1e-6),
              ("sliding keeps the place in the photo", np.allclose(moved[:, :2] / moved[:, 2:], low[:, :2] / low[:, 2:])),
              ("sliding stops at its limit", np.linalg.norm(little.mean(0) - low.mean(0)) < 0.0201),
              ("a sunk sofa ends on the floor, its seat and back stay", abs(up[0]) < 1e-9 and np.allclose(up[3:], h[3:]) and (np.diff(up) > 0).all()),
              ("a thin thing moves as a whole", np.allclose(flat, [0.45, 0.46])),
              ("a leaning table stands on all its legs again", abs(angle - 9) < 0.5 and np.ptp(stood[corner, 1]) < 0.002),
              ("a thing that lies on its side is not put up", assemble.upright(lying, up_)[0] is lying),
              ("a TV hangs straight", abs(np.ptp(hung[:, 1]) - 0.5) < 0.005),
              ("a sheet keeps its lean, its lower edge is level", abs(from_front - np.ptp(sheet[:, 2])) < 0.01 and abs(np.ptp(level[:, 0]) - 0.6) < 0.005),
              ("a thing already at its height does not break", np.allclose(assemble.reach(thin, 0.40), 0)),
              ("a cloth lies on the seat", on_seat.sum() > 50 and (np.abs(w[on_seat, 1] - 0.425) < 0.02).all()),
              ("and hangs down in front of it", hangs.sum() > 50 and (np.abs(w[hangs, 2] - 0.42) < 0.03).all()),
              ("a cloth keeps its outline from the photo", abs(uv[:, 0].min() - 280) < 3 and abs(uv[:, 1].min() - 396) < 3),
              ("papers stay level", np.ptp(paper[:, 1]) < 0.01),
              ("a mouse lies on its pad, also where the pad has a hole", mouse is not None and abs(mouse - 0.752) < 0.003),
              ("a thing behind the pad lies on the table", lies_on == "table 1" and abs(lies - 0.74) < 0.003),
              ("a mouse on a made-up neck is too tall", assemble.too_tall(0.072, {"width_m": 0.067, "length_m": 0.09, "height_m": 0.028})),
              ("a bottle a bit taller than measured is not", not assemble.too_tall(0.205, {"width_m": 0.041, "length_m": 0.041, "height_m": 0.163})),
              ("a big thing is not judged by this", not assemble.too_tall(1.0, {"width_m": 0.6, "length_m": 0.6, "height_m": 0.4})),
              ("a bag's underside becomes flat on the seat", sat.min() == 0.40 and (np.diff(sat) >= 0).all() and sat[-1] > 0.77),
              ("the lower thing comes first", order.index("table") < order.index("book") < order.index("cup"))]
    for name, ok in checks:
        print("PASS" if ok else "FAIL", name)
    if not all(ok for _n, ok in checks):
        print(w[on_seat, 1].min(), w[on_seat, 1].max(), paper.min(0), paper.max(0), want, at_back, up, flat, order)
    return all(ok for _n, ok in checks)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
