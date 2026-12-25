# Run: local-gpu/.venv/Scripts/python.exe local-gpu/tests/test_zoom.py   (no GPU, no model; needs NumPy and OpenCV)
"""Closer looks go where many things stand together, and SAM 3D gets the pixels of the larger photo."""
import re, sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "local-gpu" / "sam3d"))
import looks

W, H = 1200, 900


def stage():
    """The parts of the finder that need no model."""
    src = (REPO / "room-reconstruction" / "seg_indoor_stage.py").read_text(encoding="utf-8")
    space = {"np": np}
    for name in ("SEM", "HOLDERS", "MOST_PLACES", "SEATS"):
        exec(re.search(rf"^{name}.*$", src, re.M).group(0), space)
    for name in ("places", "halves"):
        exec(re.search(rf"^def {name}\(.*?(?=^\S)", src + "\nx", re.M | re.S).group(0), space)
    return space


def item(cls, x0, y0, x1, y1):
    m = np.zeros((H, W), bool); m[y0:y1, x0:x1] = True
    return {"class": cls, "raw": cls, "mask": m, "score": 0.9}


def main():
    s = stage()
    table = item("table", 300, 400, 700, 450)
    table["mask"][450:800, 310:330] = table["mask"][450:800, 670:690] = True       # legs
    laptop, mouse = item("laptop", 400, 280, 550, 420), item("mouse", 600, 410, 630, 430)
    full = [table, dict(table, raw="desk"), laptop, mouse, item("chair", 900, 300, 1100, 800), item("wall", 0, 0, W, 300)]
    p = s["places"](full, W, H)
    shelf = item("shelf", 900, 100, 1100, 700)
    both = s["places"](full + [shelf], W, H)
    many = [item("shelf", 20 + 200 * i, 100, 150 + 200 * i, 400) for i in range(6)]
    a, b = s["halves"]((0, 0, 1000, 400))
    checks = [("one table found under two names is one place", len(p) == 1),
              ("what stands on the table is in it, the legs are not", p[0][1] < 280 and 450 <= p[0][3] < 520),
              ("a shelf is a place too, the fuller one comes first", len(both) == 2 and both[0] == p[0]),
              ("never more than four places", len(s["places"](many, W, H)) == 4),
              ("a chair or a sofa is not a place", s["places"]([item("chair", 0, 0, 400, 400), item("sofa", 500, 0, 900, 400)], W, H) == []),
              ("the halves overlap and cover the place", a[0] == 0 and b[2] == 1000 and a[2] > b[0])]
    big = np.random.default_rng(0).integers(0, 255, (180, 240, 3), np.uint8)
    rgb = big[::2, ::2].copy()
    pic, mask, pts = rgb.copy(), np.zeros((90, 120), bool), np.ones((90, 120, 3), np.float32)
    mask[30:50, 40:70] = True
    pic[:, 80:] = 128; pts[:, 80:] = np.nan
    P, M, Q = looks.sharper(pic, mask, pts, rgb, big)
    checks += [("the pixels come from the larger photo", P.shape == (180, 240, 3) and np.array_equal(P[70:90, 90:130], big[70:90, 90:130])),
               ("a neighbour in grey stays grey", (P[:, 164:] == 128).all() and np.isnan(Q[:, 164:]).all()),
               ("the mask keeps its place and size", abs(M.sum() / (4 * mask.sum()) - 1) < 0.05 and M[80, 110] and np.isfinite(Q[M]).all())]
    for name, ok in checks:
        print("PASS" if ok else "FAIL", name)
    return all(ok for _n, ok in checks)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
