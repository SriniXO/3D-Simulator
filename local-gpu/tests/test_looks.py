# Run: python local-gpu/tests/test_looks.py   (no GPU, only NumPy)
"""A calendar becomes a thin panel that shows the photo towards the camera, and a too bright shape is toned down."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sam3d"))
import looks


def main():
    H, W, cam = 240, 320, {"cx": 160.0, "cy": 120.0, "f_px": 300.0}
    u, v = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
    ray = np.stack([(u - cam["cx"]) / cam["f_px"], (v - cam["cy"]) / cam["f_px"], np.ones((H, W))], -1)
    n = np.array([0.5, 0.0, -1.0]); n /= np.linalg.norm(n)                    # a wall turned a little
    P = ray * ((np.array([0, 0, 3.0]) @ n) / (ray @ n))[..., None]
    mask = (u > 180) & (u < 240) & (v > 40) & (v < 130)
    rgb = np.zeros((H, W, 3), np.uint8); rgb[..., 0] = 200; rgb[v > 85] = (0, 0, 200)      # red over blue
    V, F, C = looks.panel(rgb, mask, P, cam, np.array([0.0, -1.0, 0.0]))
    grid, k = V[:-8], F[: len(F) - 10]
    facing = np.cross(V[k[:, 1]] - V[k[:, 0]], V[k[:, 2]] - V[k[:, 0]]) @ n
    want = np.ptp(P[mask], axis=0)
    top = C[:-8][grid[:, 1] < np.median(grid[:, 1]) - 0.05].mean(0)
    grey, black, red = np.full((50, 3), 0.35), np.full((90, 3), 24.0), np.full((90, 3), 100.0)
    win = {"width_m": 1.0, "length_m": 0.01, "height_m": 1.0, "position_world": [0.0, 1.0, -3.0]}      # a window: glass depth is wrong
    T = np.eye(4); T[:3, :3] = np.diag([1.0, -1.0, -1.0]); T[:3, 3] = [0, 1.4, 0]
    at = looks.on_wall(win, T)
    Vw = looks.panel(rgb, mask, P * 1.3, cam, np.array([0.0, -1.0, 0.0]), plane=at)[0][:-8]
    checks = [("the print faces the camera", bool((facing > 0).all())),
              ("same place and size as in the photo", np.abs(np.ptp(grid, axis=0) - want).max() < 0.05 and np.linalg.norm(grid.mean(0) - P[mask].mean(0)) < 0.05),
              ("a window lies on its wall, whatever the depth says", np.abs(Vw[:, 2] - 2.994).max() < 0.002),
              ("not upside down", top[0] > 0.7 and top[2] < 0.1),
              ("a black cloth that came out grey is dark", looks.like_photo(grey, black).mean() < 0.12),
              ("a shape a bit darker than the photo stays", np.allclose(looks.like_photo(grey, red), grey))]
    for name, ok in checks:
        print("PASS" if ok else "FAIL", name)
    return all(ok for _n, ok in checks)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
