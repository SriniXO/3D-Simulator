"""Two fixes for how a shape looks: flat prints get the photo itself, and a shape that came out too bright is toned down."""
import numpy as np

FLAT = {"calendar", "picture", "window"}


def like_photo(colors, photo_px, limit=1.4):
    """SAM 3D sometimes makes a black cloth light grey. Shapes a bit darker than the photo are normal: the page lights them."""
    c, want = np.asarray(colors, np.float32).copy(), np.median(photo_px, axis=0) / 255.0
    have = np.median(c[:, :3], axis=0)
    if have.mean() > limit * max(want.mean(), 0.02):
        c[:, :3] = np.clip(c[:, :3] * (np.maximum(want, 0.02) / np.maximum(have, 0.02)), 0, 1)
    return c


def on_wall(act, T):
    """(point, direction towards the camera) of a window's own place on the wall, in the camera frame: depth on glass is not reliable."""
    R, t = T[:3, :3], T[:3, 3]
    n = np.array([1.0, 0, 0]) if act["width_m"] < act["length_m"] else np.array([0, 0, 1.0])
    mid = np.array(act["position_world"], float) + [0, act["height_m"] / 2, 0]
    n = n if n @ (t - mid) > 0 else -n
    return R.T @ (mid + n * 0.006 - t), R.T @ n


def panel(rgb, mask, P, cam, up, thick=0.008, step=0.004, plane=None):
    """A thin upright panel through the mask's 3D points, with the photo on its front. Camera frame: x right, y down, z forward.
    SAM 3D can turn a calendar round, so that the print faces the wall."""
    pts = P[mask & np.isfinite(P[..., 0])]
    pts = pts if len(pts) > 9 or not plane else plane[0] + np.eye(3)
    mid = np.median(pts, axis=0)
    pts = pts[np.linalg.norm(pts - mid, axis=1) < 3 * np.median(np.linalg.norm(pts - mid, axis=1))]
    up = up / np.linalg.norm(up)
    flat = (pts - mid) - ((pts - mid) @ up)[:, None] * up                    # it hangs upright: only its turn is measured
    side = np.linalg.svd(flat, full_matrices=False)[2][0]
    side = side - (side @ up) * up; side /= np.linalg.norm(side)
    n = np.cross(side, up)
    n = -n if n @ mid > 0 else n                                             # towards the camera
    mid = mid + np.median((pts - mid) @ n) * n
    if plane:
        mid, n = plane
        side = np.cross(up, n)
    # the outline comes from the photo's own pixels, put onto that plane
    v, u = np.nonzero(mask)
    ray = np.stack([(u - cam["cx"]) / cam["f_px"], (v - cam["cy"]) / cam["f_px"], np.ones(len(u))], -1)
    on = ray * ((mid @ n) / (ray @ n))[:, None] - mid
    (a0, a1), (b0, b1) = np.percentile(on @ side, [1, 99]), np.percentile(on @ up, [1, 99])
    nx, ny = (int(np.clip((q1 - q0) / step, 2, 130)) for q0, q1 in ((a0, a1), (b0, b1)))
    A, B = np.meshgrid(np.linspace(a0, a1, nx), np.linspace(b0, b1, ny))
    front = mid + A.reshape(-1, 1) * side + B.reshape(-1, 1) * up
    H, W = mask.shape
    pu = np.clip(np.round(front[:, 0] / front[:, 2] * cam["f_px"] + cam["cx"]), 0, W - 1).astype(int)
    pv = np.clip(np.round(front[:, 1] / front[:, 2] * cam["f_px"] + cam["cy"]), 0, H - 1).astype(int)
    col = rgb[pv, pu] / 255.0
    col[~mask[pv, pu]] = np.median(rgb[mask], axis=0) / 255.0                 # covered by the sofa, or outside the photo
    i = (np.arange(ny - 1)[:, None] * nx + np.arange(nx - 1)).ravel()
    f = np.concatenate([np.stack([i, i + 1, i + nx + 1], -1), np.stack([i, i + nx + 1, i + nx], -1)])
    if np.cross(front[f[0, 1]] - front[f[0, 0]], front[f[0, 2]] - front[f[0, 0]]) @ n < 0:
        f = f[:, ::-1]
    c = [0, nx - 1, nx * ny - 1, nx * (ny - 1)]                               # corners, for the back and the edges
    rim = np.concatenate([front[c], front[c] - thick * n])
    q = [(4, 5, 6, 7)] + [(k, (k + 1) % 4, (k + 1) % 4 + 4, k + 4) for k in range(4)]
    box = np.array([t for x in q for t in ((x[0], x[1], x[2]), (x[0], x[2], x[3]))])
    out = np.einsum("ij,ij->i", np.cross(rim[box[:, 1]] - rim[box[:, 0]], rim[box[:, 2]] - rim[box[:, 0]]), rim[box].mean(1) - rim.mean(0)) < 0
    box[out] = box[out][:, ::-1]
    verts = np.concatenate([front, rim]).astype(np.float32)
    colors = np.concatenate([col, np.full((8, 3), 0.85)]).astype(np.float32)
    return verts, np.concatenate([f, box + len(front)]), colors


def sharper(pic, mask, pts, rgb, big, most=3.0):
    """The same picture, mask and points with the pixels of the larger photo `big`, up to `most` times as many per side.
    What was changed in pic (neighbours in grey, filled holes) stays changed."""
    import cv2
    H, W = mask.shape
    k = min(most, big.shape[1] / W)
    size = (round(W * k), round(H * k))
    up = lambda x, how: cv2.resize(x, size, interpolation=how)
    photo = up((pic == rgb).all(-1).astype(np.uint8), cv2.INTER_NEAREST).astype(bool)
    out = np.where(photo[..., None], up(big, cv2.INTER_AREA), up(pic, cv2.INTER_CUBIC))
    soft = up(cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 0.7), cv2.INTER_CUBIC)       # no stairs along the edge
    fine = up(pts.astype(np.float32), cv2.INTER_LINEAR)
    fine = np.where(np.isfinite(fine), fine, up(pts.astype(np.float32), cv2.INTER_NEAREST))
    return out.astype(np.uint8), soft > 0.5, fine
