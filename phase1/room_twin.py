"""room_twin.py: metric depth + indoor masks -> physics-ready room scene (Phase 1).

Pure NumPy, runs on the CPU. Input is what the depth and segmentation stages write:
  depth   HxW metric depth in metres (Depth Anything 3)
  camera  dict with width, height, f_px, cx, cy
  semantic HxW uint8: 0 none, 1 floor, 2 wall, 3 ceiling
  instance HxW int32: 0 none, k = object id k
  objects list of {"id", "class", "label", "score"} for the instance ids

Output: a scene dict in the room-gravity/index.html format (room / furniture / objects),
plus extra keys that index.html ignores ("twin", and per object "material", "push_estimate", ...).

Frame: metres, y up, floor at y = 0, room centred on x = 0, z = 0, back wall at z = -depth/2
(the camera looks towards -z). Positions are the bottom-centre of each item.
"""
from __future__ import annotations

import math
import numpy as np

SEM_FLOOR, SEM_WALL, SEM_CEILING = 1, 2, 3
G = 9.81

# ---------------------------------------------------------------------------------------------
# Class table. A photo gives shape, not weight: mass = bulk density x volume of the fitted shape,
# clamped to a plausible range for the class. "Bulk" density already allows for hollow things
# (a chair is mostly air, so ~30 kg/m3 over its bounding box gives ~5-7 kg).
#   role      furniture = fixed in the physics demo (can't move), object = dynamic rigid body
#   kind      furniture only: table | shelf | box
#   shape     objects only: box | cylinder | sphere
#   thick     (ratio of visible width, min, max) in metres: how deep the unseen back is
#   max_size  largest plausible width/height in metres (bigger fits get clamped, confidence down)
# ---------------------------------------------------------------------------------------------
def _c(role, kind_or_shape, density, mmin, mmax, mu, rest, material, thick, max_size, fragile=False):
    d = {"role": role, "density": density, "mass_range": (mmin, mmax), "friction": mu, "restitution": rest,
         "material": material, "thick": thick, "max_size": max_size, "fragile": fragile}
    d["kind" if role == "furniture" else "shape"] = kind_or_shape
    return d


CLASSES = {
    # fixed furniture
    "table":        _c("furniture", "table", 60, 8, 80, 0.5, 0.05, "wood", (0.6, 0.4, 1.2), 3.0),
    "counter":      _c("furniture", "box", 400, 30, 300, 0.5, 0.05, "wood/stone", (0.6, 0.5, 0.9), 4.0),
    "cabinet":      _c("furniture", "box", 200, 10, 150, 0.5, 0.05, "wood", (0.5, 0.3, 0.7), 3.0),
    "wardrobe":     _c("furniture", "box", 150, 30, 200, 0.5, 0.05, "wood", (0.6, 0.5, 0.7), 3.0),
    # found from depth only (labelled "wall" by segmentation but stands on the floor in front of the wall)
    "tall furniture": _c("furniture", "box", 150, 20, 200, 0.5, 0.05, "unknown", (0.6, 0.4, 0.7), 3.0),
    "shelf":        _c("furniture", "shelf", 150, 10, 120, 0.5, 0.05, "wood", (0.3, 0.25, 0.45), 3.0),
    "sofa":         _c("furniture", "box", 80, 30, 120, 0.7, 0.10, "fabric", (1.0, 0.8, 1.0), 3.5),
    "bed":          _c("furniture", "box", 60, 30, 150, 0.7, 0.10, "fabric", (1.0, 1.0, 2.1), 2.5),
    "refrigerator": _c("furniture", "box", 150, 40, 150, 0.4, 0.05, "metal", (0.9, 0.6, 0.8), 2.2),
    "appliance":    _c("furniture", "box", 200, 20, 100, 0.4, 0.05, "metal", (0.9, 0.5, 0.7), 1.5),
    "bathtub":      _c("furniture", "box", 150, 30, 150, 0.4, 0.05, "ceramic", (0.5, 0.6, 0.9), 2.0),
    "fixture":      _c("furniture", "box", 300, 10, 100, 0.5, 0.05, "ceramic", (0.8, 0.3, 0.8), 2.0),
    # dynamic objects
    "chair":        _c("object", "box", 30, 2, 15, 0.5, 0.05, "wood/plastic", (1.0, 0.4, 0.7), 1.3),
    "armchair":     _c("object", "box", 60, 10, 40, 0.7, 0.10, "fabric", (1.0, 0.6, 1.0), 1.4),
    "stool":        _c("object", "box", 40, 1.5, 8, 0.5, 0.05, "wood", (1.0, 0.3, 0.6), 1.0),
    "bench":        _c("object", "box", 80, 5, 30, 0.5, 0.05, "wood", (0.3, 0.3, 0.6), 2.0),
    "ottoman":      _c("object", "box", 100, 3, 20, 0.7, 0.10, "fabric", (1.0, 0.3, 0.8), 1.2),
    "box":          _c("object", "box", 60, 0.2, 15, 0.55, 0.10, "cardboard", (0.8, 0.1, 0.8), 1.2),
    "bin":          _c("object", "box", 80, 0.5, 15, 0.45, 0.10, "plastic", (1.2, 0.2, 0.7), 1.2),
    "basket":       _c("object", "box", 40, 0.2, 3, 0.6, 0.10, "wicker", (1.0, 0.15, 0.6), 0.8),
    "bag":          _c("object", "box", 100, 0.3, 8, 0.6, 0.05, "fabric", (0.5, 0.1, 0.4), 1.0),
    "trash can":    _c("object", "cylinder", 60, 0.5, 6, 0.5, 0.10, "plastic", (1.0, 0.2, 0.5), 1.0),
    "bottle":       _c("object", "cylinder", 450, 0.05, 2, 0.45, 0.10, "glass/plastic", (1.0, 0.05, 0.15), 0.5, True),
    "cup":          _c("object", "cylinder", 550, 0.1, 0.5, 0.6, 0.10, "ceramic", (1.0, 0.05, 0.15), 0.25, True),
    "glass":        _c("object", "cylinder", 400, 0.1, 0.5, 0.5, 0.10, "glass", (1.0, 0.05, 0.12), 0.3, True),
    "vase":         _c("object", "cylinder", 500, 0.2, 5, 0.55, 0.05, "ceramic", (1.0, 0.06, 0.4), 0.8, True),
    "plate":        _c("object", "cylinder", 800, 0.1, 1.0, 0.5, 0.05, "ceramic", (1.0, 0.1, 0.35), 0.4, True),
    "book":         _c("object", "box", 650, 0.1, 3, 0.5, 0.05, "paper", (0.7, 0.1, 0.35), 0.5),
    "lamp":         _c("object", "cylinder", 80, 0.5, 8, 0.6, 0.05, "metal/glass", (1.0, 0.15, 0.5), 2.0, True),
    "plant":        _c("object", "cylinder", 400, 0.3, 15, 0.6, 0.05, "pot+soil", (1.0, 0.1, 0.6), 2.0, True),
    "laptop":       _c("object", "box", 1300, 0.8, 3.5, 0.5, 0.05, "electronics", (0.7, 0.15, 0.3), 0.5, True),
    "monitor":      _c("object", "box", 250, 2, 25, 0.5, 0.05, "electronics", (0.15, 0.08, 0.3), 1.6, True),
    "computer":     _c("object", "box", 250, 4, 15, 0.5, 0.05, "electronics", (2.0, 0.3, 0.6), 0.8),
    "soft":         _c("object", "box", 50, 0.1, 3, 0.7, 0.05, "fabric", (0.8, 0.1, 0.6), 1.5),
    "clock":        _c("object", "box", 500, 0.2, 2, 0.5, 0.05, "plastic/glass", (0.3, 0.04, 0.15), 0.6, True),
    "fan":          _c("object", "cylinder", 60, 1, 6, 0.5, 0.05, "plastic", (0.8, 0.2, 0.5), 1.6),
    "ball":         _c("object", "sphere", 120, 0.05, 1, 0.7, 0.75, "rubber", (1.0, 0.05, 0.4), 0.5),
    "microwave":    _c("object", "box", 250, 8, 20, 0.5, 0.05, "metal", (0.8, 0.3, 0.5), 0.8),
    "tray":         _c("object", "box", 300, 0.2, 2, 0.4, 0.05, "plastic", (0.7, 0.2, 0.5), 0.7),
    "barrel":       _c("object", "cylinder", 150, 5, 40, 0.5, 0.05, "plastic", (1.0, 0.4, 0.8), 1.2),
    "object":       _c("object", "box", 300, 0.2, 20, 0.5, 0.05, "unknown", (0.8, 0.05, 0.6), 1.5),
}


def class_info(c):
    return CLASSES.get(c, CLASSES["object"])


# ---------------------------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------------------------
def backproject(depth, cam):
    """HxW depth -> HxWx3 points in a y-up camera frame (x right, y up, camera looks along -z)."""
    h, w = depth.shape
    f, cx, cy = cam["f_px"], cam.get("cx", w / 2), cam.get("cy", h / 2)
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    return np.stack([(u - cx) * depth / f, -(v - cy) * depth / f, -depth], axis=-1)


def erode(mask, r=2):
    m = mask.copy()
    for _ in range(r):
        m[1:, :] &= m[:-1, :]; m[:-1, :] &= m[1:, :]
        m[:, 1:] &= m[:, :-1]; m[:, :-1] &= m[:, 1:]
    return m if m.sum() > 30 else mask


def depth_edges(depth, rel=0.04):
    """True where depth jumps (object boundaries). Points there are 'flying pixels' between surfaces."""
    gy = np.abs(np.diff(depth, axis=0, prepend=depth[:1]))
    gx = np.abs(np.diff(depth, axis=1, prepend=depth[:, :1]))
    g = np.maximum(gx, gy) / np.clip(depth, 1e-3, None)
    e = g > rel
    e[1:, :] |= e[:-1, :]; e[:, 1:] |= e[:, :-1]     # grow by one pixel
    return e


def ransac_plane(P, iters=400, thresh=0.03, rng=None, normal_hint=None, min_cos=0.0):
    """Fit n.p + d = 0 to Nx3 points. Optional constraint |n . normal_hint| >= min_cos."""
    rng = rng or np.random.default_rng(0)
    if len(P) < 50:
        return None
    S = P if len(P) <= 20000 else P[rng.choice(len(P), 20000, replace=False)]
    best, best_n = None, -1
    for _ in range(iters):
        a, b, c = S[rng.choice(len(S), 3, replace=False)]
        n = np.cross(b - a, c - a); nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn
        if normal_hint is not None and abs(n @ normal_hint) < min_cos:
            continue
        d = -n @ a
        cnt = int((np.abs(S @ n + d) < thresh).sum())
        if cnt > best_n:
            best, best_n = (n, d), cnt
    if best is None:
        return None
    n, d = best
    inl = np.abs(P @ n + d) < thresh
    Q = P[inl]
    c = Q.mean(axis=0)
    n2 = np.linalg.svd(Q - c, full_matrices=False)[2][2]
    if n2 @ n < 0:
        n2 = -n2
    d2 = -n2 @ c
    inl = np.abs(P @ n2 + d2) < thresh
    return n2, d2, inl


def ransac_line2d(Q, iters=300, thresh=0.04, rng=None):
    """Fit a.x + b.z + c = 0 (unit normal (a, b)) to Nx2 points."""
    rng = rng or np.random.default_rng(1)
    if len(Q) < 30:
        return None
    S = Q if len(Q) <= 15000 else Q[rng.choice(len(Q), 15000, replace=False)]
    best, best_n = None, -1
    for _ in range(iters):
        p, q = S[rng.choice(len(S), 2, replace=False)]
        t = q - p; tn = np.linalg.norm(t)
        if tn < 0.05:
            continue
        n = np.array([-t[1], t[0]]) / tn
        cnt = int((np.abs((S - p) @ n) < thresh).sum())
        if cnt > best_n:
            best, best_n = (n, -n @ p), cnt
    if best is None:
        return None
    n, c = best
    inl = np.abs(Q @ n + c) < thresh
    R = Q[inl]; m = R.mean(axis=0)
    t = np.linalg.svd(R - m, full_matrices=False)[2][0]
    n = np.array([-t[1], t[0]]); c = -n @ m
    return n, c, np.abs(Q @ n + c) < thresh


def rot_to_up(n):
    """Rotation matrix taking unit vector n to +y."""
    up = np.array([0.0, 1.0, 0.0])
    v = np.cross(n, up); s = np.linalg.norm(v); c = float(n @ up)
    if s < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / s ** 2)


def rot_y(theta):
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def robust_points(P, k=3.0, floor_m=0.12):
    """Drop points far (in range from the camera) from the object's median: background leaking through the mask."""
    r = np.linalg.norm(P, axis=1)
    med = np.median(r); mad = np.median(np.abs(r - med)) * 1.4826
    return P[np.abs(r - med) < max(floor_m, k * mad)]


def components(mask, close=2):
    """4-connected components of a boolean mask (pure NumPy). Gaps up to `close` px are bridged.
    Returns an int32 label image (0 = background, 1..k) restricted to the original mask."""
    grown = mask.copy()
    for _ in range(close):
        g = grown.copy()
        g[1:, :] |= grown[:-1, :]; g[:-1, :] |= grown[1:, :]
        g[:, 1:] |= grown[:, :-1]; g[:, :-1] |= grown[:, 1:]
        grown = g
    h, w = mask.shape
    big = h * w + 1
    lab = np.where(grown, np.arange(h * w).reshape(h, w), big)
    while True:                      # propagate the smallest index through each component
        new = lab.copy()
        new[1:, :] = np.minimum(new[1:, :], lab[:-1, :]); new[:-1, :] = np.minimum(new[:-1, :], lab[1:, :])
        new[:, 1:] = np.minimum(new[:, 1:], lab[:, :-1]); new[:, :-1] = np.minimum(new[:, :-1], lab[:, 1:])
        new[~grown] = big
        flat = new.ravel()           # pointer jumping: follow labels to their root, much faster
        m = flat < big
        flat[m] = flat[flat[m]]
        if np.array_equal(new, lab):
            break
        lab = new
    out = np.zeros((h, w), np.int32)
    ids = np.unique(lab[mask])
    ids = ids[ids < big]
    out[mask] = np.searchsorted(ids, lab[mask]) + 1
    return out


def find_wall_furniture(L, valid, semantic, instance, walls_aligned, ceiling, ceiling_seen,
                        tol=0.07, min_frac=0.006):
    """Tall furniture that segmentation called 'wall' (e.g. a white wardrobe against a white wall).

    A vertical plane fitted to 'wall' pixels is really furniture when the patch of it we see
    (a) stands on the floor, (b) stops clearly below the ceiling with something visible above it,
    and (c) is no wider than a big wardrobe. Real walls reach the ceiling or leave the photo at the top.
    Returns a list of (pixel mask, info dict)."""
    H, W = semantic.shape
    free = valid & (instance == 0) & ((semantic == SEM_WALL) | (semantic == 0))
    found = []
    taken = np.zeros_like(free)
    for wa in walls_aligned:
        ax = 0 if wa["axis"] == "x" else 2
        on = free & ~taken & (np.abs(L[..., ax] - wa["at"]) < tol)
        if on.sum() < min_frac * H * W:
            continue
        comp = components(on)
        for k in range(1, comp.max() + 1):
            m = comp == k
            n = int(m.sum())
            if n < min_frac * H * W:
                continue
            P = L[m]
            bottom, top = np.percentile(P[:, 1], [2, 98])
            along = P[:, 2 - ax]                       # horizontal coordinate along the plane
            width = float(np.percentile(along, 98) - np.percentile(along, 2))
            rows = np.nonzero(m.any(axis=1))[0]
            touches_top = rows[0] <= 2
            why = None
            if touches_top:
                why = "leaves the photo at the top"
            elif top > ceiling - (0.25 if ceiling_seen else 0.5):
                why = f"reaches the ceiling (top {top:.2f} m)"
            elif bottom > 0.35:
                why = f"does not stand on the floor (bottom {bottom:.2f} m)"
            elif top < 0.6:
                why = "too low"
            elif not 0.3 <= width <= 3.0:
                why = f"width {width:.2f} m"
            if why is None:
                found.append((m, {"wall_at_m": round(float(wa["at"]), 3), "axis": wa["axis"], "pixels": n,
                                  "top_m": round(float(top), 2), "width_m": round(width, 2)}))
                taken |= m
    return found


# ---------------------------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------------------------
def build_room_twin(depth, cam, semantic, instance, objects, rgb=None, name="Reconstructed room",
                    cam_height_guess=1.4, default_ceiling=2.6, find_tall_furniture=True, log=print):
    rng = np.random.default_rng(0)
    H, W = depth.shape
    depth = depth.astype(np.float64)
    P = backproject(depth, cam)
    valid = np.isfinite(depth) & (depth > 0.1) & (depth < 20) & ~depth_edges(depth)
    notes = []

    # 1. Floor plane -> gravity direction and camera height.
    floor_m = (semantic == SEM_FLOOR) & valid
    fit, floor_src = None, "none"
    if floor_m.sum() > 500:
        fit = ransac_plane(P[floor_m], thresh=0.03, rng=rng, normal_hint=np.array([0, 1.0, 0]), min_cos=0.5)
        floor_src = "floor mask"
    if fit is None:
        # No floor mask: look for a roughly horizontal plane in the bottom third of the image.
        bottom = valid.copy(); bottom[: int(H * 0.66)] = False
        fit = ransac_plane(P[bottom], thresh=0.03, rng=rng, normal_hint=np.array([0, 1.0, 0]), min_cos=0.85)
        floor_src = "bottom of image (no floor mask)"
    if fit is not None:
        n, d, _ = fit
        if d < 0:                       # normal must point to the camera side (camera is above the floor)
            n, d = -n, -d
        cam_h = float(d)
        R = rot_to_up(n)
        if not 0.3 < cam_h < 3.0:
            notes.append(f"Fitted camera height {cam_h:.2f} m looks wrong; check the floor mask.")
    else:
        R, cam_h, floor_src = np.eye(3), cam_height_guess, f"guess (level camera at {cam_height_guess} m)"
        notes.append("No floor found: assumed a level camera. Heights may be off.")
    tilt = math.degrees(math.acos(np.clip(R[1, 1], -1, 1)))
    log(f"floor from {floor_src}: camera height {cam_h:.2f} m, camera pitch/roll {tilt:.1f} deg")

    def level(X):
        Y = X @ R.T
        Y[..., 1] += cam_h
        return Y

    L = level(P)                         # HxWx3, floor at y = 0, camera at (0, cam_h, 0)

    # 2. Walls: vertical planes = lines in the top-down (x, z) view. Their direction fixes the room yaw.
    wall_m = (semantic == SEM_WALL) & valid
    walls = []
    if wall_m.sum() > 500:
        Q = L[wall_m]
        Q = Q[(Q[:, 1] > 0.15)]
        rest = Q[:, [0, 2]]
        for _ in range(4):
            if len(rest) < max(300, 0.05 * wall_m.sum()):
                break
            res = ransac_line2d(rest, thresh=0.04, rng=rng)
            if res is None:
                break
            n2, c2, inl = res
            if inl.sum() < max(300, 0.05 * wall_m.sum()):
                break
            walls.append({"normal_xz": n2, "c": c2, "inliers": int(inl.sum()), "pts": rest[inl]})
            rest = rest[~inl]
    yaw = 0.0
    if walls:
        # Manhattan assumption: walls meet at right angles. Average wall direction modulo 90 deg.
        ang = np.array([math.atan2(w["normal_xz"][1], w["normal_xz"][0]) for w in walls])
        wts = np.array([w["inliers"] for w in walls], float)
        z = (wts * np.exp(4j * ang)).sum()
        yaw = float(np.angle(z) / 4)    # in (-45, 45] deg
        # rotate so that wall normals line up with x or z
    Ry = rot_y(-yaw)                       # rotating points by -yaw about y... sign handled below
    # Choose the sign that actually aligns the walls (cheap check, avoids sign-convention bugs).
    if walls:
        def misalign(Rm):
            e = 0.0
            for w in walls:
                nx, nz = w["normal_xz"]
                v = Rm @ np.array([nx, 0, nz])
                e += w["inliers"] * min(abs(v[0]), abs(v[2]))
            return e
        Ry = min((rot_y(yaw), rot_y(-yaw)), key=misalign)
    L = L @ Ry.T
    log(f"walls found: {len(walls)}; room yaw correction {math.degrees(yaw):.1f} deg")

    walls_aligned = []
    for w in walls:
        pts = np.c_[w["pts"][:, 0], np.zeros(len(w["pts"])), w["pts"][:, 1]] @ Ry.T
        nx, _, nz = Ry @ np.array([w["normal_xz"][0], 0, w["normal_xz"][1]])
        axis = "x" if abs(nx) > abs(nz) else "z"
        walls_aligned.append({"axis": axis, "at": float(np.median(pts[:, 0 if axis == "x" else 2])),
                              "inliers": w["inliers"]})

    # 3. Ceiling height.
    ceil_m = (semantic == SEM_CEILING) & valid
    if ceil_m.sum() > 300:
        ceiling = float(np.median(L[ceil_m][:, 1])); ceil_src = "ceiling mask"
    else:
        top = np.percentile(L[valid][:, 1], 99.5) if valid.any() else default_ceiling
        ceiling = max(default_ceiling, float(top) + 0.1); ceil_src = "not seen: default / tallest point"
    if not 2.0 < ceiling < 5.0:
        notes.append(f"Ceiling height {ceiling:.2f} m out of range, clamped.")
        ceiling = float(np.clip(ceiling, 2.2, 4.5))
    log(f"ceiling {ceiling:.2f} m ({ceil_src})")

    # 3b. Tall furniture hiding in the wall mask (segmentation often calls a plain wardrobe "wall").
    #     Each one becomes a new instance, and the plane it came from no longer counts as a wall.
    objects = list(objects)
    instance = instance.copy()
    semantic = semantic.copy()
    next_id = int(max([int(o["id"]) for o in objects] + [int(instance.max()), 0])) + 1
    n_tall = 0
    furniture_planes = set()
    if find_tall_furniture and walls_aligned:
        for m, inf in find_wall_furniture(L, valid, semantic, instance, walls_aligned, ceiling,
                                          ceil_src == "ceiling mask"):
            n_tall += 1
            instance[m] = next_id
            semantic[m] = 0
            objects.append({"id": next_id, "class": "tall furniture", "label": f"tall furniture {n_tall}",
                            "score": 0.5, "from_depth": inf})
            furniture_planes.add((inf["axis"], inf["wall_at_m"]))
            log(f"tall furniture {n_tall}: labelled 'wall' but stands in front of it "
                f"({inf['width_m']} m wide, {inf['top_m']} m tall, {inf['pixels']} px)")
            notes.append(f"tall furniture {n_tall} was found from depth (segmentation called it wall); "
                         "its class is unknown, so mass and depth are rough.")
            next_id += 1
    for wa in walls_aligned:
        ax = 0 if wa["axis"] == "x" else 2
        still = (semantic == SEM_WALL) & valid & (L[..., 1] > 0.15) & (np.abs(L[..., ax] - wa["at"]) < 0.04)
        wa["is_wall"] = (wa["axis"], round(wa["at"], 3)) not in furniture_planes or \
            still.sum() > 0.5 * wa["inliers"]

    wall_info = []
    bounds = {"xmin": None, "xmax": None, "zmin": None, "zmax": None}
    for wa in walls_aligned:
        axis, val = wa["axis"], wa["at"]
        side = ("xmin" if val < 0 else "xmax") if axis == "x" else ("zmin" if val < 0 else "zmax")
        entry = {"axis": axis, "at_m": round(val, 3), "side": side, "inliers": wa["inliers"]}
        if not wa["is_wall"]:
            entry["note"] = "front of tall furniture, not a wall"
            wall_info.append(entry)
            continue
        cur = bounds[side]
        bounds[side] = val if cur is None else (min(cur, val) if side.endswith("min") else max(cur, val))
        wall_info.append(entry)

    # 4. Objects and furniture from instance masks.
    color_of = {}
    furniture, dyn = [], []
    for ob in objects:
        m = erode(instance == ob["id"]) & valid
        if m.sum() < 40:
            continue
        info = class_info(ob["class"])
        pts = robust_points(L[m])
        if len(pts) < 30:
            continue
        p = 1.0 if len(pts) > 5000 else 3.0          # trim outliers; big masks can afford a lighter trim
        a = np.percentile(pts, p, axis=0); b = np.percentile(pts, 100 - p, axis=0)
        # the trimmed percentiles cut a little off each side of a surface; add it back (uniform spread)
        wdt = float(b[0] - a[0]) / (1 - 2 * p / 100); top = float(b[1]); bottom = max(float(a[1]), 0.0)
        hgt = top - bottom; d_obs = float(b[2] - a[2])
        ratio, dmin, dmax = info["thick"]
        dep = float(np.clip(max(d_obs, ratio * wdt), dmin, dmax))
        conf = float(ob.get("score", 1.0))
        smax = info["max_size"]
        if wdt > smax or hgt > smax:
            notes.append(f"{ob['label']}: fitted {wdt:.2f} x {hgt:.2f} m is too big for a {ob['class']}, clamped.")
            wdt, hgt = min(wdt, smax), min(hgt, smax); conf *= 0.5
        if wdt < 0.02 or hgt < 0.01:
            continue
        cx = float((a[0] + b[0]) / 2)
        cz = float(b[2] - dep / 2)        # front face is the side nearest the camera (+z); extend backwards
        col = None
        if rgb is not None:
            c = np.median(rgb[m].reshape(-1, 3), axis=0).astype(int)
            col = "#%02x%02x%02x" % tuple(int(v) for v in c)
        full = instance == ob["id"]
        cut = bool(full[:2].any() or full[-2:].any() or full[:, :2].any() or full[:, -2:].any())
        if cut:
            conf *= 0.8          # part of it is outside the photo, so the fitted size is a lower bound
        base = {"label": ob["label"], "class": ob["class"], "material": info["material"],
                "confidence": round(conf, 2), "pixels": int(m.sum()), "mask_id": int(ob["id"]),
                "cut_by_photo_edge": cut}
        if ob.get("from_depth"):
            base["found_by"] = "depth (segmentation called it wall)"
        elif ob.get("rescued"):
            base["found_by"] = "low-score segmentation rescue"
            notes.append(f"{ob['label']}: low segmentation score ({conf:.2f}), kept because it is large; check it.")
        if info["role"] == "furniture":
            kind = info["kind"]
            item = dict(base, kind=kind, size=[wdt, top, dep], position=[cx, 0.0, cz], yaw=0, movable=False)
            if kind == "box" and bottom > 0.3:      # wall-mounted cabinet / ledge
                item["size"][1] = hgt; item["position"][1] = bottom
            if col: item["color"] = col
            furniture.append(item)
        else:
            shape = info["shape"]
            if shape == "sphere":
                size = [max(wdt, hgt)]
            elif shape == "cylinder":
                size = [wdt, hgt]
            else:
                size = [wdt, hgt, dep]
            item = dict(base, shape=shape, size=size, position=[cx, bottom, cz], yaw=0, movable=True)
            if col: item["color"] = col
            dyn.append(item)

    # Shelf boards where objects rest inside a shelf (plus a bottom board).
    def footprint(f):
        x, _, z = f["position"]; w, _, d = f["size"]
        return x - w / 2, x + w / 2, z - d / 2, z + d / 2

    def obj_dims(o):
        if o["shape"] == "sphere":
            return o["size"][0], o["size"][0], o["size"][0]
        if o["shape"] == "cylinder":
            return o["size"][0], o["size"][1], o["size"][0]
        return tuple(o["size"])

    for f in furniture:
        if f["kind"] != "shelf":
            continue
        x0, x1, z0, z1 = footprint(f)
        hs = sorted(o["position"][1] for o in dyn if x0 < o["position"][0] < x1 and z0 - 0.15 < o["position"][2] < z1 + 0.15)
        boards = [0.05]
        for y in hs:
            if 0.1 < y < f["size"][1] - 0.05 and all(abs(y - bb) > 0.08 for bb in boards):
                boards.append(round(y, 3))
        f["boards"] = boards

    # 5. Snap every object onto the highest surface under it (floor, furniture top, shelf board,
    #    or another object), so depth noise doesn't leave things floating or sunk.
    dyn.sort(key=lambda o: o["position"][1])
    placed = []
    for o in dyn:
        x, y, z = o["position"]
        best, support = 0.0, "floor"
        cands = []
        for f in furniture:
            x0, x1, z0, z1 = footprint(f)
            tops = list(f.get("boards", [])) + [f["position"][1] + f["size"][1]] if f["kind"] == "shelf" \
                else [f["position"][1] + f["size"][1]]
            for t in tops:
                cands.append((t, (x0, x1, z0, z1), f["label"]))
        for p in placed:
            w_, h_, d_ = obj_dims(p)
            px, py, pz = p["position"]
            if p["shape"] != "sphere":
                cands.append((py + h_, (px - w_ / 2, px + w_ / 2, pz - d_ / 2, pz + d_ / 2), p["label"]))
        for t, (x0, x1, z0, z1), lab in cands:
            if x0 <= x <= x1 and z0 - 0.1 <= z <= z1 + 0.1 and t <= y + 0.12 and t > best:
                best, support = t, lab
        o["position"][1] = best
        o["support"] = support
        if support != "floor":
            for t, (x0, x1, z0, z1), lab in cands:
                if lab == support and abs(t - best) < 1e-6:
                    o["position"][2] = float(np.clip(z, z0 + 0.01, z1 - 0.01))
                    o["_support_fp"] = (x0, x1, z0, z1)
                    break
        placed.append(o)

    # 6. Push apart dynamic objects that overlap (depth noise), so the physics demo doesn't explode.
    def aabb(o):
        w_, h_, d_ = obj_dims(o); x, y, z = o["position"]
        return np.array([x - w_ / 2, y, z - d_ / 2]), np.array([x + w_ / 2, y + h_, z + d_ / 2])
    for _ in range(3):
        moved = False
        for i in range(len(dyn)):
            for j in range(i + 1, len(dyn)):
                a0, a1 = aabb(dyn[i]); b0, b1 = aabb(dyn[j])
                ov = np.minimum(a1, b1) - np.maximum(a0, b0)
                if (ov > 0.005).all():
                    # if one rests on the other there is no real overlap
                    if dyn[i].get("support") == dyn[j]["label"] or dyn[j].get("support") == dyn[i]["label"]:
                        continue
                    back = dyn[i] if dyn[i]["position"][2] < dyn[j]["position"][2] else dyn[j]
                    back["position"][2] -= float(ov[2]) + 0.005
                    moved = True
        if not moved:
            break
    for o in dyn:
        if o["support"] != "floor":
            continue
        for f in furniture:
            if f["kind"] == "shelf":
                continue
            x0, x1, z0, z1 = footprint(f)
            a0, a1 = aabb(o)
            fy0, fy1 = f["position"][1], f["position"][1] + f["size"][1]
            if f["kind"] == "table":
                continue   # under a table is fine (only legs collide)
            if a0[0] < x1 and a1[0] > x0 and a0[2] < z1 and a1[2] > z0 and a0[1] < fy1 and a1[1] > fy0:
                o["position"][2] = z1 + (a1[2] - a0[2]) / 2 + 0.01    # it is visible, so it is in front

    # 7. Room box: walls where seen, else everything seen + margin; camera must be inside.
    seen = L[valid & (semantic != SEM_CEILING)]
    lo = np.percentile(seen, 1, axis=0); hi = np.percentile(seen, 99, axis=0)
    items_lo, items_hi = [], []
    for f in furniture:
        x0, x1, z0, z1 = footprint(f); items_lo.append([x0, z0]); items_hi.append([x1, z1])
    for o in dyn:
        a0, a1 = aabb(o); items_lo.append([a0[0], a0[2]]); items_hi.append([a1[0], a1[2]])
    ilo = np.min(items_lo, axis=0) if items_lo else np.array([0.0, 0.0])
    ihi = np.max(items_hi, axis=0) if items_hi else np.array([0.0, 0.0])
    m = 0.05
    xmin = bounds["xmin"] if bounds["xmin"] is not None else float(lo[0]) - 0.3
    xmax = bounds["xmax"] if bounds["xmax"] is not None else float(hi[0]) + 0.3
    zmin = bounds["zmin"] if bounds["zmin"] is not None else float(lo[2]) - 0.3
    zmax = bounds["zmax"] if bounds["zmax"] is not None else 0.0
    xmin = min(xmin, ilo[0] - m, -0.5); xmax = max(xmax, ihi[0] + m, 0.5)
    zmin = min(zmin, ilo[1] - m); zmax = max(zmax, ihi[1] + m, 0.6)     # camera at z = 0, keep 0.6 m behind it
    room_w, room_d = xmax - xmin, zmax - zmin
    ox, oz = (xmin + xmax) / 2, (zmin + zmax) / 2
    log(f"room {room_w:.2f} x {room_d:.2f} x {ceiling:.2f} m (w x d x h); sides from walls: "
        f"{[k for k, v in bounds.items() if v is not None] or 'none'}")

    # 8. Mass, friction and a static push estimate per object; shift everything to the room centre.
    def r3(v):
        return [round(float(x), 3) for x in v]
    for f in furniture:
        f["position"] = r3([f["position"][0] - ox, f["position"][1], f["position"][2] - oz])
        f["size"] = r3(f["size"])
        info = class_info(f["class"]); w_, h_, d_ = f["size"]
        f["mass_guess_kg"] = round(float(np.clip(info["density"] * w_ * h_ * d_, *info["mass_range"])), 1)
        f["note"] = "fixed in the physics demo"
    for o in dyn:
        info = class_info(o["class"])
        w_, h_, d_ = obj_dims(o)
        vol = {"sphere": math.pi / 6 * w_ ** 3, "cylinder": math.pi / 4 * w_ ** 2 * h_}.get(o["shape"], w_ * h_ * d_)
        o["mass"] = round(float(np.clip(info["density"] * vol, *info["mass_range"])), 3)
        o["friction"], o["restitution"] = info["friction"], info["restitution"]
        o["mass_source"] = f"class prior: {info['density']} kg/m3 x {vol * 1000:.1f} L, clamped to {info['mass_range']} kg"
        o["push_estimate"] = push_estimate(o, w_, h_, d_, info)
        o["position"] = r3([o["position"][0] - ox, o["position"][1], o["position"][2] - oz])
        o["size"] = r3(o["size"])
        o.pop("_support_fp", None)

    cam_pos = r3([-ox, cam_h, -oz])
    scene = {
        "name": name,
        "units": "meters, y is up, floor at y = 0. Positions are the bottom-center of each item.",
        "room": {"width": round(room_w, 2), "depth": round(room_d, 2), "height": round(ceiling, 2)},
        "furniture": furniture,
        "objects": dyn,
        "twin": {
            "camera": {"position": cam_pos, "height_m": round(cam_h, 3), "pitch_roll_deg": round(tilt, 1),
                       "yaw_correction_deg": round(math.degrees(yaw), 1), "looks": "towards -z",
                       "f_px": cam["f_px"], "image_wh": [W, H]},
            "floor": {"source": floor_src},
            "walls": wall_info,
            "ceiling": {"height_m": round(ceiling, 3), "source": ceil_src},
            "notes": notes,
            "assumptions": [
                "Only the front of each object is seen; depth (thickness) comes from a class prior.",
                "Mass, friction and bounciness come from the class table, not from the photo.",
                "Furniture is axis-aligned with the walls and fixed in place in the physics demo.",
                "push_estimate is a static rule of thumb (push at mid-height); the simulated pusher replaces it.",
            ],
        },
    }
    # Transforms for anyone who wants to map pixels into the room (p_room = R_total @ p_cam + t_total).
    R_total = Ry @ R
    scene["twin"]["camera"]["R_cam_to_room"] = [r3(row) for row in R_total]
    scene["twin"]["camera"]["t_cam_to_room"] = r3((Ry @ np.array([0.0, cam_h, 0.0])) - np.array([ox, 0, oz]))
    return scene


def push_estimate(o, w, h, d, info):
    """Static estimate for a horizontal push at mid-height: does it slide or tip first, and how hard?"""
    m, mu = o["mass"] if "mass" in o else 1.0, info["friction"]
    elevated = o["position"][1] > 0.05
    if o["shape"] == "sphere":
        resp = {"response": "rolls", "force_N": round(0.02 * m * G, 2)}
    else:
        hp = h / 2
        res = []
        for axis, base in (("x", w), ("z", d)):
            f_slide = mu * m * G
            f_tip = m * G * (base / 2) / max(hp, 1e-3)
            res.append((axis, "slides" if f_slide < f_tip else "tips", min(f_slide, f_tip)))
        worst = min(res, key=lambda r: r[2])
        resp = {"response": worst[1], "easiest_axis": worst[0], "force_N": round(worst[2], 2),
                "tips_if_pushed": [r[0] for r in res if r[1] == "tips"]}
    edge = None
    fp = o.get("_support_fp")
    if elevated and fp:
        x, _, z = o["position"]
        edge = float(min(x - fp[0], fp[1] - x, z - fp[2], fp[3] - z))
    risk, why = "low", []
    if info["fragile"]:
        why.append("fragile")
    if elevated:
        why.append(f"on {o.get('support', 'a surface')}")
    if edge is not None and edge < 0.15:
        why.append(f"{edge * 100:.0f} cm from the edge")
    if resp["response"] in ("tips", "rolls"):
        why.append(resp["response"] + " when pushed")
    if (info["fragile"] and (elevated or resp["response"] != "slides")) or (edge is not None and edge < 0.15) \
            or (elevated and resp["response"] == "rolls"):
        risk = "high"
    elif info["fragile"] or resp["response"] != "slides" or elevated:
        risk = "medium"
    resp.update({"risk": risk, "why": why, "elevated": elevated,
                 "edge_distance_m": None if edge is None else round(edge, 3)})
    return resp
