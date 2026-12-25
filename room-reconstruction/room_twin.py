"""room_twin.py: metric depth + indoor masks -> physics-ready room scene.

Pure NumPy, runs on the CPU. Input is what the depth and segmentation stages write:
  depth   HxW metric depth in metres (Depth Anything 3)
  camera  dict with width, height, f_px, cx, cy
  semantic HxW uint8: 0 none, 1 floor, 2 wall, 3 ceiling
  instance HxW int32: 0 none, k = object id k
  objects list of {"id", "class", "label", "score"} for the instance ids

Output: a scene dict in the docs/index.html format (room / furniture / objects),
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
    "unseen support": _c("furniture", "box", 150, 5, 100, 0.5, 0.05, "unknown", (0.5, 0.2, 0.6), 3.0),
    "tall furniture": _c("furniture", "box", 150, 20, 200, 0.5, 0.05, "unknown", (0.6, 0.4, 0.7), 3.0),
    "shelf":        _c("furniture", "shelf", 150, 10, 120, 0.5, 0.05, "wood", (0.3, 0.25, 0.45), 3.0),
    "sofa":         _c("furniture", "box", 80, 30, 120, 0.7, 0.10, "fabric", (0.45, 0.75, 1.0), 3.5),
    "bed":          _c("furniture", "box", 60, 30, 150, 0.7, 0.10, "fabric", (1.0, 1.0, 2.1), 2.5),
    "refrigerator": _c("furniture", "box", 150, 40, 150, 0.4, 0.05, "metal", (0.9, 0.6, 0.8), 2.2),
    "appliance":    _c("furniture", "box", 200, 20, 100, 0.4, 0.05, "metal", (0.9, 0.5, 0.7), 1.5),
    "bathtub":      _c("furniture", "box", 150, 30, 150, 0.4, 0.05, "ceramic", (0.5, 0.6, 0.9), 2.0),
    "fixture":      _c("furniture", "box", 300, 10, 100, 0.5, 0.05, "ceramic", (0.8, 0.3, 0.8), 2.0),
    "ledge":        _c("furniture", "box", 300, 2, 80, 0.5, 0.05, "stone", (0.1, 0.1, 0.3), 4.0),
    # dynamic objects
    "chair":        _c("object", "box", 30, 2, 15, 0.5, 0.05, "wood/plastic", (1.0, 0.4, 0.6), 1.2),
    "armchair":     _c("object", "box", 60, 10, 40, 0.7, 0.10, "fabric", (1.0, 0.6, 0.95), 1.4),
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
    "soft":         _c("object", "box", 50, 0.1, 3, 0.7, 0.05, "fabric", (0.4, 0.05, 0.4), 1.5),
    "clock":        _c("object", "box", 500, 0.2, 2, 0.5, 0.05, "plastic/glass", (0.3, 0.04, 0.15), 0.6, True),
    "fan":          _c("object", "cylinder", 60, 1, 6, 0.5, 0.05, "plastic", (0.8, 0.2, 0.5), 1.6),
    "ball":         _c("object", "sphere", 120, 0.05, 1, 0.7, 0.75, "rubber", (1.0, 0.05, 0.4), 0.5),
    "microwave":    _c("object", "box", 250, 8, 20, 0.5, 0.05, "metal", (0.8, 0.3, 0.5), 0.8),
    "tray":         _c("object", "box", 300, 0.2, 2, 0.4, 0.05, "plastic", (0.7, 0.2, 0.5), 0.7),
    "window":       _c("furniture", "box", 500, 5, 60, 0.4, 0.05, "glass", (0.02, 0.01, 0.03), 4.0),
    "calendar":     _c("object", "box", 100, 0.05, 1, 0.5, 0.05, "paper", (0.03, 0.01, 0.03), 1.2),
    "picture":      _c("object", "box", 300, 0.2, 10, 0.5, 0.05, "wood/glass", (0.05, 0.02, 0.05), 2.0, True),
    "roll":         _c("object", "box", 150, 0.05, 1, 0.5, 0.05, "paper", (0.15, 0.04, 0.1), 1.2),
    "power strip":  _c("object", "box", 400, 0.1, 1, 0.5, 0.05, "plastic", (0.15, 0.03, 0.06), 0.6),
    "scale":        _c("object", "box", 300, 0.5, 4, 0.5, 0.05, "glass/plastic", (1.0, 0.2, 0.35), 0.45),
    "small thing":  _c("object", "box", 200, 0.03, 2, 0.5, 0.05, "unknown", (0.7, 0.02, 0.2), 0.6),      # found as "small object"
    "barrel":       _c("object", "cylinder", 150, 5, 40, 0.5, 0.05, "plastic", (1.0, 0.4, 0.8), 1.2),
    "object":       _c("object", "box", 300, 0.2, 20, 0.5, 0.05, "unknown", (0.8, 0.05, 0.6), 1.5),
}


def class_info(c):
    return CLASSES.get(c, CLASSES["object"])


CHAIRS = ("chair", "armchair", "stool", "bench")

# Sofas and beds are modelled as a seat (height) plus a back rest (thickness) along the far side.
SEAT_BACK = {"sofa": (0.45, 0.22)}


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
# Shape fitting, support and overlap helpers (top-down x, z plane; yaw in degrees like three.js:
# local x axis = (cos yaw, -sin yaw), local z axis = (sin yaw, cos yaw) in world (x, z)).
# ---------------------------------------------------------------------------------------------
def main_cluster(P, cell=0.05, min_share=0.25):
    """Keep the main blob of an object's points in the top-down view.

    Pixels at the edge of a mask often land on the wall or floor next to / behind the object. Those points
    form separate blobs in the top-down view (a wall 30 cm to the side of a sofa). Points are binned on a
    5 cm grid; blobs holding less than `min_share` of the biggest blob's points are dropped."""
    if len(P) < 100:
        return P
    ij = np.floor(P[:, [0, 2]] / cell).astype(np.int64)
    ij -= ij.min(axis=0)
    shape = tuple(ij.max(axis=0) + 1)
    if shape[0] * shape[1] > 4_000_000:
        return P
    cnt = np.zeros(shape, np.int32)
    np.add.at(cnt, (ij[:, 0], ij[:, 1]), 1)
    occ = cnt >= 2                                   # single stray points don't bridge blobs
    lab = components(occ, close=1)
    if lab.max() <= 1:
        return P
    pl = lab[ij[:, 0], ij[:, 1]]
    sizes = np.bincount(pl, minlength=lab.max() + 1); sizes[0] = 0
    keep = np.nonzero(sizes >= min_share * sizes.max())[0]
    out = P[np.isin(pl, keep)]
    return out if len(out) >= 30 else P


def front_layer(P, cam_xz=(0.0, 0.0), gap=0.12, keep_frac=0.5):
    """Keep the nearest surface layer of an object's points.

    A mask often includes background seen THROUGH the object (gaps in a chair back, between legs, under a
    sofa). Those points are far behind the object and make its box too deep. Sort the points by distance
    along the line of sight and cut at the first empty gap (> `gap` m, no points at all) after the nearest
    `keep_frac` of them."""
    if len(P) < 50:
        return P
    off = P[P[:, 1] > 0.03]                 # floor seen between legs / under a table is not the object
    if len(off) >= max(30, 0.15 * len(P)):
        P = off
    # distance along the line of sight to the object (not the plain distance: that mixes up things to the side)
    dx, dz = np.median(P[:, 0]) - cam_xz[0], np.median(P[:, 2]) - cam_xz[1]
    n = math.hypot(dx, dz) or 1.0
    r = (P[:, 0] - cam_xz[0]) * dx / n + (P[:, 2] - cam_xz[1]) * dz / n
    rs = np.sort(r)
    start = int(keep_frac * len(rs))
    jumps = np.nonzero(np.diff(rs[start:]) > gap)[0]
    if len(jumps) == 0:
        return P
    return P[r <= rs[start + jumps[0]] + 1e-9]


def _local(x, z, yaw_deg):
    t = math.radians(yaw_deg); c, s = math.cos(t), math.sin(t)
    return x * c - z * s, x * s + z * c


def _world(u, v, yaw_deg):
    t = math.radians(yaw_deg); c, s = math.cos(t), math.sin(t)
    return u * c + v * s, -u * s + v * c


def fit_footprint(P, info, allow_yaw=False, fixed_depth_axis=None, cam_y=None):
    """Box (or cylinder) footprint from the visible points of one object.

    - trims outliers with percentiles,
    - optionally finds the yaw as the minimum-area rectangle of the visible points (only if clearly better
      than the room-aligned one: a single visible face is a thin line, two faces an L),
    - the axis that points most towards the camera is the depth axis: its far side is hidden, so the box
      starts at the visible front face and extends backwards by a class-prior depth,
    - unless the camera looks down on the top (a table, a cabinet): then the top surface shows the real depth."""
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    p = 1.0 if len(P) > 5000 else 3.0
    corr = 1 / (1 - 2 * p / 100)        # trimmed percentiles cut a little off each side; add it back
    top = float(np.percentile(y, 100 - p)); bottom = max(float(np.percentile(y, p)), 0.0)
    shape = info.get("shape")
    if shape in ("cylinder", "sphere"):
        # round things: width across the line of sight; centre = front + radius
        mx, mz = float(np.median(x)), float(np.median(z))
        yaw_v = math.degrees(math.atan2(mx, mz))        # local z axis points from the camera to the object
        u, v = _local(x, z, yaw_v)
        wdt = float(np.percentile(u, 100 - p) - np.percentile(u, p)) * corr
        front = float(np.percentile(v, p)) if np.median(v) > 0 else float(np.percentile(v, 100 - p))
        sgn = 1.0 if np.median(v) > 0 else -1.0
        cu = float((np.percentile(u, p) + np.percentile(u, 100 - p)) / 2)
        cx, cz = _world(cu, front + sgn * wdt / 2, yaw_v)
        return {"width": wdt, "height": top - bottom, "top": top, "bottom": bottom,
                "size_xz": (wdt, wdt), "center_xz": (cx, cz), "yaw_deg": 0.0, "width_axis": 0}
    yaw = 0.0
    if allow_yaw and len(P) >= 150:
        def area(a):
            u, v = _local(x, z, a)
            return (np.percentile(u, 100 - p) - np.percentile(u, p)) * (np.percentile(v, 100 - p) - np.percentile(v, p))
        angles = np.arange(0, 90, 3.0)
        areas = np.array([area(a) for a in angles])
        best = float(angles[int(np.argmin(areas))])
        if 10 <= best <= 80 and areas.min() < 0.7 * areas[0]:
            yaw = best
    u, v = _local(x, z, yaw)
    eu = (float(np.percentile(u, p)), float(np.percentile(u, 100 - p)))
    ev = (float(np.percentile(v, p)), float(np.percentile(v, 100 - p)))
    mu, mv = (eu[0] + eu[1]) / 2, (ev[0] + ev[1]) / 2
    depth_axis = 1 if fixed_depth_axis == "z" or abs(mv) >= abs(mu) else 0
    e_d, e_w = (ev, eu) if depth_axis == 1 else (eu, ev)
    m_d = mv if depth_axis == 1 else mu
    wdt = (e_w[1] - e_w[0]) * corr
    d_obs = e_d[1] - e_d[0]
    if cam_y is not None and cam_y > top + 0.1:
        tm = y >= top - 0.04                         # the top surface, seen from above
        if tm.sum() >= 30:
            dd = (v if depth_axis == 1 else u)[tm]
            d_top = float(np.percentile(dd, 100 - p) - np.percentile(dd, p)) * corr
            if d_top >= 0.05:
                d_obs = min(d_obs, d_top)
    ratio, dmin, dmax = info["thick"]
    dep = float(np.clip(max(d_obs, ratio * wdt), dmin, dmax))
    sgn = -1.0 if m_d > 0 else 1.0                       # +1: the camera side is the larger coordinate
    front = e_d[1] if sgn > 0 else e_d[0]
    c_d = front - sgn * dep / 2
    c_w = (e_w[0] + e_w[1]) / 2
    if depth_axis == 1:
        su, sv, cu, cv = wdt, dep, c_w, c_d
    else:
        su, sv, cu, cv = dep, wdt, c_d, c_w
    cx, cz = _world(cu, cv, yaw)
    return {"width": wdt, "height": top - bottom, "top": top, "bottom": bottom, "size_xz": (su, sv),
            "center_xz": (cx, cz), "yaw_deg": yaw, "width_axis": 1 - depth_axis}


def obj_dims(o):
    """(w, h, d) of an object in its own frame."""
    if o.get("shape") == "sphere":
        return o["size"][0], o["size"][0], o["size"][0]
    if o.get("shape") == "cylinder":
        return o["size"][0], o["size"][1], o["size"][0]
    return tuple(o["size"])


def obb(it):
    """Top-down oriented box: centre (x, z), half sizes, local axes."""
    w, _, d = obj_dims(it)
    t = math.radians(it.get("yaw", 0) or 0)
    return {"c": np.array([it["position"][0], it["position"][2]], float), "h": (w / 2, d / 2),
            "ax": (np.array([math.cos(t), -math.sin(t)]), np.array([math.sin(t), math.cos(t)]))}


def item_xz_bounds(it):
    b = obb(it)
    ex = abs(b["ax"][0][0]) * b["h"][0] + abs(b["ax"][1][0]) * b["h"][1]
    ez = abs(b["ax"][0][1]) * b["h"][0] + abs(b["ax"][1][1]) * b["h"][1]
    return np.array([b["c"][0] - ex, b["c"][1] - ez]), np.array([b["c"][0] + ex, b["c"][1] + ez])


def footprint(it):
    a0, a1 = item_xz_bounds(it)
    return float(a0[0]), float(a1[0]), float(a0[1]), float(a1[1])


def sat_mtv(A, B):
    """Separating-axis test of two top-down boxes. None if apart, else (depth, unit vector from A to B)."""
    best = None
    d = B["c"] - A["c"]
    for n in (*A["ax"], *B["ax"]):
        ra = sum(h * abs(a @ n) for h, a in zip(A["h"], A["ax"]))
        rb = sum(h * abs(a @ n) for h, a in zip(B["h"], B["ax"]))
        dist = float(d @ n)
        ov = ra + rb - abs(dist)
        if ov <= 0:
            return None
        if best is None or ov < best[0]:
            best = (ov, n * (1.0 if dist >= 0 else -1.0))
    return best


def inside_frac(A, B, n=5):
    """Fraction of box A's footprint that lies over box B (sampled on an n x n grid)."""
    s = (np.arange(n) + 0.5) / n * 2 - 1
    hits = 0
    for i in s:
        for j in s:
            q = A["c"] + i * A["h"][0] * A["ax"][0] + j * A["h"][1] * A["ax"][1] - B["c"]
            if abs(q @ B["ax"][0]) <= B["h"][0] + 1e-6 and abs(q @ B["ax"][1]) <= B["h"][1] + 1e-6:
                hits += 1
    return hits / (n * n)


def y_range(it):
    """Vertical extent that collides: a table only with its top slab (legs are thin)."""
    y0 = it["position"][1]
    h = it["size"][1] if "kind" in it else obj_dims(it)[1]
    if it.get("kind") == "table":
        return y0 + h - 0.04, y0 + h
    return y0, y0 + h


def beyond_wall_side(it, bounds, tol=0.1):
    """Which room wall an item lies completely behind (seen through a doorway), or None."""
    a0, a1 = item_xz_bounds(it)
    if bounds["zmin"] is not None and a1[1] < bounds["zmin"] - tol: return "zmin"
    if bounds["zmax"] is not None and a0[1] > bounds["zmax"] + tol: return "zmax"
    if bounds["xmin"] is not None and a1[0] < bounds["xmin"] - tol: return "xmin"
    if bounds["xmax"] is not None and a0[0] > bounds["xmax"] + tol: return "xmax"
    return None


def _clamp_into(o, sup, margin=0.01):
    """Move o (top-down) so that its footprint lies over sup's top, as far as it fits."""
    A, B = obb(o), obb(sup)
    q = A["c"] - B["c"]
    new = B["c"].copy()
    for k in range(2):
        n = B["ax"][k]
        ra = sum(h * abs(a @ n) for h, a in zip(A["h"], A["ax"]))
        lim = B["h"][k] - ra - margin
        new = new + n * (float(np.clip(q @ n, -lim, lim)) if lim > 0 else 0.0)
    o["position"][0], o["position"][2] = float(new[0]), float(new[1])


HANGS = {"calendar", "picture"}                      # on the wall if one is near, also when a sofa back ends just under it
WALL_MOUNTABLE = {"monitor", "clock", "fan", "power strip", "small thing"} | HANGS      # TVs, clocks and wall fans often hang on the wall


def wall_gap(o, walls):
    """Distance (m) from an item's footprint to the nearest wall plane, and that wall."""
    a0, a1 = item_xz_bounds(o)
    best = (np.inf, None)
    for w_ in walls:
        k = 0 if w_["axis"] == "x" else 1
        g = min(abs(a0[k] - w_["at"]), abs(a1[k] - w_["at"]))
        if a0[k] < w_["at"] < a1[k]:
            g = 0.0
        if g < best[0]:
            best = (g, w_)
    return best


def h_of(it):
    return it["size"][1] if "kind" in it else obj_dims(it)[1]


def window_on_wall(ob, mask, cam, turn, cam_h, L, wall_px, rgb, sides, room, ceiling, log):
    """A window as a flat panel on its wall, or None. Depth on glass is not reliable, so its own depth is not used: the wall next to
    it in the photo says which wall it is, and the outline is put onto that wall along the lines of sight.
    sides: {side: (where the wall was seen, where the room's wall is)}."""
    H, W = mask.shape
    ys, xs = np.nonzero(mask)
    if not sides or len(ys) < 50:
        return None
    r = max(8, int(0.15 * max(np.ptp(ys), np.ptp(xs))))
    ring = np.zeros_like(mask)
    ring[max(0, ys.min() - r):ys.max() + r, max(0, xs.min() - r):xs.max() + r] = True
    near = L[ring & ~mask & wall_px]
    if len(near) < 50:
        return None
    off = {k: float(np.median(np.abs(near[:, 0 if k[0] == "x" else 2] - seen))) for k, (seen, _at) in sides.items()}
    side = min(off, key=off.get)
    if off[side] > 0.35:
        log(f"{ob['label']}: no wall found around it, left out")
        return None
    at, ax = sides[side][1], 0 if side[0] == "x" else 2
    ray = np.stack([(xs - cam["cx"]) / cam["f_px"], (ys - cam["cy"]) / cam["f_px"], np.ones(len(xs))], -1)
    ray = ray * [1, -1, -1] @ turn.T
    ok = ray[:, ax] * at > 1e-3 * abs(at)
    if ok.mean() < 0.9:
        return None
    hit = ray[ok] * (at / ray[ok, ax])[:, None]
    other = 2 - ax
    a0, a1 = np.percentile(hit[:, other], [1, 99]); y0, y1 = np.percentile(hit[:, 1] + cam_h, [1, 99])
    lo, hi = (room[2], room[3]) if ax == 0 else (room[0], room[1])
    a0, a1, y0, y1 = max(a0, lo), min(a1, hi), max(y0, 0.0), min(y1, ceiling)
    if a1 - a0 < 0.15 or y1 - y0 < 0.15:
        return None
    size, pos, thick = [0.0, float(y1 - y0), 0.0], [0.0, float(y0), 0.0], 0.012
    size[other], size[ax] = float(a1 - a0), thick
    pos[other], pos[ax] = float(a0 + a1) / 2, at - math.copysign(thick / 2 + 0.002, at)
    log(f"{ob['label']} is on the wall {side}: {a1 - a0:.2f} x {y1 - y0:.2f} m, {y0:.2f} m above the floor")
    item = {"label": ob["label"], "class": "window", "material": "glass", "confidence": round(float(ob.get("score", 1)), 2),
            "pixels": int(mask.sum()), "mask_id": int(ob["id"]),
            "cut_by_photo_edge": bool(mask[:2].any() or mask[-2:].any() or mask[:, :2].any() or mask[:, -2:].any()),
            "kind": "box", "size": size, "position": pos, "yaw": 0, "movable": False, "mounted": "wall"}
    if rgb is not None:
        item["color"] = "#%02x%02x%02x" % tuple(int(v) for v in np.median(rgb[mask].reshape(-1, 3), axis=0))
    return item


def merge_duplicates(furniture, dyn, notes, log):
    """One real thing found twice (e.g. a wardrobe's upper doors and the whole wardrobe as two
    'cabinet' masks): if most of the smaller box lies inside a bigger one of a similar class, merge
    them into one box (the union)."""
    group = {"cabinet": "case", "wardrobe": "case", "shelf": "case", "tall furniture": "case",
             "refrigerator": "case"}

    def vol_inside(a, b):
        """Fraction of a's box volume inside b's box (axis-aligned)."""
        a0, a1 = item_xz_bounds(a); b0, b1 = item_xz_bounds(b)
        ya = (a["position"][1], a["position"][1] + h_of(a))
        yb = (b["position"][1], b["position"][1] + h_of(b))
        ov = np.clip(np.minimum(a1, b1) - np.maximum(a0, b0), 0, None)
        oy = max(0.0, min(ya[1], yb[1]) - max(ya[0], yb[0]))
        va = float(np.prod(a1 - a0)) * (ya[1] - ya[0])
        return float(ov[0] * ov[1] * oy) / max(va, 1e-9)

    for lst in (furniture, dyn):
        changed = True
        while changed:
            changed = False
            for a in list(lst):
                for b in list(lst):
                    if a is b or a not in lst or b not in lst:
                        continue
                    ca, cb = a["class"], b["class"]
                    if ca == cb == "small thing":        # not the same kind of thing, just both small
                        continue
                    if ca != cb and not (group.get(ca) and group.get(ca) == group.get(cb)):
                        continue
                    if "kind" in a and (a.get("kind") == "table" or b.get("kind") == "table") and ca != cb:
                        continue
                    va = np.prod(item_xz_bounds(a)[1] - item_xz_bounds(a)[0]) * h_of(a)
                    vb = np.prod(item_xz_bounds(b)[1] - item_xz_bounds(b)[0]) * h_of(b)
                    small, big = (a, b) if va <= vb else (b, a)
                    if vol_inside(small, big) < 0.5 and inside_frac(obb(small), obb(big)) < 0.8:
                        continue
                    if inside_frac(obb(small), obb(big)) < 0.5:
                        continue
                    # keep the name of the main mask (more pixels); the box becomes the union
                    if int(small.get("pixels", 0)) > int(big.get("pixels", 0)):
                        small, big = big, small
                    # union box (room-aligned)
                    s0, s1 = item_xz_bounds(small); b0, b1 = item_xz_bounds(big)
                    lo, hi = np.minimum(s0, b0), np.maximum(s1, b1)
                    y0 = min(small["position"][1], big["position"][1])
                    hs, hb = h_of(small), h_of(big)
                    y1 = max(small["position"][1] + hs, big["position"][1] + hb)
                    big["position"] = [float((lo[0] + hi[0]) / 2), float(y0), float((lo[1] + hi[1]) / 2)]
                    if "kind" in big or big.get("shape") == "box":
                        big["size"] = [float(hi[0] - lo[0]), float(y1 - y0), float(hi[1] - lo[1])]
                        big["yaw"] = 0
                    big["pixels"] = int(big.get("pixels", 0)) + int(small.get("pixels", 0))
                    big["merged_from"] = big.get("merged_from", []) + [small["label"]]
                    lst.remove(small)
                    log(f"{small['label']} is part of {big['label']}: merged into one box")
                    notes.append(f"{small['label']} and {big['label']} were the same piece; merged.")
                    changed = True


def place_on_supports(dyn, furniture, notes, log, walls=()):
    """Snap every object onto the highest surface under it (floor, furniture top, shelf board, another object).

    The measured bottom of a small object is noisy (a bottle on a cabinet can come out a few cm inside the
    cabinet, or its centre can fall just off the cabinet's prior-depth footprint), so a surface counts when
    it is under at least 30% of the object's footprint (or within 5 cm of its centre) and no more than
    max(12 cm, 60% of the object's height) above the measured bottom. An object seen clearly above the floor
    with nothing found under it goes onto the nearest surface at that height within 30 cm, or else gets an
    'unseen support' box so it does not drop to the floor in the physics demo.
    A TV / clock / fan high up next to a wall, with nothing right under it, is wall-mounted: it becomes a
    fixed item at its measured height, touching the wall. Returns the number of unseen supports added."""
    dyn.sort(key=lambda o: o["position"][1])
    placed, n_hidden = [], 0
    by_label = {f["label"]: f for f in furniture}

    def surfaces():
        out = []
        for f in furniture:
            t0 = f["position"][1] + f["size"][1]
            tops = (list(f.get("boards", [])) + [t0]) if f["kind"] == "shelf" else [t0]
            out += [(t, f, f["label"]) for t in tops]
        for p in placed:
            if p["shape"] != "sphere" and p.get("class") != "soft":      # cloth and cushions carry nothing
                out.append((p["position"][1] + obj_dims(p)[1], p, p["label"]))
        return out

    mounted = []
    for o in dyn:
        x, y, z = o["position"]
        h = obj_dims(o)[1]
        A = obb(o)
        best = (0.0, None, "floor")
        tol_up = max(0.12, 0.6 * h)
        mountable = o.get("class") in WALL_MOUNTABLE and y > 0.6 and not o.get("_bottom_unseen")
        for t, s, lab in surfaces() if not (o.get("class") in HANGS and mountable and wall_gap(o, walls)[0] < 0.35) else ():
            if t <= best[0] or t > y + tol_up or t < y - (0.05 if mountable else 0.3):
                continue
            B = obb(s)
            near = np.linalg.norm(A["c"] - B["c"]) < 0.05 or inside_frac(A, B) >= 0.3
            if near:
                best = (t, s, lab)
        if best[1] is None and mountable and o["class"] not in HANGS:
            # next to a window ledge and at its height: it stands on the ledge, it does not hang on the wall
            for t, s, lab in surfaces():
                if s["class"] == "ledge" and abs(t - y) < 0.08:
                    B = obb(dict(s, size=[s["size"][0] + 0.2, s["size"][1], s["size"][2] + 0.2]))
                    if inside_frac(A, B) >= 0.3:
                        best = (t, s, lab)
        if best[1] is None and y > 0.25 and not o.get("_bottom_unseen"):
            g, wall = wall_gap(o, walls)
            if wall is not None and g < (0.35 if mountable else 0.15) and (mountable or y > 1.0):
                # hangs on the wall: snap its back against the wall, keep its height
                k = 0 if wall["axis"] == "x" else 2
                a0, a1 = item_xz_bounds(o)
                lo_, hi_ = (a0[0], a1[0]) if k == 0 else (a0[1], a1[1])
                o["position"][k] += (wall["at"] + 0.005 - lo_) if wall["at"] <= (lo_ + hi_) / 2 else \
                    (wall["at"] - 0.005 - hi_)
                o["support"] = "wall"
                mounted.append(o)
                log(f"{o['label']} hangs on the wall at {y:.2f} m: fixed in place")
                notes.append(f"{o['label']}: on the wall at {y:.2f} m (fixed, not a loose object).")
                continue
        if best[1] is None and y > 0.25 and not o.get("_bottom_unseen"):
            # floating: nearest surface at about this height
            cands = []
            for t, s, lab in surfaces():
                if abs(t - y) < 0.25:
                    B = obb(s)
                    q = A["c"] - B["c"]
                    gap = max(abs(q @ B["ax"][0]) - B["h"][0], abs(q @ B["ax"][1]) - B["h"][1], 0.0)
                    if gap < 0.3:
                        cands.append((gap, -t, t, s, lab))
            if cands:
                _, _, t, s, lab = min(cands, key=lambda c: (c[0], c[1]))
                best = (t, s, lab)
            else:
                n_hidden += 1
                w_, _, d_ = obj_dims(o)
                sup = {"label": f"unseen support {n_hidden}", "class": "unseen support", "material": "unknown",
                       "confidence": 0.3, "pixels": 0, "mask_id": 0, "cut_by_photo_edge": False,
                       "color": "#9a9a9a", "kind": "box", "size": [w_ + 0.04, y, d_ + 0.04],
                       "position": [x, 0.0, z], "yaw": o.get("yaw", 0), "movable": False,
                       "found_by": f"added under {o['label']}: it was seen {y:.2f} m above the floor with "
                                   "nothing detected under it"}
                if any(p["class"] in CHAIRS and y < h_of(p) and inside_frac(A, obb(p)) >= 0.25 for p in placed):
                    sup["hidden"] = True       # it lies in a chair: physics needs the block, the picture does not
                furniture.append(sup); by_label[sup["label"]] = sup
                best = (y, sup, sup["label"])
                log(f"{o['label']} floats {y:.2f} m above the floor with nothing under it: "
                    f"added '{sup['label']}' under it")
                notes.append(f"{o['label']}: nothing detected under it, so an '{sup['label']}' box was added.")
        o["position"][1] = float(best[0])
        o["support"] = best[2]
        if best[1] is not None:
            sup = best[1]
            if sup.get("kind") in ("table", "box") and not sup.get("mounted") and (sup.get("yaw", 0) or 0) == 0:
                # Furniture is often partly hidden (a desk behind a chair), so its box is too small. An
                # object seen resting on it is evidence of where its top is: grow the top to hold the
                # object (up to 0.5 m per side) instead of dragging the object onto the visible part.
                o0, o1 = item_xz_bounds(o); s0, s1 = item_xz_bounds(sup)
                lo = np.maximum(np.minimum(s0, o0 - 0.01), s0 - 0.5)
                hi = np.minimum(np.maximum(s1, o1 + 0.01), s1 + 0.5)
                if (lo < s0 - 1e-6).any() or (hi > s1 + 1e-6).any():
                    sup["position"][0], sup["position"][2] = float((lo[0] + hi[0]) / 2), float((lo[1] + hi[1]) / 2)
                    sup["size"][0], sup["size"][2] = float(hi[0] - lo[0]), float(hi[1] - lo[1])
                    sup.setdefault("grown_for", []).append(o["label"])
                    log(f"{sup['label']}: top made bigger to hold {o['label']} (part of it is hidden)")
            _clamp_into(o, sup)
            a0, a1 = item_xz_bounds(sup)
            o["_support_fp"] = (float(a0[0]), float(a1[0]), float(a0[1]), float(a1[1]))
        placed.append(o)
    for o in mounted:              # wall-mounted things are fixed furniture in the physics demo
        dyn.remove(o)
        w_, h_, d_ = obj_dims(o)
        f = {k: v for k, v in o.items() if k not in ("shape", "_bottom_unseen", "_support_fp")}
        f.update(kind="box", size=[w_, h_, d_], movable=False, mounted="wall")
        furniture.append(f)
    return n_hidden


def add_links(furniture, dyn):
    """Say for every item what it touches, so that later steps can keep it there:
    rests_on - "floor" or the label of the thing under it (in a chair: the chair, not the hidden block that stands in for its seat);
    fixed_to - "wall", or the window it belongs to. A window is its own thing: it is in the wall, but what is at the window
    (its ledge, something hung in front of it) is fixed to the window, not to the wall."""
    items = {i["label"]: i for i in furniture + dyn}
    windows = [f for f in furniture if f["class"] == "window"]

    def at_window(it):
        for w in windows:
            k = 0 if w["size"][0] < w["size"][2] else 2                 # the thin side points into the room
            j, y0, y1 = 2 - k, w["position"][1], w["position"][1] + w["size"][1]
            a0, a1 = item_xz_bounds(it)
            along = min(a1[j // 2], w["position"][j] + w["size"][j] / 2) - max(a0[j // 2], w["position"][j] - w["size"][j] / 2)
            near = min(abs(a0[k // 2] - w["position"][k]), abs(a1[k // 2] - w["position"][k])) < 0.15
            mid, top = it["position"][1] + h_of(it) / 2, it["position"][1] + h_of(it)
            high = abs(top - y0) < 0.12 if it["class"] == "ledge" else y0 < mid < y1
            if near and high and along > 0.5 * (a1[j // 2] - a0[j // 2]):
                return w["label"]
        return None

    for it in items.values():
        it.pop("rests_on", None); it.pop("fixed_to", None)
        s = items.get(it.get("support"))
        if it["class"] == "window":
            it["fixed_to"] = "wall"
        elif it.get("mounted") == "wall" or ("kind" in it and it["position"][1] > 0.05):
            it["fixed_to"] = at_window(it) or "wall"
        elif s is not None and s.get("hidden"):
            x, _, z = it["position"]
            near = [(abs(c["position"][0] - x) + abs(c["position"][2] - z), c["label"]) for c in dyn if c["class"] in CHAIRS]
            it["rests_on"] = min(near)[1] if near else s["label"]
        else:
            it["rests_on"] = s["label"] if s is not None else "floor"


def _pairs_to_check(dyn, furniture):
    items = [("d", o) for o in dyn] + [("f", f) for f in furniture]
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            (ka, a), (kb, b) = items[i], items[j]
            if ka == kb == "f" and {a["class"], b["class"]} & (HANGS | {"window"}):
                continue                       # a calendar on the wall behind the sofa's back
            if a.get("support") == b["label"] or b.get("support") == a["label"]:
                continue                       # one rests on the other
            if ka == "f" and kb == "f" and (a["kind"] == "table" or b["kind"] == "table"):
                continue
            # things inside a shelf are on its boards, not in the shelf's walls
            for (kx, x_), (ky, y_) in (((ka, a), (kb, b)), ((kb, b), (ka, a))):
                if kx == "d" and ky == "f" and y_["kind"] == "shelf" and inside_frac(obb(x_), obb(y_)) > 0.5:
                    break
            else:
                ya, yb = y_range(a), y_range(b)
                if min(ya[1], yb[1]) - max(ya[0], yb[0]) <= 0.005:
                    continue
                yield (ka, a), (kb, b)


def find_overlaps(dyn, furniture, min_depth=0.01):
    out = []
    for (_, a), (_, b) in _pairs_to_check(dyn, furniture):
        r = sat_mtv(obb(a), obb(b))
        if r and r[0] > min_depth:
            out.append((a["label"], b["label"], round(float(r[0]), 3)))
    return out


def resolve_overlaps(dyn, furniture, log, rounds=30):
    """Push overlapping items apart along the shortest horizontal direction (minimum translation vector).

    Objects move, furniture moves only when two pieces of furniture overlap (the one further from the camera
    is moved). Whatever rests on a moved item moves with it, and objects stay over their support. If that
    is not enough (two bottles squeezed on a small cabinet), the depth of the item further back is shrunk,
    because depth is the guessed (class-prior) dimension."""
    by_label = {it["label"]: it for it in dyn + furniture}

    def move(it, dx, dz, seen=None):
        seen = seen or set()
        if it["label"] in seen:
            return
        seen.add(it["label"])
        it["position"][0] += dx; it["position"][2] += dz
        for o in dyn:
            if o.get("support") == it["label"]:
                move(o, dx, dz, seen)

    def keep_on_support(o):
        s = by_label.get(o.get("support"))
        if s is not None:
            _clamp_into(o, s)

    moved_total = 0
    for _ in range(rounds):
        moved = False
        for (ka, a), (kb, b) in list(_pairs_to_check(dyn, furniture)):
            r = sat_mtv(obb(a), obb(b))
            if not r or r[0] <= 0.005:
                continue
            depth, n = r
            step = n * (depth + 0.004)
            if ka == "d" and kb == "d":
                move(a, *(-step / 2)); move(b, *(step / 2)); keep_on_support(a); keep_on_support(b)
            elif ka == "d":
                move(a, *(-step)); keep_on_support(a)
            elif kb == "d":
                move(b, *step); keep_on_support(b)
            else:     # furniture / furniture: move the one further from the camera (at x = z = 0)
                far_b = np.hypot(*obb(b)["c"]) >= np.hypot(*obb(a)["c"])
                move(b, *step) if far_b else move(a, *(-step))
            moved = True; moved_total += 1
        if not moved:
            break
    # last resort: shrink the guessed depth of the item further from the camera
    for (ka, a), (kb, b) in list(_pairs_to_check(dyn, furniture)):
        r = sat_mtv(obb(a), obb(b))
        if not r or r[0] <= 0.005:
            continue
        cands = [x for k, x in ((ka, a), (kb, b)) if k == "d" and x.get("shape") == "box"] or \
                [x for k, x in ((ka, a), (kb, b)) if k == "d"]
        if not cands:
            continue
        it = max(cands, key=lambda x: np.hypot(x["position"][0], x["position"][2]))
        B = obb(it)
        k = int(np.argmax([abs(ax @ r[1]) for ax in B["ax"]]))
        idx = 0 if k == 0 else (2 if it.get("shape") == "box" or "kind" in it else 0)
        old = it["size"][idx]
        new = max(old - r[0] - 0.004, 0.4 * old)
        it["size"][idx] = new
        if it.get("shape") == "cylinder":
            pass
        sgn = 1.0 if (B["c"] - obb(a if it is b else b)["c"]) @ B["ax"][k] >= 0 else -1.0
        shift = B["ax"][k] * sgn * (old - new) / 2
        it["position"][0] += float(shift[0]); it["position"][2] += float(shift[1])
        log(f"{it['label']}: depth reduced {old:.2f} -> {new:.2f} m to remove an overlap")
    return moved_total


# ---------------------------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------------------------
def build_room_twin(depth, cam, semantic, instance, objects, rgb=None, name="Reconstructed room",
                    cam_height_guess=1.4, default_ceiling=2.6, find_tall_furniture=True,
                    drop_beyond_wall=True, max_room_m=10.0, log=print):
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

    # Which wall is the real one on each side? Several parallel planes on one side usually mean we see
    # through a doorway into the next room. The room ends at the NEAREST strong wall; planes behind it
    # are "seen through an opening" and objects behind it are not in this room.
    wall_info = []
    bounds = {"xmin": None, "xmax": None, "zmin": None, "zmax": None}
    by_side = {}
    for wa in walls_aligned:
        axis, val = wa["axis"], wa["at"]
        wa["side"] = ("xmin" if val < 0 else "xmax") if axis == "x" else ("zmin" if val < 0 else "zmax")
        if wa["is_wall"]:
            by_side.setdefault(wa["side"], []).append(wa)
    for side, ws in by_side.items():
        strong = max(w_["inliers"] for w_ in ws)
        main = min((w_ for w_ in ws if w_["inliers"] >= 0.25 * strong), key=lambda w_: abs(w_["at"]))
        bounds[side] = main["at"]
        for w_ in ws:
            w_["role"] = "room wall" if w_ is main else (
                "seen through an opening (behind the room wall)" if abs(w_["at"]) > abs(main["at"]) + 0.3
                else "same wall (small offset)")
    for wa in walls_aligned:
        entry = {"axis": wa["axis"], "at_m": round(wa["at"], 3), "side": wa["side"], "inliers": wa["inliers"]}
        entry["note"] = wa.get("role", "front of tall furniture, not a wall") if wa["is_wall"] else \
            "front of tall furniture, not a wall"
        wall_info.append(entry)

    # 4. Objects and furniture from instance masks.
    furniture, dyn = [], []
    for ob in [o for o in objects if o["class"] != "window"]:        # windows come last, when the walls have their place
        m = erode(instance == ob["id"]) & valid
        if m.sum() < 40:
            continue
        info = class_info(ob["class"])
        pts = robust_points(L[m])
        pts = front_layer(main_cluster(pts), cam_xz=(0.0, 0.0))   # drop wall / floor / background seen
        #                                                            next to or through the object
        if len(pts) < 30:
            continue
        kind_or_shape = info["kind"] if info["role"] == "furniture" else info["shape"]
        allow_yaw = info["role"] == "object" and kind_or_shape == "box"
        fit = fit_footprint(pts, info, allow_yaw=allow_yaw, cam_y=cam_h,
                            fixed_depth_axis="z" if kind_or_shape in ("shelf", "table") else None)
        wdt, hgt, top, bottom = fit["width"], fit["height"], fit["top"], fit["bottom"]
        conf = float(ob.get("score", 1.0))
        smax = info["max_size"]
        if wdt > smax or hgt > smax:
            notes.append(f"{ob['label']}: fitted {wdt:.2f} x {hgt:.2f} m is too big for a {ob['class']}, clamped.")
            sz_ = list(fit["size_xz"]); sz_[fit["width_axis"]] = min(sz_[fit["width_axis"]], smax)
            fit["size_xz"] = tuple(sz_)
            wdt, hgt = min(wdt, smax), min(hgt, smax); conf *= 0.5
            top = min(top, bottom + hgt) if bottom > 0.3 else min(top, smax)
        if wdt < 0.02:
            continue
        if hgt < 0.01:                # papers on a chair, a mouse pad: flat, but there
            hgt, top = 0.01, bottom + 0.01
        col = None
        if rgb is not None:
            c = np.median(rgb[m].reshape(-1, 3), axis=0).astype(int)
            col = "#%02x%02x%02x" % tuple(int(v) for v in c)
        full = instance == ob["id"]
        cut = bool(full[:2].any() or full[-2:].any() or full[:, :2].any() or full[:, -2:].any())
        # Is the bottom hidden? (cut by the bottom of the photo, or covered by something nearer the camera)
        bottom_unseen = bool(full[-2:].any())
        if not bottom_unseen:
            cols = np.nonzero(full.any(axis=0))[0]
            low = H - 1 - np.argmax(full[::-1, cols], axis=0)          # lowest mask row per column
            below = np.clip(low + 3, 0, H - 1)
            other = instance[below, cols]
            nearer = (other != ob["id"]) & (other > 0) & (depth[below, cols] < depth[low, cols] - 0.1)
            bottom_unseen = bool(nearer.mean() > 0.5)
            z_own = np.median(depth[m])
            front = [i for i in np.unique(other) if i not in (0, ob["id"])
                     and np.median(depth[(instance == i) & valid]) < z_own - 0.1]
            if ob["class"] in CHAIRS and 0.05 < bottom < 0.9 and np.isin(other, front).mean() > 0.2:
                notes.append(f"{ob['label']}: legs hidden behind something nearer, extended down to the floor.")
                bottom = 0.0; hgt = top; bottom_unseen = True
        if full[-2:].any() and bottom > 0.05:
            notes.append(f"{ob['label']}: bottom is outside the photo, extended down to the floor.")
            bottom = 0.0; hgt = top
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
        sx, sz = fit["size_xz"]
        cx, cz = fit["center_xz"]
        if info["role"] == "furniture":
            item = dict(base, kind=kind_or_shape, size=[sx, top, sz], position=[cx, 0.0, cz], yaw=0, movable=False)
            if kind_or_shape == "box" and bottom > 0.3:
                if bottom_unseen:     # lower part hidden behind something nearer: it stands on the floor
                    notes.append(f"{ob['label']}: lower part hidden, assumed to stand on the floor.")
                else:                 # wall-mounted cabinet / ledge
                    item["size"][1] = hgt; item["position"][1] = bottom
            if col: item["color"] = col
            furniture.append(item)
            if ob["class"] in SEAT_BACK and top > 0.6:
                # a sofa is a seat plus a back rest, not a solid block: things lie on the seat
                seat_h, back_d = SEAT_BACK[ob["class"]]
                d_ax = 2 if fit["width_axis"] == 0 else 0
                away = 1.0 if item["position"][d_ax] > 0 else -1.0     # direction away from the camera
                dep_ = item["size"][d_ax]
                if dep_ > back_d + 0.2:
                    back = dict(item, label=ob["label"] + " back", size=list(item["size"]),
                                position=list(item["position"]))
                    back["size"][d_ax] = back_d
                    back["position"][d_ax] += away * (dep_ - back_d) / 2
                    item["size"][1] = seat_h
                    item["size"][d_ax] = dep_ - back_d
                    item["position"][d_ax] -= away * back_d / 2
                    item["part"] = "seat"; back["part"] = "back rest"
                    furniture.append(back)
        else:
            shape = kind_or_shape
            if shape == "sphere":
                size = [max(wdt, hgt)]
            elif shape == "cylinder":
                size = [wdt, hgt]
            else:
                size = [sx, hgt, sz]
            item = dict(base, shape=shape, size=size, position=[cx, bottom, cz], yaw=round(fit["yaw_deg"], 1),
                        movable=True, _bottom_unseen=bottom_unseen)
            if col: item["color"] = col
            dyn.append(item)

    # 4a. The same piece found twice (two overlapping masks) -> one box.
    merge_duplicates(furniture, dyn, notes, log)

    # 4b. Objects behind the room wall (seen through a doorway) are not part of this room.
    beyond = []
    if drop_beyond_wall:
        for lst in (furniture, dyn):
            for it in list(lst):
                side = beyond_wall_side(it, bounds)
                if side:
                    lst.remove(it)
                    beyond.append({"label": it["label"], "class": it["class"], "behind_wall": side})
        if beyond:
            log("WARNING: left out (behind the room wall, seen through an opening): "
                + ", ".join(b["label"] for b in beyond))
            notes.append("Left out because they are behind the room wall (another room seen through an opening): "
                         + ", ".join(b["label"] for b in beyond) + ".")

    # Shelf boards where objects rest inside a shelf (plus a bottom board).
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

    # 5. Put every object on the surface it stands on (floor, furniture top, shelf board, another object).
    room_walls = [{"axis": k[0], "at": v} for k, v in bounds.items() if v is not None]
    n_hidden = place_on_supports(dyn, furniture, notes, log, walls=room_walls)

    # 6. Remove overlaps (depth noise, class-prior depths), keeping each object on its support,
    #    then check that nothing still interpenetrates.
    for o in (o for o in dyn if o["class"] in CHAIRS):      # a backrest at a window ledge must fit under it, not be squeezed
        near = dict(o, size=[o["size"][0] + 0.4, o["size"][1], o["size"][2] + 0.4])
        for f in (f for f in furniture if f["class"] == "ledge" and sat_mtv(obb(near), obb(f))):
            if 0 < o["position"][1] + h_of(o) - f["position"][1] < 0.12:
                o["size"][1] = f["position"][1] - o["position"][1] - 0.005
    resolve_overlaps(dyn, furniture, log)
    overlaps = find_overlaps(dyn, furniture)
    if overlaps:
        log("WARNING: still overlapping after clean-up: " + "; ".join(
            f"{a} / {b} ({d * 100:.0f} cm)" for a, b, d in overlaps))
        notes.append("Still overlapping after clean-up: " + "; ".join(f"{a} / {b}" for a, b, _ in overlaps) + ".")

    # 7. Room box: the room walls where seen; open sides from the visible FLOOR (not from things seen through
    #    doorways); the camera must be inside. Then a sanity check on the result.
    floor_pts = L[(semantic == SEM_FLOOR) & valid]
    seen = floor_pts if len(floor_pts) > 500 else L[valid & (semantic != SEM_CEILING)]
    lo = np.percentile(seen, 2, axis=0); hi = np.percentile(seen, 98, axis=0)
    src = "floor seen" if len(floor_pts) > 500 else "points seen"
    sides = {}
    for k, v, alt in (("xmin", bounds["xmin"], float(lo[0]) - 0.2), ("xmax", bounds["xmax"], float(hi[0]) + 0.2),
                      ("zmin", bounds["zmin"], float(lo[2]) - 0.2), ("zmax", bounds["zmax"], None)):
        sides[k] = ("wall", v) if v is not None else ((src + " (no wall)", alt) if alt is not None
                                                      else ("behind the camera (not seen)", 0.0))
    # items poking a little through a wall are pushed back inside instead of moving the wall
    for it in furniture + dyn:
        a0, a1 = item_xz_bounds(it)
        dx = dz = 0.0
        if bounds["xmin"] is not None and a0[0] < bounds["xmin"]: dx = bounds["xmin"] - a0[0] + 0.005
        if bounds["xmax"] is not None and a1[0] > bounds["xmax"]: dx = bounds["xmax"] - a1[0] - 0.005
        if bounds["zmin"] is not None and a0[1] < bounds["zmin"]: dz = bounds["zmin"] - a0[1] + 0.005
        if bounds["zmax"] is not None and a1[1] > bounds["zmax"]: dz = bounds["zmax"] - a1[1] - 0.005
        it["position"][0] += dx; it["position"][2] += dz
    items_lo, items_hi = [], []
    for it in furniture + dyn:
        a0, a1 = item_xz_bounds(it); items_lo.append(a0); items_hi.append(a1)
    ilo = np.min(items_lo, axis=0) if items_lo else np.array([0.0, 0.0])
    ihi = np.max(items_hi, axis=0) if items_hi else np.array([0.0, 0.0])
    m_ = 0.05
    xmin = min(sides["xmin"][1], ilo[0] - m_, -0.5); xmax = max(sides["xmax"][1], ihi[0] + m_, 0.5)
    zmin = min(sides["zmin"][1], ilo[1] - m_); zmax = max(sides["zmax"][1], ihi[1] + m_, 0.6)  # 0.6 m behind camera
    windows = [w for w in (window_on_wall(ob, instance == ob["id"], cam, Ry @ R, cam_h, L, (semantic == SEM_WALL) & valid, rgb,
                                          {k: (bounds[k], v) for k, v in (("xmin", xmin), ("xmax", xmax), ("zmin", zmin)) if bounds[k] is not None},
                                          (xmin, xmax, zmin, zmax), ceiling, log) for ob in objects if ob["class"] == "window") if w]
    furniture += windows
    notes += [f"{w['label']}: a flat panel on the wall, not an opening." for w in windows]
    room_w, room_d = xmax - xmin, zmax - zmin
    warnings_room = []
    open_sides = [k for k in ("xmin", "xmax", "zmin") if bounds[k] is None]
    if len(open_sides) >= 2:
        warnings_room.append(f"no wall seen on {len(open_sides)} sides ({', '.join(open_sides)}): "
                             "those sides end where the visible floor ends")
    if beyond:
        warnings_room.append(f"{len(beyond)} item(s) behind the room wall were left out")
    if any(w_.get("role", "").startswith("seen through") for w_ in walls_aligned):
        warnings_room.append("part of another room is visible through an opening")
    for nm, v in (("width", room_w), ("depth", room_d)):
        if v > max_room_m:
            warnings_room.append(f"room {nm} {v:.1f} m is more than {max_room_m:.0f} m, clamped")
        elif v < 1.5:
            warnings_room.append(f"room {nm} {v:.1f} m is very small")
    if room_w > max_room_m:
        c_ = (xmin + xmax) / 2; xmin, xmax = c_ - max_room_m / 2, c_ + max_room_m / 2; room_w = max_room_m
    if room_d > max_room_m:
        zmin = zmax - max_room_m; room_d = max_room_m
    reliable = len(open_sides) < 2 and room_w <= max_room_m and room_d <= max_room_m
    ox, oz = (xmin + xmax) / 2, (zmin + zmax) / 2
    log(f"room {room_w:.2f} x {room_d:.2f} x {ceiling:.2f} m (w x d x h); sides from walls: "
        f"{[k for k, v in bounds.items() if v is not None] or 'none'}")
    if not reliable:
        log("WARNING: room size is unreliable (" + "; ".join(warnings_room) + "). "
            "Walls are only placed where they were seen; treat the other sides as a guess.")
    elif warnings_room:
        log("note: " + "; ".join(warnings_room))
    room_extent = {"sides": {k: v[0] for k, v in sides.items()}, "reliable": bool(reliable),
                   "warnings": warnings_room, "left_out_behind_wall": beyond}


    # 8. Mass, friction and a static push estimate per object; shift everything to the room centre.
    def r3(v):
        return [round(float(x), 3) for x in v]
    lab_ = {it["label"]: it for it in furniture + dyn}
    for o in dyn:                     # support outline for the edge distance (before anything is shifted)
        o.pop("_support_fp", None); o.pop("_bottom_unseen", None)
        if o.get("support") in lab_:
            o["_support_fp"] = footprint(lab_[o["support"]])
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

    add_links(furniture, dyn)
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
            "room_extent": room_extent,
            "ceiling": {"height_m": round(ceiling, 3), "source": ceil_src},
            "notes": notes,
            "validation": {"overlaps_after_cleanup": [list(o) for o in overlaps], "ok": not overlaps},
            "assumptions": [
                "Only the front of each object is seen; depth (thickness) comes from a class prior.",
                "Mass, friction and bounciness come from the class table, not from the photo.",
                "Furniture is axis-aligned with the walls and fixed in place in the physics demo; objects may be turned (yaw).",
                "push_estimate is a static rule of thumb (push at mid-height); the simulated pusher replaces it.",
            ],
        },
    }
    # Transforms for anyone who wants to map pixels into the room (p_room = R_total @ p_cam + t_total).
    R_total = Ry @ R
    scene["twin"]["camera"]["R_cam_to_room"] = [r3(row) for row in R_total]
    scene["twin"]["camera"]["t_cam_to_room"] = r3((Ry @ np.array([0.0, cam_h, 0.0])) - np.array([ox, 0, oz]))
    return scene


def repair_scene(scene, log=print):
    """Re-run the support and overlap clean-up on an existing room_scene.json (made by an older version),
    without the photo, depth or masks. Sizes are kept; positions are fixed so that objects rest on
    what is under them and nothing interpenetrates. Returns the scene (changed in place)."""
    cam = scene.get("twin", {}).get("camera", {}).get("position", [0.0, 0.0, 0.0])
    cx, cz = float(cam[0]), float(cam[2])
    furniture, dyn = scene.get("furniture", []), scene.get("objects", [])
    for it in furniture + dyn:                       # work with the camera at x = z = 0, like build_room_twin
        it["position"] = [float(it["position"][0]) - cx, float(it["position"][1]), float(it["position"][2]) - cz]
        it.setdefault("yaw", 0)
    notes = scene.setdefault("twin", {}).setdefault("notes", [])
    place_on_supports(dyn, furniture, notes, log)
    resolve_overlaps(dyn, furniture, log)
    overlaps = find_overlaps(dyn, furniture)
    lab_ = {it["label"]: it for it in furniture + dyn}
    for it in furniture + dyn:
        it["position"] = [round(it["position"][0] + cx, 3), round(it["position"][1], 3), round(it["position"][2] + cz, 3)]
        it["size"] = [round(float(v), 3) for v in it["size"]]
    for o in dyn:
        o.pop("_support_fp", None)
        if "push_estimate" in o and o.get("support") in lab_:
            info = class_info(o.get("class", "object"))
            o["_support_fp"] = footprint(lab_[o["support"]])
            o["push_estimate"] = push_estimate(o, *obj_dims(o), info)
            o.pop("_support_fp", None)
    for f in furniture:
        if f.get("class") == "unseen support":
            f.setdefault("mass_guess_kg", 20.0); f.setdefault("note", "fixed in the physics demo")
    scene["twin"]["validation"] = {"overlaps_after_cleanup": [list(o) for o in overlaps], "ok": not overlaps}
    if overlaps:
        log("WARNING: still overlapping: " + "; ".join(f"{a} / {b}" for a, b, _ in overlaps))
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
