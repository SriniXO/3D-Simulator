"""Assemble the per-actor meshes into the Phase 0 world frame and export GLB.

World frame = scene.json's: three.js style, y up, x right, camera looks along -z, origin on the road
under the camera. glTF is y-up too, so the GLBs drop straight into three.js.
"""
import json
from pathlib import Path

from PIL import Image

import numpy as np
import cv2
import trimesh

BODY_COLOR = np.array([166, 189, 219, 255], np.uint8)
BOX_COLOR = {"car": (231, 76, 60), "bus": (243, 156, 18), "truck": (211, 84, 0), "person": (46, 204, 113),
             "bicycle": (52, 152, 219), "motorcycle": (155, 89, 182)}


def project_iou(v_cam, faces, K, mask, hidden=None):
    """Rasterise the mesh with the Phase 0 camera and compare with the Phase 0 mask (1.0 = perfect overlap).

    hidden: pixels of things that may stand in front; mesh parts that fall there don't count as wrong.
    """
    H, W = mask.shape
    z = v_cam[:, 2]
    if (z <= 0.05).any():
        keep = (z[faces] > 0.05).all(1)
        faces = faces[keep]
    uv = np.stack([K[0, 0] * v_cam[:, 0] / v_cam[:, 2] + K[0, 2], K[1, 1] * v_cam[:, 1] / v_cam[:, 2] + K[1, 2]], -1)
    tris = np.round(uv[faces] * 4).astype(np.int32)          # 2 bits of sub-pixel precision
    ren = np.zeros((H, W), np.uint8)
    for t in tris:   # one triangle at a time: fillPoly on a list uses even-odd filling, which cancels overlaps
        cv2.fillConvexPoly(ren, t, 1, lineType=cv2.LINE_8, shift=2)
    ren = ren.astype(bool)
    seen = ren if hidden is None else ren & ~(hidden & ~mask)
    inter, union = (seen & mask).sum(), (seen | mask).sum()
    return (float(inter / union) if union else 0.0), ren


def footprint(v_w):
    """Bottom centre, height, and the length/width/yaw of the footprint from a PCA of the x-z points."""
    y0, y1 = float(v_w[:, 1].min()), float(v_w[:, 1].max())
    xz = v_w[:, [0, 2]]
    c = xz.mean(0)
    evals, evecs = np.linalg.eigh(np.cov((xz - c).T))
    major = evecs[:, 1]
    proj_major, proj_minor = (xz - c) @ major, (xz - c) @ evecs[:, 0]
    length = float(np.percentile(proj_major, 99) - np.percentile(proj_major, 1))
    width = float(np.percentile(proj_minor, 99) - np.percentile(proj_minor, 1))
    mid = c + major * (np.percentile(proj_major, 99) + np.percentile(proj_major, 1)) / 2 \
            + evecs[:, 0] * (np.percentile(proj_minor, 99) + np.percentile(proj_minor, 1)) / 2
    # yaw of the long axis about +y, 0 = pointing along -z (away from the camera), folded to [-90, 90)
    yaw = float(np.degrees(np.arctan2(major[0], -major[1])))
    yaw = (yaw + 90) % 180 - 90
    return [float(mid[0]), y0, float(mid[1])], y1 - y0, length, width, yaw


def box_mesh(act, color):
    w, h, l = act.get("width_m") or 0.5, act.get("height_m") or 1.0, act.get("length_m") or 1.0
    m = trimesh.creation.box(extents=[w, h, l])
    m.apply_translation([0, h / 2, 0])
    if act.get("yaw_deg"):                                   # known for room objects, None for Phase 0 actors
        m.apply_transform(trimesh.transformations.rotation_matrix(np.radians(act["yaw_deg"]), [0, 1, 0]))
    m.visual.vertex_colors = np.array([*color, 255], np.uint8)
    return m


def decimate(mesh, max_faces):
    if len(mesh.faces) <= max_faces:
        return mesh
    try:
        small = mesh.simplify_quadric_decimation(face_count=max_faces)
        # simplifying drops the vertex colours: take each one from the nearest original vertex
        from scipy.spatial import cKDTree
        near = cKDTree(mesh.vertices).query(small.vertices)[1]
        small.visual.vertex_colors = np.asarray(mesh.visual.vertex_colors)[near]
        return small
    except Exception as e:  # fast-simplification missing or failed: keep the full mesh
        print("    (decimation skipped:", e, ")")
        return mesh


def render_depth(v_cam, faces, K, shape):
    """Depth image of the mesh (0 = nothing there): far triangles are painted first."""
    z = v_cam[:, 2]
    f = faces[(z[faces] > 0.05).all(1)]
    img = np.zeros(shape, np.float32)
    if not len(f):
        return img
    zs = np.maximum(z, 0.05)
    uv = np.stack([K[0, 0] * v_cam[:, 0] / zs + K[0, 2], K[1, 1] * v_cam[:, 1] / zs + K[1, 2]], -1)
    tris = np.round(np.clip(uv, -4000, 4000)[f] * 16).astype(np.int32)
    zf = z[f].mean(1)
    for i in np.argsort(-zf):
        cv2.fillConvexPoly(img, tris[i], float(zf[i]), lineType=cv2.LINE_8, shift=4)
    return img


def hidden_area(instance, depth, aid):
    """Pixels of other detected things that may stand in front of this one. The mesh may cover them freely."""
    own = np.median(depth[(instance == aid) & np.isfinite(depth)])
    out = np.zeros(instance.shape, bool)
    for j in np.unique(instance):
        if j not in (0, aid):
            m = instance == j
            if np.nanmedian(depth[m]) < 1.1 * own:       # clearly further away = behind, not in front
                out |= m
    return out


def seat_height(v_w, faces):
    """How high the seat of a chair's mesh is: the middle height of its flat parts between the legs and the arms. None if unclear."""
    t = v_w[faces]
    cr = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    area = np.linalg.norm(cr, axis=1)
    y, top = t[:, :, 1].mean(1), v_w[:, 1].max()
    flat = (np.abs(cr[:, 1]) > 0.85 * area) & (y > 0.3 * top) & (y < 0.7 * top) & (area > 0)
    if area[flat].sum() < 0.05:                              # m2, both sides of the seat counted
        return None
    o = np.argsort(y[flat])
    share = np.cumsum(area[flat][o])
    return float(y[flat][o][np.searchsorted(share, share[-1] / 2)])


def chair_room(v_w, seat):
    """The free space above a chair's seat, from its mesh: which way the back is, and how far in the back and the arms
    reach at each height. Returns a function: world points -> how far (m) each one is past them."""
    xz, y = v_w[:, [0, 2]], v_w[:, 1]
    mid = xz[np.abs(y - seat) < 0.04].mean(0)
    high = xz[y > seat + 0.6 * (y.max() - seat)].mean(0) - mid           # the upper part of a chair is its back
    if np.linalg.norm(high) < 0.05:
        return None                                                      # a stool: nothing to stay inside of
    back = high / np.linalg.norm(high)
    side = np.array([-back[1], back[0]])
    b, s = (xz - mid) @ back, (xz - mid) @ side
    levels = np.arange(seat + 0.03, y.max(), 0.03)
    lim = np.full((3, len(levels)), np.inf)
    for i, lv in enumerate(levels):
        at = np.abs(y - lv) < 0.02
        for k, (along, across) in enumerate(((b, s), (s, b), (-s, b))):
            m = at & (along > 0.1) & (np.abs(across) < 0.15)
            if m.sum() > 5:
                lim[k, i] = np.percentile(along[m], 10)

    def past(p):
        q, h = p[:, [0, 2]] - mid, p[:, 1]
        i = np.clip(np.round((h - levels[0]) / 0.03).astype(int), 0, len(levels) - 1)
        out = np.stack([q @ back - lim[0, i], q @ side - lim[1, i], -(q @ side) - lim[2, i]]).max(0)
        return np.where(h > levels[-1] + 0.015, 0.0, np.maximum(out, 0.0))
    return past


def fit_pose(v_cam, faces, K, mask, hidden, depth, n, d, on_floor, long_side=240, chair=None):
    """Correct SAM 3D Objects' size and position (it only estimates them) against the photo.

    Finds the size, the shift on the photo, the distance and a small turn about the vertical that make the mesh
    outline match the mask, its surface match the measured depth and, for things on the floor, its base touch the
    floor.

    chair: the chair this thing lies in (see chairs in assemble). Then the thing always ends on the seat: its top stays
    and the rest is pressed together, as a bag does. It may also get thinner away from the camera, where SAM 3D only
    guesses, to stay inside the back and the arms and not to cover the parts of the chair that the photo shows. All of it is solved together: moving the mesh onto the floor on its own would slide it off its pixels.
    """
    from scipy.optimize import minimize
    H, W = mask.shape
    r = min(1.0, long_side / max(H, W))
    w, h = int(round(W * r)), int(round(H * r))
    Ks = np.diag([w / W, h / H, 1.0]) @ K
    small = lambda x: cv2.resize(x.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    m, use = small(mask), ~small(hidden & ~mask)
    dep = cv2.resize(np.where(np.isfinite(depth), depth, 0).astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
    inner = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & (dep > 0.05)
    if m.sum() < 20 or inner.sum() < 5:
        return v_cam, None
    lite = decimate(trimesh.Trimesh(v_cam, faces, process=False), 3000)
    lv, lf = np.asarray(lite.vertices), np.asarray(lite.faces)
    c0 = (v_cam.min(0) + v_cam.max(0)) / 2
    tall = max(float(np.ptp(v_cam @ n)), 0.05)
    ahead = np.array([0, 0, 1.0]) - n[2] * n                                # away from the camera, level with the floor
    ahead /= np.linalg.norm(ahead)
    N = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])

    def move(p, v):
        size, right, down, dist, turn = p[:5]
        R = np.eye(3) + np.sin(turn) * N + (1 - np.cos(turn)) * N @ N
        c = c0 + c0[2] * np.array([right, down, 0.0])
        v = np.exp(dist) * (np.exp(size) * (v - c0) @ R.T + c)          # exp(dist) keeps the outline as it is
        if chair:
            q = (v - v.mean(0)) @ ahead
            v = v + np.outer(q * (np.exp(min(p[5], 0.0)) - 1), ahead)
            v = v + np.outer(on_seat(v @ n + d, chair["seat"]), n)
        return v

    def score(p):
        v = move(p, lv)
        ren = render_depth(v, lf, Ks, (h, w))
        on = (ren > 0) & use
        union = (on | m).sum()
        iou = (on & m).sum() / union
        both = (ren > 0) & inner
        dz = np.minimum(np.abs(np.log(ren[both] / dep[both])), 0.3).mean() if both.any() else 0.3
        wrong = 0.0
        if chair:                                         # nearer than a part of the chair that is seen, or behind one that is not
            c = chair_depth
            wrong = float(((ren > 0) & (c > 0) & ((chair_seen & (ren < c)) | (m & (ren > c)))).sum() / m.sum())
            if chair["past"]:
                wrong += float(np.minimum(chair["past"](v @ T[:3, :3].T + T[:3, 3]) / 0.05, 1).mean())
        return iou, dz, float((v @ n).min() + d), wrong

    def loss(p):
        iou, dz, gap, wrong = score(p)
        floor = 0.5 * min(abs(gap) / (tall * np.exp(p[0] + p[3])), 1.0) if on_floor else 0.0
        thin = 0.1 * abs(p[5]) + 5.0 * max(0.0, -p[5] - 0.6, p[5]) if chair else 0.0
        far = max(0.0, abs(p[0]) - 0.7) + max(0.0, abs(p[3]) - 0.7) + max(0.0, abs(p[4]) - 0.35)
        return (1 - iou) + 2.0 * dz + floor + 0.1 * abs(p[4]) + 5.0 * far + wrong + thin

    if chair:
        T = chair["T"]
        chair_depth = render_depth(chair["v_cam"], chair["faces"], Ks, (h, w))
        chair_seen = small(chair["mask"])
    dims = 6 if chair else 5
    start = np.zeros(dims)
    ren = render_depth(lv, lf, Ks, (h, w)) > 0
    starts = [start]
    if (ren & use).any():                                 # second start: same area and centre as the mask
        a, b = np.argwhere(ren & use), np.argwhere(m)
        dy, dx = b.mean(0) - a.mean(0)
        starts.append(np.array([np.clip(0.5 * np.log(len(b) / len(a)), -0.5, 0.5), dx / Ks[0, 0], dy / Ks[1, 1]] + [0.0] * (dims - 3)))
    steps = np.array([0.12, 0.06, 0.06, 0.12, 0.1, -0.2][:dims])
    best = None
    for s0 in starts:
        for shrink in (1.0, 0.4):                         # restart once: Nelder-Mead can stall
            simplex = np.vstack([s0] + [s0 + shrink * steps[i] * np.eye(dims)[i] for i in range(dims)])
            res = minimize(loss, s0, method="Nelder-Mead",
                           options={"initial_simplex": simplex, "maxfev": 50 * dims, "xatol": 1e-3, "fatol": 1e-4})
            s0 = res.x
        if best is None or res.fun < best.fun:
            best = res
    if best.fun >= loss(start):
        best.x = start
    p = best.x
    (i0, _, _, _), (i1, z1, g1, wrong) = score(start), score(p)
    extra = {"in_chair_wrong": round(wrong, 3), "thickness_factor": round(float(np.exp(min(p[5], 0.0))), 2)} if chair else {}
    return move(p, v_cam), {"outline_match_before": round(float(i0), 3), "outline_match_after": round(float(i1), 3),
                            "size_factor": round(float(np.exp(p[0] + p[3])), 3), "distance_factor": round(float(np.exp(p[3])), 3),
                            "turn_deg": round(float(np.degrees(p[4])), 1), "depth_error_pct": round(100 * float(z1), 1),
                            "floor_gap_m": round(g1, 3) if on_floor else None, **extra}


def on_seat(h, seat):
    """How far each point must go up or down so that the thing ends on the seat. h: heights of its points (m)."""
    lo, hi = h.min(), h.max()
    k = np.clip((hi - seat) / max(hi - lo, 1e-6), 0.6, 1.0)               # top stays, the rest is pressed together
    return seat + (h - lo) * k - h


def upright(v, n, most=30.0, leaning=False):
    """Turn a thing so that it stands on its own feet on a level floor, as it would come to rest. SAM 3D often makes it lean a
    few degrees, and then some legs hang in the air. n: up. Returns the points and the angle (deg). A thing that would have
    to turn more than `most` is not standing (or it is unclear) and stays as it is.
    leaning: a sheet against a wall. It keeps its lean and is only turned like a clock hand, until its lower edge is level."""
    from scipy.spatial import ConvexHull
    c, p = v.mean(0), v
    if leaning:                                          # as if it were a thick block, so that it cannot tip forwards
        front = np.linalg.eigh(np.cov((v - c).T))[1][:, 0]
        front = front - (front @ n) * n
        if np.linalg.norm(front) < 0.5:                  # it lies flat
            return v, 0.0
        front /= np.linalg.norm(front)
        p = v - np.outer((v - c) @ front, front)
        p = np.vstack([p - front, p + front])
    hull = ConvexHull(p)
    N, D = hull.equations[:, :3], hull.equations[:, 3]
    down = -n
    for _ in range(50):                                  # tip over the edge of the side it stands on until it stands still
        s = N @ down
        k = N[np.argmin(np.where(s > 1e-9, -(N @ c + D) / np.maximum(s, 1e-9), np.inf))]
        if k @ down > 1 - 1e-9:
            break
        down = k
    a = float(np.degrees(np.arccos(np.clip(-down @ n, -1, 1))))
    axis = np.cross(down, -n)
    if a > most or np.linalg.norm(axis) < 1e-9:
        return v, 0.0 if a <= most else a
    return (v - c) @ trimesh.transformations.rotation_matrix(np.radians(a), axis)[:3, :3].T + c, a


def flat_on_wall(v, n, most=30.0):
    """The same for a flat thing on a wall (a TV): its front becomes vertical and its long side level."""
    c = v.mean(0)
    size, ax = np.linalg.eigh(np.cov((v - c).T))
    front, long_ = ax[:, 0], ax[:, 2]
    if size[0] > 0.1 * size[1] or abs(long_ @ n) > 0.5:  # not flat, or hanging upright like a calendar
        return v, 0.0
    f2 = front - (front @ n) * n
    f2 /= np.linalg.norm(f2)
    l2 = np.cross(n, f2)
    l2 = l2 if l2 @ long_ > 0 else -l2
    R = np.stack([f2, l2, np.cross(f2, l2)], 1) @ np.stack([front, long_, np.cross(front, long_)])
    a = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
    return ((v - c) @ R.T + c, a) if a <= most else (v, a)


def spread(v, f, count=200000):
    """Points all over a shape: a flat table top has only a few big triangles."""
    t, rng = v[f], np.random.default_rng(0)
    area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    t = t[rng.choice(len(t), count, p=area / area.sum())]
    a, b = np.sqrt(rng.random((len(t), 1))), rng.random((len(t), 1))
    return np.vstack([v, (1 - a) * t[:, 0] + a * (1 - b) * t[:, 1] + a * b * t[:, 2]])


def on_top(v_w, below, about, soft=False):
    """The height (m) the lowest point of a thing should have to lie on another thing's shape: at most a tenth of it may be
    inside, for cushions and cloth half. Only the level part of the lower shape near the height `about` counts, so not a
    sofa's back. None if the thing is not above it."""
    cell = lambda p: map(tuple, np.floor(p[:, [0, 2]] / 0.02).astype(int))
    v, pts = below[0], spread(*below)
    top, base = {}, {}
    for k, y in zip(cell(pts), pts[:, 1]):
        top[k] = max(top.get(k, -9.0), y)
    for k, y in zip(cell(v_w), v_w[:, 1]):
        base[k] = min(base.get(k, 9.0), y)
    both = np.array([(base[k], top[k]) for k in base if abs(top.get(k, -9.0) - about) < 0.15])
    if len(both) < 0.3 * len(base):
        # a mouse on its pad: the pad's sheet has a hole there, because the photo shows the mouse and not what is under it
        flat = np.array([(*k, y) for k, y in top.items() if abs(y - about) < 0.15])
        if not len(flat):
            return None
        at, lo, hi = np.array(list(base)), flat[:, :2].min(0), flat[:, :2].max(0)
        thin = np.ptp(v[:, 1]) < 0.02
        return float(np.median(flat[:, 2])) if thin and ((at >= lo) & (at <= hi)).all(1).mean() > 0.6 else None
    both = both[np.abs(both[:, 1] - np.median(both[:, 1])) < 0.05]
    return float(v_w[:, 1].min() - np.percentile(both[:, 0] - both[:, 1], 50 if soft else 10))


def under_it(v_w, on, shapes, supports, about, soft=False):
    """(height, label) of what a thing really lies on: `on`, or when it is not above that, what `on` itself lies on (a case
    behind the mousepad lies on the table). shapes: label -> (points, faces), supports: label -> what that thing rests on."""
    k = on
    while k in shapes:
        if (y := on_top(v_w, shapes[k], about, soft)) is not None:
            return y, k
        k = supports.get(k)
    return None, on


def too_tall(height, act):
    """Is the shape of a small thing far taller than what was measured in the photo? Then SAM 3D made up what is underneath,
    such as a neck under a mouse."""
    small = max(act.get("width_m") or 9.0, act.get("length_m") or 9.0) < 0.2
    high = act.get("height_m") or 9.0
    return small and height > max(2 * high, high + 0.03)


def reach(h, rest):
    """How far each point must go up or down so that the lowest one is at `rest`. Only the lower part is pressed together or
    stretched, by at most 30%, because the photo shows the upper part best. A thin thing moves as a whole."""
    lo = h.min()
    part = max(min(abs(rest - lo) / 0.3, float(np.ptp(h))), 1e-9)
    return (rest - lo) * (np.clip(1 - (h - lo) / part, 0, 1) if part < np.ptp(h) else 1.0)


def slide(v, n, d, rest, most):
    """Move a thing along the lines of sight to the height `rest`: it stays on its place in the photo and only gets nearer
    or further away, by at most `most` metres."""
    low = v[np.argmin(v @ n)]
    s = (rest - d) / float(low @ n)                      # the camera is at height d
    if not 0.5 < s < 2:
        return v
    far = abs(s - 1) * np.linalg.norm(v.mean(0))
    return v * (1 + (s - 1) * min(1.0, most / max(far, 1e-9)))


def sheet(mask, depth, rgb, K, T, below, about, lift=0.01, stiff=False):
    """A cloth as a thin sheet: its pixels of the photo, laid onto the thing below along the lines of sight. SAM 3D would make
    a solid lump of it. Where it goes past the front edge of the seat, it hangs straight down. Only the side the camera sees.
    stiff: papers and the like stay level instead. below: (points, faces) of the shape it lies on, None for the floor. Returns points (camera frame), faces, colours or None."""
    H, W = mask.shape
    step = 1 if mask.sum() < 15000 else 2
    ys, xs = np.arange(0, H, step), np.arange(0, W, step)
    on = mask[::step, ::step]
    X, Y = np.meshgrid(xs, ys)
    ray = np.stack([(X - K[0, 2]) / K[0, 0], (Y - K[1, 2]) / K[1, 1], np.ones(X.shape)], -1)
    R, t = T[:3, :3], T[:3, 3]
    w = ray @ R.T                                        # the same rays in the room; the camera is at t
    if below is None:
        z = np.where(w[..., 1] < -1e-3, -t[1] / np.minimum(w[..., 1], -1e-3), 0.0)
    else:
        v, f = trimesh.remesh.subdivide_to_size(*below, 0.02, max_iter=12)      # render_depth gives each triangle one depth
        z = render_depth((v - t) @ R, f, K, (H, W))[::step, ::step].astype(float)
        hit = on & (z > 0)
        high = (t + w * z[..., None])[..., 1]
        flat = hit & (np.abs(high - about) < 0.15)
        if flat.sum() < 50:
            return None
        seat = float(np.median(high[flat]))
        pts = spread(v, f)
        pts = pts[(pts[:, 1] > seat - 0.12) & (pts[:, 1] < seat + 0.03)]
        c, axes = pts[:, [0, 2]].mean(0), np.linalg.eigh(np.cov((pts[:, [0, 2]] - pts[:, [0, 2]].mean(0)).T))[1]
        front, side = axes[:, 0], axes[:, 1]             # the short way of a sofa is its front to back
        front = front if front @ (t[[0, 2]] - c) > 0 else -front
        along = ((t + w * z[..., None])[flat][:, [0, 2]] - c) @ side
        near = np.abs((pts[:, [0, 2]] - c) @ side - np.median(along)) < np.ptp(along) / 2 + 0.02
        edge = np.percentile((pts[near][:, [0, 2]] - c) @ front, 99)
        speed = w[..., [0, 2]] @ front
        zf = (edge - (t[[0, 2]] - c) @ front) / np.where(np.abs(speed) < 1e-6, 1e-6, speed)      # where a ray meets the front
        past = (zf > 0) & (t[1] + w[..., 1] * zf < seat)
        z = np.where(past, zf, z)
        if stiff:
            z = np.where(w[..., 1] < -1e-3, (np.percentile(high[flat], 80) - t[1]) / np.minimum(w[..., 1], -1e-3), 0.0)
    good = on & (z > 0)
    if good.sum() < 50:
        return None
    blur = lambda a, s: cv2.GaussianBlur(np.where(good, a, 0).astype(np.float32), (0, 0), s) / np.maximum(
        cv2.GaussianBlur(good.astype(np.float32), (0, 0), s), 1e-3)
    near_z, surface = blur(z, 1.5), z
    from scipy import ndimage
    _, (iy, ix) = ndimage.distance_transform_edt(~good, return_indices=True)
    z = np.where(good, near_z, near_z[iy, ix])
    d = depth[::step, ::step]                            # its folds, from the measured depth
    d = np.where(np.isfinite(d), d, z)
    folds = np.clip(d - blur(d, 12), -0.015, 0.015) * (not stiff)
    z = z + np.where(good, blur(folds, 2), 0)
    # above everything it lies on, also above its small bumps: at a flat view 1 cm of height is a lot of distance
    free = cv2.erode(np.where(good, surface, 9e9).astype(np.float32), np.ones((3, 3), np.uint8))
    z = surface if stiff else np.minimum(z, np.where(good, free, z))
    z = np.where(on, z, 0) - (lift / np.clip(np.abs(w[..., 1]), 0.15, 1.0))
    on = on & good if stiff else on
    index = np.full(on.shape, -1); index[on] = np.arange(on.sum())
    a, b, c_, e = index[:-1, :-1], index[:-1, 1:], index[1:, 1:], index[1:, :-1]
    f = np.concatenate([np.stack(q, -1)[(np.stack(q) >= 0).all(0)] for q in ((a, b, c_), (a, c_, e))])
    used = np.unique(f)                                  # single pixels have no face
    new = np.full(on.sum(), -1); new[used] = np.arange(len(used))
    v, f, col = (ray * z[..., None])[on][used], new[f][:, ::-1], rgb[::step, ::step][on][used] / 255.0
    under = v - 0.003 * R[1]                             # 3 mm thick, so that it also has a back
    return np.vstack([v, under]), np.vstack([f, f[:, ::-1] + len(v)]), np.vstack([col, col])


def settle(h, rest, deep=0.025):
    """A bag is soft: it sinks a little and its underside becomes flat where it lies. How far each point must move."""
    return np.maximum(h - min(deep, 0.1 * float(np.ptp(h))), rest) - h


def rest_order(actors):
    """The lower thing before what lies on it (floor, table, laptop on the table), and big before small."""
    under = {a.get("room_label"): a.get("rests_on") for a in actors}

    def steps(a):
        n, r = 0, a.get("rests_on")
        while r in under and n < 9:
            n, r = n + 1, under[r]
        return n
    return sorted(actors, key=lambda a: (steps(a), -a.get("pixels", 0)))


def assemble(phase0, body_dir, obj_dir, out_dir, max_faces=60000):
    phase0, body_dir, obj_dir, out_dir = map(Path, (phase0, body_dir, obj_dir, out_dir))
    (out_dir / "meshes").mkdir(parents=True, exist_ok=True)
    scene = json.loads((phase0 / "scene.json").read_text())
    cam = scene["camera"]
    K = np.array([[cam["f_px"], 0, cam["cx"]], [0, cam["f_px"], cam["cy"]], [0, 0, 1]])
    T = np.array(scene["T_cam_to_world"], float)
    n = np.array(scene["ground_plane"]["normal_cam"], float); n /= np.linalg.norm(n)
    d = float(scene["ground_plane"]["d"])
    instance = np.load(phase0 / "segmentation" / "masks.npz")["instance"]
    depth = None
    if (phase0 / "depth" / "depth.npz").exists():
        depth = np.load(phase0 / "depth" / "depth.npz")["depth"].astype(np.float32)
        if scene.get("scale_reference") == "sharp" and scene.get("scale_check", {}).get("sharp_over_da3_median"):
            depth = depth * float(scene["scale_check"]["sharp_over_da3_median"])      # same scale as the object stage

    combined = trimesh.Scene()
    supports = {a.get("room_label"): a.get("rests_on") for a in scene["actors"]}
    report, chairs, done, boxes = [], {}, {}, set()      # room label -> chair that has a mesh, every finished shape, which are only boxes
    rgb = np.array(Image.open(phase0 / "image.png").convert("RGB"))
    overlay = rgb.astype(np.float32)
    for act in rest_order(scene["actors"]):
        aid, label = act["id"], act["label"]
        name = f"actor_{aid:02d}_{label}"
        info = {"source": "box_proxy"}
        v_cam = None
        bf, of = body_dir / f"actor_{aid:02d}.npz", obj_dir / f"actor_{aid:02d}.npz"
        laid = None
        # papers and the like, seen as flat but made into a lump by SAM 3D, are laid down the same way
        lump = of.exists() and (act.get("height_m") or 1) < 0.02 and float(np.ptp(np.load(of)["verts_cam"] @ n)) > 0.04
        if (act.get("cloth") or lump) and depth is not None and (act.get("rests_on") == "floor" or act.get("rests_on") in done):
            laid = sheet(instance == aid, depth, rgb, K, T, done.get(act["rests_on"]), float(act["position_world"][1]), stiff=not act.get("cloth"),
                         lift=0.01 if act.get("cloth") else 0.004)
        if laid:
            v_cam, faces, colors = laid
            info = {"source": "photo_sheet", "touch": {"rests_on": act["rests_on"]}}
        elif bf.exists():
            z = np.load(bf)
            v_cam, faces, colors = z["verts_cam"].astype(float), z["faces"], None
            # Scale about the camera centre until the feet touch the Phase 0 road plane.
            # Scaling about the camera keeps the person exactly on the same pixels.
            lowest = float((v_cam @ n).min())
            s = -d / lowest if lowest < 0 else float("nan")
            how = "feet_on_road"
            if not (0.33 < s < 3.0):
                s = float(act["position_cam"][2]) / float(np.median(v_cam[:, 2]))
                how = "depth_match"
            v_cam = v_cam * s
            info = {"source": "sam3d_body", "scale_to_scene": round(s, 3), "placed_by": how}
        elif of.exists():
            z = np.load(of)
            v_cam, faces = z["verts_cam"].astype(float), z["faces"]
            colors = z["colors"] if len(z["colors"]) == len(v_cam) else None
            info = {"source": "sam3d_objects"}
            chair = chairs.get(act.get("in_chair"))
            on, about = act.get("rests_on"), float(act["position_world"][1])
            world = lambda v: v @ T[:3, :3].T + T[:3, 3]

            def level(v):                                # the height its lowest point should have, None if it rests on nothing known
                nonlocal on
                if chair or on is None:
                    return None
                y, on = under_it(world(v), on, done, supports, about, label == "soft")
                return about if y is None else y         # the floor, or a support that is only a simple box
            if on is not None and label != "soft":     # cushions and cloth lean on things or hang down
                v_cam, turned = upright(v_cam, n)
                info["upright_deg"] = round(turned, 1)
            elif on == "floor" and label == "soft":
                v_cam, turned = upright(v_cam, n, leaning=True)
                info["upright_deg"] = round(turned, 1)
            elif act.get("fixed_to") and label != "window":
                v_cam, turned = flat_on_wall(v_cam, n)
                info["upright_deg"] = round(turned, 1)
            if depth is not None and (instance == aid).any() and label != "window":      # a window is already in its place
                v_cam, fit = fit_pose(v_cam, faces, K, instance == aid, hidden_area(instance, depth, aid), depth, n, d,
                                      act.get("on_floor", True), chair=chair)
                info["pose_fit"] = fit
                if chair and fit is None:                # too small to fit: only put it on the seat
                    v_cam = v_cam + np.outer(on_seat(v_cam @ n + d, chair["seat"]), n)
            if (rest := level(v_cam)) is not None:       # the fit follows the photo; here the thing must also touch
                low = float((v_cam @ n + d).min())
                if low - rest > 0.15:                    # far above it: does it lie on something else?
                    found = [(y, k) for k, b in done.items() if (y := on_top(world(v_cam), b, low, label == "soft")) is not None and abs(y - low) < 0.12]
                    rest, on = max(found) if found else (None, None)
                if rest is None or abs(low - rest) > 0.15:
                    info["touch"] = {"rests_on": None, "gap_before_m": round(low - (rest or 0.0), 3)}      # not sure: left as it is
                else:
                    if on != "floor":
                        about = rest
                        for _ in range(3):               # the surface is not level everywhere, so look again
                            v_cam = slide(v_cam, n, d, rest, 0.05 if on in done and on not in boxes else 0.02)
                            rest = level(v_cam) or rest
                    v_cam = v_cam + np.outer(reach(v_cam @ n + d, rest), n)
                    info["touch"] = {"rests_on": on, "gap_before_m": round(low - rest, 3)}
            if label == "bag" and (chair or rest is not None):
                v_cam = v_cam + np.outer(settle(v_cam @ n + d, chair["seat"] if chair else rest), n)

        if v_cam is not None:
            iou, ren = project_iou(v_cam, faces, K, instance == aid,
                                   hidden_area(instance, depth, aid) if depth is not None else None)
            info["mask_iou"] = round(iou, 3)
            tall = act.get("rests_on") and too_tall(float(np.ptp(v_cam @ n)), act)
            if (iou < 0.35 or tall) and info["source"] == "sam3d_objects":      # not what the photo shows: the simple box says more
                why = f"{np.ptp(v_cam @ n):.3f} m tall, measured {act['height_m']:.3f}" if tall else f"it matches the photo only {iou:.2f}"
                print(f"  #{aid:>2} {label:<10} shape left out, {why}")
                v_cam = None
                info = {"source": "box_proxy", "shape_left_out": round(iou, 3)}
        if v_cam is not None:
            col = np.array(BOX_COLOR.get(label, (200, 200, 200)), np.float32)
            overlay[ren] = 0.45 * overlay[ren] + 0.55 * col
            edge = (instance == aid).astype(np.uint8)
            cnts, _ = cv2.findContours(edge, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(overlay, cnts, -1, (255, 255, 255), 1)
            v_w = v_cam @ T[:3, :3].T + T[:3, 3]
            if label in ("chair", "armchair") and (h := seat_height(v_w, faces)):
                lite = decimate(trimesh.Trimesh(v_cam, faces, process=False), 8000)
                chairs[act.get("room_label")] = {"seat": h, "past": chair_room(v_w, h), "T": T, "mask": instance == aid,
                                                 "v_cam": np.asarray(lite.vertices), "faces": np.asarray(lite.faces)}
            if info["source"] == "sam3d_objects" or (info["source"] == "photo_sheet" and not act.get("cloth")):
                done[act.get("room_label")] = (v_w, np.asarray(faces))
            mesh = trimesh.Trimesh(v_w, faces, process=False)
            if colors is not None:
                mesh.visual.vertex_colors = (np.clip(colors, 0, 1) * 255).astype(np.uint8)
            else:
                mesh.visual.vertex_colors = BODY_COLOR
            mesh = decimate(mesh, max_faces)
            bottom, height, length, width, yaw = footprint(np.asarray(mesh.vertices))
            info.update({"position_world": [round(x, 3) for x in bottom], "height_m": round(height, 2),
                         "length_m": round(length, 2), "width_m": round(width, 2), "yaw_deg": round(yaw, 1),
                         "faces": int(len(mesh.faces))})
        else:
            mesh = box_mesh(act, BOX_COLOR.get(label, (180, 180, 180)))
            mesh.apply_translation(act["position_world"])
            bottom, on = list(act["position_world"]), act.get("rests_on")
            if on in done:                               # it stood on the simple box, the drawn shape can be a little lower or higher
                v = spread(np.asarray(mesh.vertices), mesh.faces, 20000)
                y = on_top(v, done[on], bottom[1], label == "soft")
                if y is not None and abs(y - bottom[1]) < 0.15:
                    info["touch"] = {"rests_on": on, "gap_before_m": round(bottom[1] - y, 3)}
                    mesh.apply_translation([0, y - bottom[1], 0])
                    bottom[1] = round(y, 3)
            done[act.get("room_label")] = (np.asarray(mesh.vertices), np.asarray(mesh.faces))
            boxes.add(act.get("room_label"))
            info.update({"position_world": bottom, "height_m": act.get("height_m"), "width_m": act.get("width_m"),
                         "length_m": act.get("length_m"), "yaw_deg": act.get("yaw_deg"), "faces": int(len(mesh.faces))})

        # Per-actor GLB in its own frame (origin = bottom centre, axes = world axes), so a simulator can move it.
        local = mesh.copy()
        local.apply_translation(-np.asarray(bottom, float))
        local.export(out_dir / "meshes" / f"{name}.glb")
        combined.add_geometry(mesh, node_name=name, geom_name=name)
        info["file"] = f"meshes/{name}.glb"
        act["mesh"] = info
        report.append((aid, label, info))
        print(f"  #{aid:>2} {label:<10} {info['source']:<14} "
              + (f"mask IoU {info['mask_iou']:.2f}  " if "mask_iou" in info else "")
              + (f"(was {info['pose_fit']['outline_match_before']:.2f}, size x{info['pose_fit']['size_factor']:.2f})  "
                 if info.get("pose_fit") else "")
              + f"at x={info['position_world'][0]:+.1f} z={info['position_world'][2]:+.1f}, height {info['height_m']} m")

    Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8)).save(out_dir / "mesh_overlay.png")
    if len(combined.geometry):
        combined.export(out_dir / "all_actors.glb")
    scene["mesh_conventions"] = {
        "per_actor_glb": "origin at the actor's bottom centre, axes = world axes (y up). Place it at mesh.position_world.",
        "all_actors_glb": "every actor already placed in the world frame",
        "yaw_deg": "heading of the footprint's long axis about +y, 0 = along -z (away from camera), folded to [-90, 90)",
        "mask_iou": "overlap of the mesh re-projected with the Phase 0 camera vs the Phase 0 mask; above ~0.6 means it lines up",
    }
    (out_dir / "scene_meshes.json").write_text(json.dumps(scene, indent=2))
    return scene, report
