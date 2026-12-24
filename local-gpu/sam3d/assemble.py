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
    w, h, l = max(act.get("width_m") or 0.5, 0.2), max(act.get("height_m") or 1.0, 0.2), act.get("length_m") or 1.0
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


def fit_pose(v_cam, faces, K, mask, hidden, depth, n, d, on_floor, long_side=240):
    """Correct SAM 3D Objects' size and position (it only estimates them) against the photo.

    Finds the size, the shift on the photo, the distance and a small turn about the vertical that make the mesh
    outline match the mask, its surface match the measured depth and, for things on the floor, its base touch the
    floor. All of it is solved together: moving the mesh onto the floor on its own would slide it off its pixels.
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
    N = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])

    def move(p, v):
        size, right, down, dist, turn = p
        R = np.eye(3) + np.sin(turn) * N + (1 - np.cos(turn)) * N @ N
        c = c0 + c0[2] * np.array([right, down, 0.0])
        return np.exp(dist) * (np.exp(size) * (v - c0) @ R.T + c)       # exp(dist) keeps the outline as it is

    def score(p):
        v = move(p, lv)
        ren = render_depth(v, lf, Ks, (h, w))
        on = (ren > 0) & use
        union = (on | m).sum()
        iou = (on & m).sum() / union
        both = (ren > 0) & inner
        dz = np.minimum(np.abs(np.log(ren[both] / dep[both])), 0.3).mean() if both.any() else 0.3
        return iou, dz, float((v @ n).min() + d)

    def loss(p):
        iou, dz, gap = score(p)
        floor = 0.5 * min(abs(gap) / (tall * np.exp(p[0] + p[3])), 1.0) if on_floor else 0.0
        far = max(0.0, abs(p[0]) - 0.7) + max(0.0, abs(p[3]) - 0.7) + max(0.0, abs(p[4]) - 0.35)
        return (1 - iou) + 2.0 * dz + floor + 0.1 * abs(p[4]) + 5.0 * far

    start = np.zeros(5)
    ren = render_depth(lv, lf, Ks, (h, w)) > 0
    starts = [start]
    if (ren & use).any():                                 # second start: same area and centre as the mask
        a, b = np.argwhere(ren & use), np.argwhere(m)
        dy, dx = b.mean(0) - a.mean(0)
        starts.append(np.array([np.clip(0.5 * np.log(len(b) / len(a)), -0.5, 0.5), dx / Ks[0, 0], dy / Ks[1, 1], 0, 0]))
    steps = np.array([0.12, 0.06, 0.06, 0.12, 0.1])
    best = None
    for s0 in starts:
        for shrink in (1.0, 0.4):                         # restart once: Nelder-Mead can stall
            simplex = np.vstack([s0] + [s0 + shrink * steps[i] * np.eye(5)[i] for i in range(5)])
            res = minimize(loss, s0, method="Nelder-Mead",
                           options={"initial_simplex": simplex, "maxfev": 250, "xatol": 1e-3, "fatol": 1e-4})
            s0 = res.x
        if best is None or res.fun < best.fun:
            best = res
    if best.fun >= loss(start):
        best.x = start
    p = best.x
    (i0, z0, g0), (i1, z1, g1) = score(start), score(p)
    return move(p, v_cam), {"outline_match_before": round(float(i0), 3), "outline_match_after": round(float(i1), 3),
                            "size_factor": round(float(np.exp(p[0] + p[3])), 3), "distance_factor": round(float(np.exp(p[3])), 3),
                            "turn_deg": round(float(np.degrees(p[4])), 1), "depth_error_pct": round(100 * float(z1), 1),
                            "floor_gap_m": round(g1, 3) if on_floor else None}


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
    report = []
    rgb = np.array(Image.open(phase0 / "image.png").convert("RGB"))
    overlay = rgb.astype(np.float32)
    for act in scene["actors"]:
        aid, label = act["id"], act["label"]
        name = f"actor_{aid:02d}_{label}"
        info = {"source": "box_proxy"}
        v_cam = None
        bf, of = body_dir / f"actor_{aid:02d}.npz", obj_dir / f"actor_{aid:02d}.npz"
        if bf.exists():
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
            if depth is not None and (instance == aid).any() and label != "window":      # a window is already in its place
                v_cam, fit = fit_pose(v_cam, faces, K, instance == aid, hidden_area(instance, depth, aid), depth, n, d,
                                      act.get("on_floor", True))
                info["pose_fit"] = fit

        if v_cam is not None:
            iou, ren = project_iou(v_cam, faces, K, instance == aid,
                                   hidden_area(instance, depth, aid) if depth is not None else None)
            info["mask_iou"] = round(iou, 3)
            col = np.array(BOX_COLOR.get(label, (200, 200, 200)), np.float32)
            overlay[ren] = 0.45 * overlay[ren] + 0.55 * col
            edge = (instance == aid).astype(np.uint8)
            cnts, _ = cv2.findContours(edge, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(overlay, cnts, -1, (255, 255, 255), 1)
            v_w = v_cam @ T[:3, :3].T + T[:3, 3]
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
            bottom = act["position_world"]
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
