# Run: python room-reconstruction/tests/test_tall_furniture.py   (CPU only, NumPy, ~5 s)
"""Synthetic check: wardrobe labelled 'wall' is found; real walls never are."""
import sys, numpy as np
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else str(__import__("pathlib").Path(__file__).resolve().parents[1])); import room_twin as rt
W, H, f = 640, 480, 500.0
def render(pitch_deg, wardrobe=True, cam_h=1.4, half_w=2.0, back=-4.0, ceil=2.5, yaw_deg=0.0):
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    d = np.stack([(u - W/2)/f, -(v - H/2)/f, -np.ones_like(u)], -1)           # camera frame (y up, -z fwd)
    p = np.radians(pitch_deg); Rx = np.array([[1,0,0],[0,np.cos(p),-np.sin(p)],[0,np.sin(p),np.cos(p)]])
    q = np.radians(yaw_deg); Ry = np.array([[np.cos(q),0,np.sin(q)],[0,1,0],[-np.sin(q),0,np.cos(q)]])
    Rw = Ry @ Rx; dw = d @ Rw.T; o = np.array([0, cam_h, 0.0])
    t = np.full((H, W), np.inf); sem = np.zeros((H, W), np.uint8)
    def plane(axis, val, label, lo, hi):
        nonlocal t, sem
        with np.errstate(divide="ignore", invalid="ignore"):
            tt = (val - o[axis]) / dw[..., axis]
        P = o + tt[..., None] * dw
        ok = (tt > 0) & (tt < t)
        for ax, (a, b) in zip([0, 1, 2], zip(lo, hi)):
            if ax != axis: ok &= (P[..., ax] >= a) & (P[..., ax] <= b)
        t = np.where(ok, tt, t); sem = np.where(ok, label, sem)
    big = 99
    plane(1, 0.0, 1, (-big,0,-big), (big,0,big)); plane(1, ceil, 3, (-big,0,-big), (big,0,big))
    plane(2, back, 2, (-big,0,0), (big,big,0)); plane(0, -half_w, 2, (0,0,-big), (0,big,big)); plane(0, half_w, 2, (0,0,-big), (0,big,big))
    if wardrobe:   # front face at z=-3.4, 1 m wide, 1.8 m tall: labelled WALL on purpose
        plane(2, -3.4, 2, (-0.5,0,0), (0.5,1.8,0)); plane(0, 0.5, 2, (0,0,-4), (0,1.8,-3.4)); plane(1, 1.8, 2, (-0.5,0,-4), (0.5,0,-3.4))
    depth = t * 1.0  # z-depth = t * |d_z| in camera frame, d_z = -1
    return depth.astype(np.float32), sem
cam = {"width": W, "height": H, "f_px": f, "cx": W/2, "cy": H/2}
ok = True
for name, kw, expect in [("wardrobe, ceiling seen", dict(pitch_deg=0), 1),
                         ("wardrobe, ceiling out of the photo", dict(pitch_deg=-15), 1),
                         ("wardrobe cut by the photo top (left as wall, conservative)", dict(pitch_deg=-25), 0),
                         ("wardrobe, rotated room", dict(pitch_deg=-5, yaw_deg=20), 1),
                         ("empty room, ceiling seen", dict(pitch_deg=0, wardrobe=False), 0),
                         ("empty room, ceiling cropped", dict(pitch_deg=-25, wardrobe=False), 0),
                         ("empty room, low ceiling 2.2 m", dict(pitch_deg=5, wardrobe=False, ceil=2.2), 0)]:
    depth, sem = render(**kw)
    depth = depth + np.random.default_rng(1).normal(0, 0.005, depth.shape).astype(np.float32) * depth
    s = rt.build_room_twin(depth, cam, sem, np.zeros((H, W), np.int32), [], log=lambda *a: None)
    tall = [x for x in s["furniture"] if x["class"] == "tall furniture"]
    res = "PASS" if len(tall) == expect else "FAIL"; ok &= len(tall) == expect
    print(f"{res}: {name}: {len(tall)} found", [(x["size"], x["position"]) for x in tall], "room", s["room"])
sys.exit(0 if ok else 1)
