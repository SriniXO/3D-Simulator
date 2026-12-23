"""Draw one GLB from four sides: view.py <in.glb> <out.png>"""
import sys, numpy as np, trimesh
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
m = trimesh.load(sys.argv[1], force="mesh"); v = m.vertices; f = m.faces
c = np.asarray(m.visual.vertex_colors)[:, :3] / 255.0
fig, ax = plt.subplots(1, 4, figsize=(18, 6))
for a, yaw in zip(ax, (0, 60, 150, 240)):
    t = np.radians(yaw); R = np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])
    p = v @ R.T; tri = p[f]; n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    o = np.argsort(tri[:, :, 2].mean(1)); s = 0.45 + 0.55 * np.clip(n @ [0.3, 0.5, 0.8], 0, 1)
    from matplotlib.collections import PolyCollection
    a.add_collection(PolyCollection(tri[o][:, :, :2], facecolors=np.clip(c[f].mean(1) * s[:, None] * 1.5, 0, 1)[o], linewidths=0))
    a.set_aspect("equal"); a.autoscale(); a.set_title(f"turned {yaw}°"); a.axis("off")
plt.tight_layout(); plt.savefig(sys.argv[2], dpi=80)
print("watertight", m.is_watertight, "faces", len(f), "size", m.extents.round(2))
