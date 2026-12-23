"""Redo only the placement and export from saved shapes: place.py <run folder>"""
import shutil, sys
from pathlib import Path
import assemble
o = Path(sys.argv[1]); w, r = o / "work", o / "result"
shutil.rmtree(r, ignore_errors=True); r.mkdir()
_, rep = assemble.assemble(w / "p0", w / "body", w / "objects", r, max_faces=60000)
shutil.copy(w / "objects" / "objects_results.json", r); shutil.copy(w / "p0" / "image.png", r)
import trimesh, numpy as np
for aid, lab, i in rep:
    c = np.asarray(trimesh.load(r / i["file"], force="mesh").visual.vertex_colors)[:, :3]
    print(lab, i["source"], i.get("mask_iou"), "mean colour", c.mean(0).round())
