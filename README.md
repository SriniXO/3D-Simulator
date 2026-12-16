# 3D-Simulator

Digital Twins Simulator: 3D reconstruction of dynamic urban scenes and simulation of actors.
Early spikes for the photo → 3D → physics pipeline.

## Contents

| Folder | What it is | How to run |
|---|---|---|
| `phase0/` | `phase0_photo_to_3d_spike.ipynb`: one street photo → metric depth (Depth Anything 3), segmentation (SAM 3 / Mask2Former), actor removal (LaMa), 3D Gaussian splat (SHARP), and a `scene.json` scene graph | Open in Google Colab with a T4 GPU, then Runtime → Run all |
| `room-gravity/` | Room Gravity Lab: a three.js + Rapier browser demo of a room where you change gravity, tilt or shake it and see which objects slide, topple or fall. Includes `room_to_scene.py` (depth + masks → physics scene JSON) | Open `room-gravity/index.html` in a browser (needs internet for the CDN libraries). See `room-gravity/README.md` |

Budget: everything runs on free tiers (Colab GPU, browser).
