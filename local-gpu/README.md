# Make a 3D room on your own GPU

Turns one room photo into a room for the web simulator on a Windows PC with an NVIDIA GPU, without Kaggle. The photo stays on the PC. It isn't connected to the photo button yet.

It runs the same steps as `phase1/room_twin_kaggle.ipynb`, with smaller depth input (504 px) and Mask2Former instead of SAM 3. Each model runs on its own, so 6 GB of GPU memory is enough. SAM 3D shapes need a much bigger GPU.

## Set it up once

You need about 12 GB of free disk space, [git](https://git-scm.com/download/win) and [uv](https://docs.astral.sh/uv/getting-started/installation/). In PowerShell, in this folder:

```powershell
powershell -ExecutionPolicy Bypass -File setup.ps1
```

Everything is installed inside this folder. The two models (about 2.2 GB) download during the first room.

## Make a room

```powershell
.venv\Scripts\python.exe make_room.py "C:\path\to\photo.jpg" --name desk
```

Then open the new zip from `runs\` in the simulator with **Open a room file**. `room_log.txt` shows each step while it runs.

If the photo has no lens information, 30 mm is assumed and all sizes depend on that guess. For most phones' main camera, `--f35 26` is closer.

## Measured

On an RTX 3050 Laptop (6 GB) with Windows 11, 2026-12-22, one own room photo, models already downloaded:

| Step | Time | GPU memory, model only | Whole GPU, with Windows |
|---|---|---|---|
| Depth | 17 s | 2.0 GB | 3.3 GB |
| Finding objects | 15 s | 1.4 GB | 2.7 GB |
| All steps | 39 s | | |

It found the desk, chair, cabinet and TV, but missed the laptop and the bottle on the desk. Tested with two photos on one PC.
