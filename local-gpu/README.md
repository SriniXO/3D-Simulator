# Make a 3D room on your own GPU

Turns one room photo into a room for the web simulator on a Windows PC with an NVIDIA GPU, without Kaggle. The photo stays on the PC. Once this is set up, the simulator's **Add a photo** button uses it; the commands below do the same by hand.

It runs the same steps as `room-reconstruction/room_twin_kaggle.ipynb`, with smaller depth input (504 px) and Mask2Former, or SAM 3 if you ask for it. Each model runs on its own, so 6 GB of GPU memory is enough. [`sam3d/`](sam3d/README.md) then makes real 3D meshes of the objects with SAM 3D Objects, also on 6 GB.

## Set it up once

You need about 12 GB of free disk space, [git](https://git-scm.com/download/win) and [uv](https://docs.astral.sh/uv/getting-started/installation/). In PowerShell, in this folder:

```powershell
powershell -ExecutionPolicy Bypass -File setup.ps1
```

The setup picks the PyTorch version that fits your graphics card. `gpu_config.py` decides that and SAM 3D's memory limit, which follows the memory that is free. Run `.venv\Scripts\python.exe gpu_config.py` to see its choices. The RTX 50 choices for this setup were installed by hand on one PC, not with `setup.ps1`. Cards with less than 5.5 GB skip SAM 3D and the word list; that was never tried on a real one.

Everything is installed inside this folder. The two models (about 2.2 GB) download during the first room.

## Make a room

```powershell
.venv\Scripts\python.exe make_room.py "C:\path\to\photo.jpg" --name desk
```

Then open the new zip from `runs\` in the simulator with **Open a room file**. `room_log.txt` shows each step while it runs.

If the photo has no lens information, 30 mm is assumed and all sizes depend on that guess. For most phones' main camera, `--f35 26` is closer.

## Find small things too

Mask2Former misses things such as laptops and bottles. SAM 3 finds them:

```powershell
.venv\Scripts\python.exe make_room.py "C:\path\to\photo.jpg" --name desk --finder sam3
```

It needs access to [facebook/sam3](https://huggingface.co/facebook/sam3) and a Hugging Face token in the `HF_TOKEN` environment variable. The model (3.4 GB) downloads during the first run. `scripts/sam3_finder.py` keeps it small: it peaks at 1.9 GB and takes 11 to 14 s.

### Let an AI say what to look for

SAM 3 finds only what it is asked for. A small vision model can look at the photo first and add its own words to the fixed list. Download it once (4.6 GB, no access request):

```powershell
$env:HF_HOME = "$PWD\cache\hf"
.venv\Scripts\hf.exe download Qwen/Qwen3.5-2B
```

After that, `--finder sam3` and the photo button use it by themselves; `--no-word-list` turns it off, and `--desk` never uses it. It takes 15 to 25 s and 4.4 GB on the GPU, before SAM 3 starts. It only suggests: a word counts when SAM 3 finds it with a score of at least 0.6. It still misses things. It ran on four photos. On three own ones it added a weighing scale, towel, keyboard, mouse and power strip, but never named a window ledge, so that is in the fixed list.

The same model also helps with small things. SAM 3 looks for "small object" in the whole photo, and then looks closer at up to four places where many things stand together, such as a table, shelf, cupboard, rack or window ledge. These are cut from the original photo if that is larger; SAM 3D gets small things from there too. Then `scripts/name_things.py` shows each find to the model up close. It gets a name if the answers agree, stays a "small thing" if they don't, and handles, buttons and other parts of bigger things are left out. This adds 35 to 55 s. On four photos it newly found bits in a ledge corner, a phone stand and a cable end; names for tiny things are often missing and can be wrong (a white wall holder became a "cup"). The largest photo tried was 1600 pixels wide. Messengers often shrink photos, so use the original file.

For a close-up of a desk with no floor in view, add `--desk`. The desk top becomes the ground, and small things such as a keyboard, a mouse and a cup are measured at desk scale. The front edge of the desk is not known there, so "may fall" results mean nothing in such a scene.

## Measured

On an RTX 3050 Laptop (6 GB) with Windows 11, 2026-12-22, one own room photo, models already downloaded:

| Step | Time | GPU memory, model only | Whole GPU, with Windows |
|---|---|---|---|
| Depth | 17 s | 2.0 GB | 3.3 GB |
| Finding objects | 15 s | 1.4 GB | 2.7 GB |
| All steps | 39 s | | |

It found the desk, chair, cabinet and TV, but missed the laptop and the bottle on the desk. With `--finder sam3` it found those two as well (44 s in total). A desk close-up with `--desk` gave 11 objects in 53 s. Tested with three photos on one PC.
