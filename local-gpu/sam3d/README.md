# SAM 3D Objects on a 6 GB GPU

Makes a 3D mesh for every object of a room from `../make_room.py`. The model is split into six parts and only one is on the GPU at a time.

## Set it up once

You need WSL2 with Ubuntu, Git Bash, about 30 GB of free space during setup (about 18 GB after deleting `~/sam3d/ckpt/raw/*.ckpt` once `convert.sh` is done; keep the `.yaml` files there), access to [facebook/sam-3d-objects](https://huggingface.co/facebook/sam-3d-objects), and a Hugging Face token in the Windows environment variable `HF_TOKEN`. In Git Bash, in this folder:

```bash
export MSYS_NO_PATHCONV=1 WSLENV=HF_TOKEN/u
wsl -d Ubuntu -- bash "/mnt$(pwd)/setup_env.sh"     # software, into ~/sam3d
wsl -d Ubuntu -- bash "/mnt$(pwd)/get_weights.sh"   # model, 12 GB
wsl -d Ubuntu -- bash "/mnt$(pwd)/convert.sh"       # splits it into six parts
```

## Make the meshes

```bash
bash make_meshes.sh desk ../runs/<room>.zip ../runs/<out> --max_actors 12 --min_pixels 800
```

`desk.log` shows the progress. Meshes and `scene_meshes.json` land in `../runs/<out>/result`. Zip that folder and open it in the simulator together with the room zip. The PC must not sleep while it runs.

SAM 3D also sees what is around an object, so a bag in a chair came out with chair colour on its back. The script therefore blanks the neighbours and fills in a strip that something nearer covers, except for chairs, sofas, beds, tables and shelves. `--keep_neighbours` turns this off.

`--labels cup` does only some objects.

## Measured

RTX 3050 Laptop (6 GB), 16 GB RAM, Windows 11, 2026-12-23. All meshes loaded in the web simulator.

| Scene | Objects | Time | SAM 3D peak |
|---|---|---|---|
| Room, one object | 1 | 134 s | 2.5 GB |
| Room | 4 | 317 s | 2.5 GB |
| Room, found with SAM 3 | 6 | about 1 min each | 2.6 GB |
| Desk close-up | 11 | 13 min | 4.7 GB |
| Backpack, last step in normal memory | 1 | 173 s | 4.6 GB, plus 4.6 GB of RAM |

The peak rises for thin or crumpled things. If the last step (the mesh) needs more than `--limit_gb` (5.0), it runs again with the big parts in normal RAM, which adds a few seconds. On an object that fits both ways, the two gave the same mesh. An earlier step that needs more still fails, and the object stays a simple shape. Close other programs first: about 1.6 GB of 16 GB was free at the lowest point. When something else covers part of an object, SAM 3D can add a piece of it: the backpack, sitting in a chair, got a chair-coloured back. A thin or partly hidden object (watch, notebook) matches the photo least. Something that lies in a chair is made to end on the seat and to stay inside the back and the arms, also where that fits its outline a little less. Every other shape is moved until it touches what it rests on: the floor, a sofa, a table, a ledge or another object. Before that it is stood upright, because SAM 3D often makes things lean. A cloth gets no SAM 3D: its part of the photo is laid over what is under it as a thin sheet.
