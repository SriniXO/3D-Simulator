# Digital Twins Simulator

**3D Reconstruction of Dynamic Urban Scenes and Simulation of Actors**

Take one photo of a room, get a simple 3D room you can look around in.

> Status: research prototype. The focus right now is one flow: **take a photo → add it in the web simulator → see the 3D room.**

---

## Abstract

This project builds a pipeline that turns a single photograph into an interactive 3D digital twin. A metric depth model (Depth Anything 3) recovers real-world scale. Semantic and instance segmentation (SAM 3 or Mask2Former) separates the ground (road or floor) from movable actors such as vehicles, pedestrians and objects. Those actors are removed and the gaps inpainted (LaMa) to produce a clean background. Apple's SHARP then reconstructs the scene as a 3D Gaussian splat. A structured scene description (`scene.json`) records the ground plane, camera height and each actor's 3D position and size. The next stage is a browser-based simulator (three.js and the Rapier physics engine) in which the actors can be moved and simulated, with SAM 3D planned to generate full 3D meshes of them. The prototype runs end to end on free cloud GPUs (Kaggle) with open-source models.

---

## How it works

1. **You add a photo** in the web simulator, running on your own PC.
2. **A small helper on the PC** ([`helper/`](helper/README.md)) sends it to your own Kaggle account, in a private dataset and a private notebook, and starts a free GPU run.
3. **The notebook builds the room:** Depth Anything 3 measures distances in metres, SAM 3 (or Mask2Former) finds the floor, walls and objects, and `room_twin.py` turns them into simple 3D shapes with sizes.
4. **The room opens in the simulator** by itself. Finished rooms stay on your PC in `inputs/rooms/`, which git ignores.

The helper is needed because starting Kaggle takes a private key, and a public web page can't keep one secret. So the [public page](https://srinixo.github.io/Photo-to-3D-Scene-Twin/) shows rooms, but can't make them.

## Start it (Windows)

You need [Python 3.11 or newer](https://www.python.org/downloads/) and a [Kaggle](https://www.kaggle.com) account with a verified phone number (without it, Kaggle locks GPU and internet).

1. Download this project and unzip it, or use `git clone`.
2. Double-click **`Start simulator.bat`**. The first start takes a minute or two and uses about 80 MB.
3. Your browser opens Kaggle's sign-in page once, unless this PC already has a Kaggle key. The simulator then opens.
4. Choose **Add a photo**, then **Make the 3D room**. Keep the black window open while you wait.

Kaggle sets everything up again for each photo, so expect about 15 to 25 minutes. Free accounts get a limited number of GPU hours a week. Problems and SAM 3 setup: [`helper/README.md`](helper/README.md).

---

## What works today

- **Notebook** (`phase1/room_twin_kaggle.ipynb`): ran on a Kaggle T4 with a public sample photo and Mask2Former, and with own room photos, also with SAM 3. [Sample result](phase1/results/sample_basement/summary.png).
- **Web simulator** (`docs/index.html`): opens rooms, compares them with the photo and shows sizes. Tested in headless Chromium.
- **Photo button and helper:** tested from photo to opened room with a stand-in for Kaggle, on Linux. On a real Windows PC it signed in, sent the photo and started the Kaggle notebook; **a finished room coming back from the real Kaggle is not confirmed yet.**
- **Rooms on your own GPU** ([`local-gpu/`](local-gpu/README.md)): makes the simple room on a 6 GB NVIDIA GPU under Windows in about 40 seconds, without Kaggle. SAM 3 (`--finder sam3`) and real SAM 3D meshes ([`local-gpu/sam3d/`](local-gpu/sam3d/README.md), about a minute per object) also fit on that GPU. Run by hand with three photos on one PC, two of them with meshes; not joined to the photo button yet.
- **SAM 3D meshes** (`phase0/sam3d_meshes_kaggle.ipynb`): realistic object shapes, run by hand on Kaggle for now. Drop its zip onto an open room. Joining it to the photo button is the next step.
- **Gravity and robot push tests:** hidden for now. Add `?tests` to the simulator's address to use them.

## Repository contents

| Path | What it is |
|---|---|
| `Start simulator.bat`, `helper/` | Starts the simulator on your PC and talks to Kaggle |
| `local-gpu/` | Makes a room, and SAM 3D meshes, on your own NVIDIA GPU instead of Kaggle, run by hand |
| `docs/` | The web simulator, also served by GitHub Pages. See [`docs/README.md`](docs/README.md) |
| `phase1/room_twin_kaggle.ipynb` | The notebook that turns the photo into a room |
| `phase1/room_twin.py`, `phase1/seg_indoor_stage.py` | The same code as plain files, with tests in `phase1/tests/` |
| `phase1/results/sample_basement/` | Result for the public sample photo |
| `phase0/sam3d_meshes_kaggle.ipynb` | SAM 3D: a full 3D mesh for each object |
| `phase0/phase0_kaggle.ipynb` | Street photo to 3D. The SAM 3D notebook runs it when no room is attached |

---

## Licences

The code in this repository is MIT (see [LICENSE](LICENSE)). The models have their own licences:

- **Apple SHARP** weights: research / non-commercial.
- **Depth Anything 3 Giant**: non-commercial. `DA3METRIC-LARGE` (the default here) is Apache 2.0.
- **SAM 3** and **SAM 3D**: gated on Hugging Face under Meta's own licence; request access first.
- Mask2Former, LaMa, three.js, Rapier: open source.

Fine for research and a portfolio, not for a commercial product without checking each licence.

---

## Honest limits

- **Scale is approximate.** A single photo gives metric depth from a model's estimate, not a measurement. Without EXIF focal length the notebook assumes 30 mm.
- **Hidden sides are invented.** The back of every object and anything behind it is guessed by the models.
- **Mass and friction are guessed** from the object type; a photo carries no weight.
- **Not everything is tested.** See [What works today](#what-works-today).
