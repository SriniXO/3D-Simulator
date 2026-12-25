# Digital Twins Simulator

**One photo of a room in, a 3D room out**

> Status: research prototype. The focus right now is one flow: **take a photo → add it in the web simulator → see the 3D room.**

---

## Abstract

This project turns a single photo of a room into an interactive 3D digital twin. Depth Anything 3 estimates real-world distances. SAM 3 or Mask2Former finds the floor, the walls and the objects. The room builder turns them into simple shapes with sizes and positions, saved in `room_scene.json`, and SAM 3D Objects gives each object a realistic mesh. A browser-based simulator (three.js and the Rapier physics engine) shows the room next to the photo. Everything runs on a normal PC with a 6 GB NVIDIA graphics card, or without the meshes on Kaggle's free GPUs.

---

## How it works

1. **You add a photo** in the web simulator, running on your own PC.
2. **A small helper on the PC** ([`helper/`](helper/README.md)) runs the models on your own NVIDIA graphics card. The photo stays on your PC.
3. **It builds the room:** Depth Anything 3 measures distances in metres, SAM 3 (or Mask2Former) finds the floor, walls and objects, and `room_twin.py` turns them into simple 3D shapes with sizes. SAM 3D Objects then gives each object its real shape.
4. **The room opens in the simulator** by itself. Finished rooms stay on your PC in `inputs/rooms/`, which git ignores.

Without an NVIDIA card, the helper can use your own free Kaggle account instead. That way makes simple shapes only.

The [public page](https://srinixo.github.io/Photo-to-3D-Scene-Twin/) shows rooms, but can't make them, because a web page can't reach your graphics card.

## Start it (Windows)

**With an NVIDIA graphics card (6 GB is enough):**

1. Download this project and unzip it, or use `git clone`.
2. Set it up once: [`local-gpu/README.md`](local-gpu/README.md), and [`local-gpu/sam3d/README.md`](local-gpu/sam3d/README.md) for the real object shapes.
3. Double-click **`Start simulator.bat`**. It starts the helper and the page together, and the simulator opens in your browser. You need [Node.js](https://nodejs.org/) 22.12 or newer; the first start installs the page's packages.
4. Choose **Add a photo**, then **Make the 3D room**. Keep the black window open and the PC on. Allow about a minute per object.

**Without one:** skip step 2. You also need [Python 3.11 or newer](https://www.python.org/downloads/) and a [Kaggle](https://www.kaggle.com) account with a verified phone number. The first start opens Kaggle's sign-in page, and a room takes about 15 to 25 minutes. See [`helper/README.md`](helper/README.md).

---

## What works today

- **Notebook** (`room-reconstruction/room_twin_kaggle.ipynb`): ran on a Kaggle T4 with a public sample photo and Mask2Former, and with own room photos, also with SAM 3. [Sample result](room-reconstruction/results/sample_basement/summary.png).
- **Web simulator** (`frontend/`): opens rooms, compares them with the photo and shows sizes. Tested in Chrome. `Start simulator.bat` starts it together with the helper.
- **Photo button on your own GPU** ([`helper/`](helper/README.md), [`local-gpu/`](local-gpu/README.md)): works from photo to opened room on one Windows laptop with an RTX 3050 (6 GB). One own room photo became a room with 6 real SAM 3D shapes in 9.5 minutes. If Qwen3.5-2B is downloaded, it first lists what is in the photo, so that SAM 3 looks for more things. That step ran by hand on four photos, not yet through the button, and it still misses things. On a second PC (RTX 5060, 8 GB, with a newer PyTorch installed by hand) without SAM 3 and SAM 3D, the public sample photo became a room with simple shapes in 61 seconds. With both, one own photo there got 6 of 6 real shapes in about 5 minutes; that was before the newest changes to how shapes stand and rest on things. The desk close-up box on the page was tested only with a stand-in for the GPU scripts.
- **Photo button through Kaggle:** tested with a stand-in for Kaggle. On a real Windows PC it signed in, sent the photo and started the Kaggle notebook; **a finished room coming back from the real Kaggle is not confirmed.**
- **Gravity and robot push tests:** hidden for now. Add `?tests` to the simulator's address to use them.

## Repository contents

| Path | What it is |
|---|---|
| `Start simulator.bat`, `helper/` | Starts the simulator on your PC and turns photos into rooms |
| `local-gpu/` | Makes a room, and SAM 3D meshes, on your own NVIDIA GPU. Used by the photo button, and can be run by hand |
| `docs/` | The older one-file version of the simulator, still the public page on GitHub Pages. See [`docs/README.md`](docs/README.md) |
| `frontend/` | The web simulator (React and three.js) that `Start simulator.bat` opens. See [`frontend/README.md`](frontend/README.md) |
| `room-reconstruction/room_twin_kaggle.ipynb` | The notebook that turns the photo into a room |
| `room-reconstruction/room_twin.py`, `room-reconstruction/seg_indoor_stage.py` | The same code as plain files, with tests in `room-reconstruction/tests/` |
| `room-reconstruction/results/sample_basement/summary.png` | Result for the public sample photo |

---

## Licences

The code in this repository is MIT (see [LICENSE](LICENSE)). The models have their own licences:

- **Depth Anything 3 Giant**: non-commercial. `DA3METRIC-LARGE` (the default here) is Apache 2.0.
- **SAM 3** and **SAM 3D**: gated on Hugging Face under Meta's own licence; request access first.
- Mask2Former, three.js, Rapier: open source.
- **Qwen3.5-2B** (optional): see its page on Hugging Face.

Fine for research and a portfolio, not for a commercial product without checking each licence.

---

## Honest limits

- **Scale is approximate.** A single photo gives metric depth from a model's estimate, not a measurement. Without EXIF focal length the notebook assumes 30 mm.
- **Hidden sides are invented.** The back of every object and anything behind it is guessed by the models.
- **Windows are flat pictures on the wall**, not openings, and tiny things are often called just "small thing".
- **Small things depend on the photo's size.** Use the original file; messengers often shrink photos. A small shape that comes out wrong is shown as a simple box.
- **A cloth is a thin sheet** with only the side the camera saw, and it does not move like cloth.
- **Mass and friction are guessed** from the object type; a photo carries no weight.
- **Not everything is tested.** See [What works today](#what-works-today).
