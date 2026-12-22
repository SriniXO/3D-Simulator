# Digital Twins Simulator

**3D Reconstruction of Dynamic Urban Scenes and Simulation of Actors**

Take one photo, turn it into a 3D digital twin, and run simulations on the twin instead of the real place.

**Try the simulator in your browser: [srinixo.github.io/Photo-to-3D-Scene-Twin/](https://srinixo.github.io/Photo-to-3D-Scene-Twin/)**

> Status: research prototype. Phase 0 (photo to 3D) and a first Phase 1 room twin run on Kaggle's free GPU. The web simulator opens the room files they make. See [What works today](#what-works-today) and [Honest limits](#honest-limits).

---

## Abstract

This project builds a pipeline that turns a single photograph into an interactive 3D digital twin. A metric depth model (Depth Anything 3) recovers real-world scale. Semantic and instance segmentation (SAM 3 or Mask2Former) separates the ground (road or floor) from movable actors such as vehicles, pedestrians and objects. Those actors are removed and the gaps inpainted (LaMa) to produce a clean background. Apple's SHARP then reconstructs the scene as a 3D Gaussian splat. A structured scene description (`scene.json`) records the ground plane, camera height and each actor's 3D position and size. The next stage is a browser-based simulator (three.js and the Rapier physics engine) in which the actors can be moved and simulated, with SAM 3D planned to generate full 3D meshes of them. The prototype runs end to end on free cloud GPUs (Kaggle) with open-source models.

---

## What we are building

In one sentence: **upload a photo, get a 3D twin of the scene, then test "what if" on the twin.**

1. **Photo in.** One ordinary photo of a street or a room.
2. **3D twin out.** Depth in metres, the ground plane, every object or actor cut out with its 3D position and size, and a 3D Gaussian splat you can look around in.
3. **Simulation on top.** The objects become physics bodies in a browser simulator, so you can push, tilt, shake or move them and see what happens.

### Chosen direction: room twin + robot safety map

The first application is a **room twin that tells a simulated robot what is safe to push or touch**.

- Photo of a room → floor, walls and each object with size, plus a guessed mass and material per object type (a photo gives shape, not weight).
- A virtual pusher probe (no real robot or hardware needed) nudges each object in the physics simulation.
- Each object gets a colour: **safe**, **may tip over**, **may fall or break**, or **too heavy to move**.
- Objects start as simple shapes (boxes, cylinders, spheres). Real meshes from **SAM 3D** come later.

Why this is new: related work exists (IMPACT for contact-cost maps on real robots, SimuScene / REST3D for image-to-sim scenes, Digital Cousins / URDFormer for robot training on big GPUs), but none of them give a free, in-browser, per-object push/touch risk map from a single photo.

### Possible extension: accident what-if replay

The same twin can rebuild a road scene from one photo, then replay possible versions of what happened (different speeds, braking, angles) with physics, and compare which versions end in the state shown in the photo. This is a **visualisation and what-if tool, not forensic proof** (see limits).

---

## Pipeline

| Stage | Model | Output |
|---|---|---|
| 1. Metric depth | [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) (`DA3METRIC-LARGE`) | depth in metres for every pixel, sky mask |
| 2. Segmentation | [SAM 3](https://huggingface.co/facebook/sam3) via 🤗 Transformers (gated), fallback **Mask2Former** (Cityscapes) | ground masks and one mask per actor (car, bus, person, bike, object) |
| 3. Actor removal | **LaMa** inpainting (fallback OpenCV) | clean background with the movable actors painted out |
| 4. 3D reconstruction | Apple [SHARP](https://github.com/apple/ml-sharp) (single image → 3D Gaussian splat) | `.ply` splats of the full photo and the clean background |
| 5. Scene graph | NumPy | `scene.json`: ground plane, camera height, each actor's 3D position and size (three.js frame: y up, camera looks −z) |
| 6. Simulation (planned) | three.js + Rapier (browser) | pushes, topples, falls; safety map |
| 7. Actor meshes (planned) | Meta **SAM 3D** (Objects / Body) | a full 3D mesh per object or person instead of a box |

---

## Phases

| Phase | What | Status |
|---|---|---|
| **0. Photo to 3D** | Depth, masks, clean background, splat and `scene.json` from one photo | ✅ Ran end to end on Kaggle T4 (sample bus photo) |
| **1. Room twin** | Indoor photos: floor, walls, each object with size, guessed mass and material | 🔨 First version ran on Kaggle (sample basement + one own photo); shapes still rough |
| **2. Physics scene** | Load the twin into three.js + Rapier so objects can be pushed, topple and fall (builds on Room Gravity Lab) | ✅ Works in `phase2/robot_safety_lab.html` (settle check on load) |
| **3. Simulated robot** | A virtual pusher / arm that pokes, pushes or grabs objects in the twin | ✅ Virtual fingertip pusher (pushing only, no grasping yet) |
| **4. Safety map** | Many virtual pushes per object → colour each object by risk | ✅ Safe / may tip / may fall / too heavy, with JSON + markdown export |
| **5. Web app and write-up** | Open a room twin in the browser, compare it with the photo, run gravity and robot tests, export a report; demo video and results | 🔨 Web simulator works (`docs/index.html`). The photo-to-3D step stays on Kaggle. Demo video and write-up still to do |

---

## What works today

- **Web simulator (Phase 5).** [`docs/index.html`](docs/index.html), hosted at [srinixo.github.io/Photo-to-3D-Scene-Twin/](https://srinixo.github.io/Photo-to-3D-Scene-Twin/). One page that opens the Kaggle zip (or `room_scene.json`), shows the room in 3D, overlays the original photo from the photo's own camera position, changes gravity, tilts and shakes the room, and runs the robot push test with export. It also accepts `.glb` meshes. It has no server: files are read in the browser, and the photo-to-3D step runs on Kaggle because it needs a GPU. See [`docs/README.md`](docs/README.md).
- **Phase 0 on Kaggle.** `phase0/phase0_kaggle.ipynb` ran end to end on a Kaggle T4 with the sample bus photo (Mask2Former segmentation, since SAM 3 was not enabled). It found the road, 1 bus and 5 people, estimated a camera height of 1.81 m, and wrote the splats, `scene.json` and a summary sheet. Weak spot: the bus is a large region to paint out, so the background behind it is smeared.
- **Phase 1 room twin on Kaggle.** `phase1/room_twin_kaggle.ipynb` ran on a Kaggle T4 with a sample basement photo (NYU Depth V2) and wrote `room_scene.json`, a summary sheet and a 3D viewer (GPU peak about 2.6 GB). It also ran on one photo of a furnished room (4 furniture pieces, 9 objects). After that first run the shape fitting was improved and the sample twin rebuilt on CPU from the same depth and masks: the white wardrobe the segmentation called "wall" is now found from depth ([picture](phase1/results/sample_basement/wardrobe_found_from_depth.png)); boxes ignore wall and floor seen next to or through an object (chair backs, under tables) and use tighter depths for chairs, sofas and cushions; a sofa is a seat plus a back rest; the room ends at the nearest wall and things seen through a doorway are left out (the sample room went from 6.0 x 7.1 m to 4.4 x 3.6 m, flagged as unreliable because two sides have no visible wall); small things are put on what is under them (an "unseen support" box when nothing was detected); and overlaps are pushed apart and checked. Tests: `phase1/tests/` (synthetic rooms, CPU only). Objects are still rough boxes, not exact shapes. Results are in [`phase1/results/`](phase1/results).
- **SAM 3D meshes notebook.** `phase0/sam3d_meshes_kaggle.ipynb` turns each detected object or person into a full 3D mesh with Meta SAM 3D, then fits its size and position to the photo. SAM 3D Objects ran on a Kaggle T4 on a room photo; people (SAM 3D Body) have not been tested yet. With no input attached it builds the Phase 0 bus sample itself; it also takes a Phase 1 room results zip.
- **Phase 2–4 Robot Safety Lab.** `phase2/robot_safety_lab.html` is one HTML file (three.js + Rapier, no install). It loads a `room_scene.json` (or the built-in samples), checks that every object stays at rest for 3 s (Phase 2), then a virtual robot fingertip pushes each object from 8 sides, 3 times in a row per side, at 0.25 m/s, 10 cm past first touch, stopping at a 25 N force limit (all adjustable). It records slide, tilt, drop, push force and knock-on effects, colours each object **safe**, **may tip**, **may fall**, **rolls away**, **too heavy** or **blocked**, and exports `safety_map.json` and `safety_report.md`. Click a row to replay the worst push live. To open it, download the file and double-click it (needs internet for the CDN libraries). Results: sample living room 5 safe / 3 tip / 16 fall / 1 too heavy / 1 blocked (with 3 pushes per side); basement twin 2 safe / 3 tip / 1 too heavy; own room twin 3 safe / 3 tip / 2 fall / 1 too heavy, and the settle check caught one bottle that was placed overlapping others. Tested only in headless Chromium (software WebGL), not on a real robot. Masses and friction are Phase 1's per-class guesses, so "too heavy" depends on them. Details in [`phase2/README.md`](phase2/README.md).
- **Room Gravity Lab.** `room-gravity/index.html` is a browser demo of a room with 26 objects where you change gravity, tilt, shake or push and it lists what slid, toppled or fell. `room_to_scene.py` converts depth + masks into the physics scene JSON (tested only on synthetic data so far).

### Test on a second photo: 13 objects found by Mask2Former

To check the Phase 1 segmentation on a different kind of room, the pipeline was run on a user-supplied interior photo (used only to test the pipeline; the original photo is not stored in this repo). Mask2Former coloured the floor green, the walls blue and the ceiling yellow, and boxed each object.

![Phase 1 segmentation on a second room photo](phase1/results/own_room_segmentation.png)

| # | Object | Model label | Score |
|---|---|---|---|
| 1 | lamp | lamp | 0.99 |
| 2 | sofa | sofa | 0.99 |
| 3 | cabinet | cabinet | 0.99 |
| 4 | soft | cushion | 0.99 |
| 5 | chair | chair | 0.99 |
| 6 | cabinet | cabinet | 0.98 |
| 7 | soft | cushion | 0.96 |
| 8 | bottle | bottle | 0.93 |
| 9 | cabinet | cabinet | 0.93 |
| 10 | bottle | bottle | 0.93 |
| 11 | bottle | bottle | 0.76 |
| 12 | bottle | bottle | 0.70 |
| 13 | plate | plate | 0.57 |

Honest notes:
- **Room size is unreliable for cropped photos.** When the photo shows only part of the room, the floor and walls are cut off, so the estimated room size should not be trusted.
- **Some boxes are oversized.** A few object boxes cover more than the object itself (for example where an object overlaps the floor or a neighbouring object).
- Low scores (the last bottles and the plate) may be wrong or duplicate detections.

Not tested yet: an own photo through Phase 0, SAM 3D Body on people, the simple photo-to-3D notebook on a real GPU, SAM 3 (needs approved Hugging Face access), the Colab notebook on a real GPU, and `room_to_scene.py` on a real room photo.

---

## Repository contents

| Path | What it is |
|---|---|
| `phase0/phase0_kaggle.ipynb` | **Main notebook.** Full Phase 0 pipeline for Kaggle |
| `phase0/photo_to_3d_simple_kaggle.ipynb` | Simple version: photo → SHARP splat (`photo.ply`) + drag-and-drop `viewer.html`. Also prints GPU memory used |
| `phase0/phase0_photo_to_3d_spike.ipynb` | Original Colab version of Phase 0 |
| `phase0/sam3d_meshes_kaggle.ipynb` | SAM 3D Objects / Body: one 3D mesh per detected object or person |
| `phase0/results/sample_bus/` | Phase 0 evidence from the sample bus photo: `scene.json` and `summary.png` |
| `phase1/room_twin_kaggle.ipynb` | **Phase 1 notebook.** Room photo → floor, walls, each object as a box with size, guessed mass and material, `room_scene.json` and a 3D viewer |
| `phase1/room_twin.py`, `phase1/seg_indoor_stage.py` | The room twin and indoor segmentation code used by the notebook |
| `phase1/synthetic_test_room_scene.json` | Output from a synthetic test room, used to check the code without a GPU |
| `phase1/tests/` | CPU tests on synthetic rooms: tall furniture hidden in the wall mask, see-through chair, doorway to another room, items on surfaces, no overlaps |
| `phase1/results/sample_basement/` | Phase 1 evidence from the sample basement photo: `room_scene.json`, `summary.png`, depth and segmentation previews, `room_twin_viewer.html` |
| `phase1/results/own_room_segmentation.png` | Phase 1 segmentation result on a second room photo (13 objects, screenshot only) |
| `phase1/results/own_photo_room/` | Phase 1 `room_scene.json` and viewer from one own room photo (photo not included); `room_scene_repaired.json` has supports and overlaps fixed |
| `docs/` | **Web simulator.** The page GitHub Pages serves, plus one sample photo. See [`docs/README.md`](docs/README.md) |
| `phase2/robot_safety_lab.html` | **Phase 2–4.** Physics check, virtual pusher and safety map in one HTML file. See [`phase2/README.md`](phase2/README.md) |
| `phase2/results/` | Example `safety_map.json` and `safety_report.md` for the sample living room and the basement twin |
| `room-gravity/` | Room Gravity Lab (three.js + Rapier, single HTML file) and `room_to_scene.py`. See [`room-gravity/README.md`](room-gravity/README.md) |

---

## How to run on Kaggle

One-time setup: sign up at [kaggle.com](https://www.kaggle.com) and verify your phone number (Settings → Phone verification). Without it, GPU and internet stay locked.

1. **Import the notebook.** [kaggle.com/code](https://www.kaggle.com/code) → New Notebook → **File → Import Notebook** → upload `phase0/phase0_kaggle.ipynb` (or the simple notebook).
2. **GPU.** Right panel → Session options → **Accelerator → GPU T4 x2** (the notebook uses one T4).
3. **Internet.** Same panel → **Internet → On** (needed to download models).
4. **HF_TOKEN (optional, for SAM 3).** Request access at [huggingface.co/facebook/sam3](https://huggingface.co/facebook/sam3), create a read token, then **Add-ons → Secrets → Add** a secret named `HF_TOKEN` and tick it for this notebook. Without it the notebook uses Mask2Former automatically. Never paste the token into a cell.
5. **Your photo (optional).** Right panel → **Input → Upload → New Dataset**, drop in your photo, Create. Then in the `# ⚙️ Settings` cell set `SOURCE = "kaggle_input"` (default `"sample"` uses a public street photo). Use the original phone photo if you can: WhatsApp strips the focal length.
6. **Run All.** The first run spends about 10–15 minutes building the model environments; each model stage after that takes about a minute.
7. **Results** are in `/kaggle/working/outputs` plus a zip. Download them from the Output panel before the session ends. Open the `.ply` splat in [superspl.at/editor](https://superspl.at/editor) or with the simple notebook's `viewer.html`. The `.ply` splats and zips are not stored in this repo because they are large (about 66 MB each).

Room Gravity Lab needs no GPU: open `room-gravity/index.html` in Chrome or Edge (needs internet for the CDN libraries), or run `python -m http.server` in that folder.

---

## Hardware notes

- **Kaggle (free T4, 16 GB) is the main target.** About 30 free GPU hours a week.
- **Local PC (RTX 3050, 6 GB) is not targeted** for the full pipeline: SHARP, DA3 and SAM 3 together are too heavy. A light version (Depth Anything V2 Small, a small segmentation model, fp16, one model at a time) is possible later.
- The browser simulator runs on any normal laptop.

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
- **Not forensic proof.** For accident replay, many different stories can end in the same photo. The tool shows plausible versions, not what actually happened.
- **Not everything is tested.** See [What works today](#what-works-today) for what has and has not run on a real GPU.
