# CLAUDE.md

Notes for Claude Code sessions in this repo. Last checked against the code on 2026-12-22. This is a summary that is
updated by hand: when it disagrees with the code or `git log`, trust those and fix this file.

## What this project is

One photo in, a simple 3D "digital twin" out, then physics tests on the twin. The current focus is **indoor rooms**:
photo of a room → floor, walls and objects with sizes in metres → a virtual robot fingertip pushes each object → each
object is rated safe, may tip, may fall, rolls away, too heavy or blocked. `README.md` has the full description.

There are two halves, joined by one file, `room_scene.json`:

1. **Photo to 3D** needs a GPU and runs in Kaggle notebooks (`phase0/`, `phase1/`).
2. **Simulation** runs in the browser (`docs/index.html`) with no server.

## Phases and status

| Phase | Where | Status |
|---|---|---|
| 0. Street photo to 3D | `phase0/phase0_kaggle.ipynb` | Works on Kaggle with the sample bus photo and Mask2Former. SAM 3 and an own photo are untested in this notebook. |
| 1. Room twin | `phase1/room_twin_kaggle.ipynb` | Works on Kaggle, also with SAM 3 on a real room photo. Shapes are still rough. |
| 2–4. Physics check, pusher, safety map | `phase2/robot_safety_lab.html` | Works. The web simulator includes the push test and is the version to use. |
| 5. Web simulator | `docs/index.html`, live at https://srinixo.github.io/Photo-to-3D-Scene-Twin/ | Works. Demo video and write-up still to do. |
| SAM 3D meshes | `phase0/sam3d_meshes_kaggle.ipynb` | Objects ran on a Kaggle T4. See below for what is not confirmed. |

`room-gravity/` is the first physics demo. Keep it: the Phase 1 notebook downloads `room-gravity/index.html` from
`main` to build its viewer.

### Still rough or not confirmed

- Objects are boxes, cylinders and spheres. Chair boxes tend to be too big, and small items can sit slightly off.
- The desk and laptop fix (a partly hidden table top grows to hold what rests on it) is confirmed on a Kaggle run with
  SAM 3.
- The SAM 3D step that fits each mesh to the photo was checked only on saved results, not yet inside Kaggle.
- `OBJ_MAX_ACTORS` is now 6, so that small items such as a laptop and a bottle get real meshes. Not run yet.
- SAM 3D Body (people) and the notebook's bus sample have never been run.
- The web simulator was tested with real SAM 3D meshes (desk run) only in headless Chromium.
- Mass and friction are guesses per object type (`CLASSES` in `phase1/room_twin.py`), so "too heavy" is a guess too.

## What's next

1. Re-run `phase0/sam3d_meshes_kaggle.ipynb` on Kaggle with the full Phase 1 results zip as input. Check the laptop
   and bottle meshes. If they come out badly, the fallback is a laptop made of two thin panels and a plain cylinder
   for the bottle.
2. Open that room, with its meshes, in the web simulator and run the robot test. Drop the Phase 1 zip (or its
   `room_scene.json`) and the SAM 3D zip together, or the SAM 3D zip onto a room that is already open. The simulator
   reads `scene_meshes.json` to match `actor_0N_<class>.glb` to each object by its `room_label`, places a fitted mesh
   at its own `mesh.position_world` at true size, and skips box stand-ins (`box_proxy`). "Show physics shapes" draws
   the boxes physics uses over the meshes. Checked on the desk run in headless Chromium (2026-12-22).
3. Demo video and write-up.

## Running things

**Notebooks (Kaggle, not this PC).** Kaggle → New Notebook → File → Import Notebook. Set Accelerator to GPU T4 x2 and
Internet to On, edit the Settings cell, Run All, then download the zip from Output before the session ends.

- `SOURCE = "sample"` uses a public photo. For an own photo, add it as a Kaggle dataset and use `"kaggle_input"`.
- SAM 3 and SAM 3D are gated on Hugging Face: request access to each model, then add a Kaggle secret named `HF_TOKEN`.
  Without it, Phases 0 and 1 fall back to Mask2Former; the SAM 3D notebook can't make meshes.
- The SAM 3D notebook needs the **full** results zip (photo, depth, masks), not only the `.json`.
- Kaggle keeps old copies of imported notebooks. After a change here, import the file again.
- Kaggle allows one GPU session at a time.

**Web pages.** Double-click `docs/index.html`, or run `python -m http.server 8000` in `docs/` and open
http://localhost:8000. They need internet, because three.js and Rapier load from jsDelivr. There is no build step.

**Tests.** CPU only, need just NumPy, take a few seconds:

```
python phase1/tests/test_room_shapes.py
python phase1/tests/test_tall_furniture.py
```

A local GPU with 6 GB is too small for the full pipeline. Don't start heavy model runs on the PC without asking.

## Things that are easy to break

- **The Phase 1 code exists twice.** `phase1/room_twin.py` and `phase1/seg_indoor_stage.py` are also pasted into
  `%%writefile` cells of `phase1/room_twin_kaggle.ipynb`, and Kaggle runs only the notebook's copy. Change both, and
  keep them identical.
- **Room coordinates:** metres, y up, floor at y = 0, room centred on x = z = 0, camera looks towards −z. A position
  is the bottom centre of the item.
- **`room_scene.json` is shared** by the notebooks, `docs/`, `phase2/` and `room-gravity/`. Add keys if needed, but
  don't rename or remove existing ones.
- **Meshes change only the look.** Physics always uses the simple shape.
- **`docs/` is the live website.** A push to `main` updates it.

## Rules

- **This repo is public. Never commit photos of a home or of people, or anything made from them** (scene files,
  meshes, viewers, screenshots). Only the public sample photos and their results belong here.
- **Never use `git add .` or `git add -A`.** `.gitignore` skips `inputs/` and every result folder not named
  `sample_...`, but a private photo saved anywhere else would still be added. Add files by name and check `git status`
  before each commit. Never name a private result folder `sample_...`.
- No `.ply` or `.zip` files, no tokens or passwords, and no personal details or PC paths.
- Keep only needed files. Don't re-add the old notebooks and results that were removed in commit `29ecd1f`.
- Pushing straight to `main` is fine; pull requests aren't needed. Run `git pull` first, since `main` is also updated
  from elsewhere.
- Say plainly what was tested and what wasn't. The README's "What works today" and "Honest limits" sections follow
  this, so keep them true.
- When something changes that this file describes, update this file in the same commit.
