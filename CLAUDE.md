# CLAUDE.md

Notes for Claude Code sessions in this repo. Last checked against the code on 2026-12-22. This is a summary that is
updated by hand: when it disagrees with the code or `git log`, trust those and fix this file.

## What this project is

One photo of a room in, a simple 3D room out. The current focus is **only this flow** (the owner's decision, 2026-12-22):
take a photo → add it in the web simulator → see the 3D room. `README.md` has the full description.

1. `Start simulator.bat` runs `helper/room_helper.py` on the owner's PC. It gives `/api` on 127.0.0.1:8765, starts `frontend/`
   (Vite, localhost:5173) and opens that (the owner's decision, 2026-12-24). `docs/` is not used here.
2. The page posts the photo. If `local-gpu/.venv` exists, the helper (`GpuJobs`) runs `local-gpu/make_room.py` and then
   `local-gpu/sam3d/run.sh` in WSL, and saves one zip in `inputs/rooms/`. Otherwise, or with `--kaggle` (`Jobs`), it
   uploads the photo to a private Kaggle dataset and pushes `room-reconstruction/room_twin_kaggle.ipynb` as a private notebook. Own GPU
   instead of Kaggle is the owner's decision (2026-12-23).
3. The page opens the zip. `room_scene.json` in it joins the two halves.

## Status

| Part | Where | Status |
|---|---|---|
| Helper, own GPU | `helper/` | Works on the owner's PC through the real button: photo to opened room with 6 SAM 3D shapes in 9.5 min (2026-12-23). Without SAM 3 and SAM 3D it also works on a second PC (RTX 5060 8 GB): the public sample photo, sent to the page's `/api/photo`, became a room with simple shapes in 61 s (2026-12-24). The desk box was checked with a stand-in only. |
| Helper, Kaggle | `helper/` | Backup for PCs without an NVIDIA GPU. Tested with a stand-in; sign-in, upload and starting the notebook worked on the owner's PC. A finished run is not confirmed. |
| Room notebook | `room-reconstruction/room_twin_kaggle.ipynb` | Works on Kaggle by hand, also with SAM 3 on a real room photo. Shapes are still rough. |
| Room on own GPU | `local-gpu/` | Works on the owner's PC (RTX 3050 6 GB, Windows), run by hand: about 40 s with Mask2Former, 44 s with SAM 3 (`--finder sam3`). `--desk` is for desk close-ups. Used by the photo button. |
| SAM 3D on own GPU | `local-gpu/sam3d/` | Works on the same PC in WSL2: about 1 min per object (2.5 min for a backpack), 2.5 to 4.7 GB. If the mesh step doesn't fit on the GPU, it runs again in normal RAM (`decode_mesh_in_ram` in `lowmem.py`; one backpack so far). Checked on four photos (2026-12-23). Used by the photo button. |
| Web simulator | `frontend/` | React, three.js and Vite, ported from `docs/index.html` (2026-12-24). This is the one to work on. Same robot test results as `docs/` on the basement sample. `Start simulator.bat` starts it together with the helper. The photo button itself was clicked with a stand-in GPU only; the same request also ran on a real GPU. Gravity and robot tests are hidden; `?tests` in the address shows them. |
| Public page | `docs/index.html`, live at https://srinixo.github.io/Photo-to-3D-Scene-Twin/ | Works, but no longer worked on (the owner's decision, 2026-12-24). It can't make rooms. |

### Still rough or not confirmed

- Objects are boxes, cylinders and spheres. Chair boxes tend to be too big, and small items can sit slightly off.
- The desk and laptop fix (a partly hidden table top grows to hold what rests on it) is confirmed on a Kaggle run with
  SAM 3.
- Half-hidden things (2026-12-24): a seat keeps its own cushions, a chair with hidden legs stands on the floor, and SAM 3D gets
  each object without its neighbours (`alone` in `local-gpu/sam3d/room_meshes.py`, not for chairs, sofas and tables). Shapes were
  checked on one photo on the PC. Hidden parts are still SAM 3D's guess.
- Window ledges, and calendars and pictures on a wall, are in the room since 2026-12-24. Things that lie inside a calendar's or
  picture's outline are left out as printed. Checked on two own photos on the PC, not on Kaggle.
  On the PC a calendar or picture gets no SAM 3D: `sam3d/looks.py` puts the photo on a thin panel. It also tones down a shape
  that came out much brighter than the photo (a black cloth had become light grey).
- SAM 3 only finds what is in its word list (`SAM3_PROMPTS` in `room-reconstruction/seg_indoor_stage.py`). On the PC, Qwen3.5-2B adds words
  per photo (`local-gpu/scripts/word_list.py`, 2026-12-24, four photos); without its download only the fixed list is used. `cloth` was added for a
  sheet (2026-12-23) and checked on three photos on the PC, not on Kaggle.
- Mass and friction are guesses per object type (`CLASSES` in `room-reconstruction/room_twin.py`), so "too heavy" is a guess too.

## What's next

1. Demo video and write-up.
2. Better match for thin or partly hidden objects (table, watch, notebook).

## Running things

**Notebook (Kaggle, not this PC).** Kaggle → New Notebook → File → Import Notebook. Set Accelerator to GPU T4 x2 and
Internet to On, edit the Settings cell, Run All, then download the zip from Output before the session ends.

- `SOURCE = "sample"` uses a public photo. For an own photo, add it as a Kaggle dataset and use `"kaggle_input"`.
- SAM 3 is gated on Hugging Face: request access, then add a Kaggle secret named `HF_TOKEN`. Without it the notebook falls
  back to Mask2Former.
- Kaggle keeps old copies of imported notebooks. After a change here, import the file again.
- Kaggle allows one GPU session at a time.

**Simulator.** `Start simulator.bat` on Windows starts the helper and the page (http://localhost:5173). It needs Node.js 20.19+ or
22.12+, and installs `frontend/node_modules` the first time. Page only: `npm run dev` in `frontend/`. Vite passes `/api` on to the helper.

**Tests.** CPU only, need just NumPy, take a few seconds:

```
python helper/tests/test_room_helper.py
python room-reconstruction/tests/test_room_shapes.py
python room-reconstruction/tests/test_tall_furniture.py
python room-reconstruction/tests/test_hidden_chair.py
python room-reconstruction/tests/test_on_walls.py
python local-gpu/tests/test_word_list.py      # needs Pillow
python local-gpu/tests/test_looks.py
python local-gpu/tests/test_gpu_config.py
```

**Own GPU.** See `local-gpu/README.md`. It reads the depth stage out of the room notebook and runs the two `room-reconstruction/`
files. Its photos, results and models sit in the same folder, and `local-gpu/.gitignore` lets only the scripts through.
`local-gpu/sam3d/README.md` covers the SAM 3D meshes; its software and weights are in `~/sam3d` in WSL.

The normal SAM 3 and SAM 3D code does not fit in 6 GB; only the versions in `local-gpu/` do. Don't start heavy model runs
on the PC without asking, and keep it awake during them.

## Things that are easy to break

- **The room code exists twice.** `room-reconstruction/room_twin.py` and `room-reconstruction/seg_indoor_stage.py` are also pasted into
  `%%writefile` cells of `room-reconstruction/room_twin_kaggle.ipynb`, and Kaggle runs only the notebook's copy. Change both, and
  keep them identical.
- **`frontend/src/simulator/simulator.js` finds elements by `id`** and fills them in itself, so the React components keep the ids
  and hold no state.
- **Settings that depend on the graphics card are only in `local-gpu/gpu_config.py`** (2026-12-24). The helper, `make_room.py`, `setup.ps1`,
  `sam3d/setup_env.sh` and `sam3d/room_meshes.py` read it. The 6 GB values are the ones tested on the RTX 3050. SAM 3D is installed on the
  RTX 5060 PC and its parts load there, but no mesh was made on it yet.
- **`local-gpu/` borrows code.** `scripts/sam3_finder.py` patches `room-reconstruction/seg_indoor_stage.py` in memory (`SAM3_PROMPTS`),
  `scripts/desk_scene.py` uses helpers of `room-reconstruction/room_twin.py`, and `sam3d/adapter.py` and `assemble.py` came from
  a SAM 3D notebook that was removed (last in `b599ba7`). "Phase 0" in them means that notebook's scene layout.
- **Room coordinates:** metres, y up, floor at y = 0, room centred on x = z = 0, camera looks towards −z. A position
  is the bottom centre of the item.
- **The helper reads the scripts' output:** the `zip:` line of `make_room.py`, and `to do:`, `<label> {"id"...}` and
  `RUN_DONE` of `sam3d/room_meshes.py`. Keep those lines.
- **The helper edits the notebook's Settings cell** by matching `SOURCE = "..."` and `INPUT_IMAGE = "..."`. Keep those
  two lines in that form.
- **`room_scene.json` is shared** by the notebooks and `docs/`. Add keys if needed, but
  don't rename or remove existing ones.
- **`hidden: true` on a furniture item** (a block under something that lies in a chair) means: physics yes, drawing no.
- **Meshes change only the look.** Physics always uses the simple shape.
- **`docs/` is the live website.** A push to `main` updates it.

## Rules

- **This repo is public. Never commit photos of a home or of people, or anything made from them** (scene files,
  meshes, viewers, screenshots). Only the public sample photos and their results belong here.
- **Never use `git add .` or `git add -A`.** `.gitignore` skips `inputs/` and every result folder not named
  `sample_...`, but a private photo saved anywhere else would still be added. Add files by name and check `git status`
  before each commit. Never name a private result folder `sample_...`.
- No `.ply` or `.zip` files, no tokens or passwords, and no personal details or PC paths.
- Keep only needed files. Don't re-add the old notebooks and results that were removed in commit `29ecd1f`, the `phase0/` notebooks, `phase2/` or
  `room-gravity/`, whose tests live on in `docs/index.html`.
- Pushing straight to `main` is fine; pull requests aren't needed. Run `git pull` first, since `main` is also updated
  from elsewhere.
- Say plainly what was tested and what wasn't. The README's "What works today" and "Honest limits" sections follow
  this, so keep them true.
- When something changes that this file describes, update this file in the same commit.
