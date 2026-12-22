# Room Twin Simulator (web page)

Live page: https://srinixo.github.io/Photo-to-3D-Scene-Twin/

`index.html` is the whole app: no build and no server. You can also download it and double-click it. It needs
internet, because three.js and Rapier load from cdn.jsdelivr.net.

## Use your own room

1. Run `phase1/room_twin_kaggle.ipynb` on Kaggle with your photo (the page's **Open your room** button links to it).
2. Download the `room_twin_….zip` it makes.
3. Drop the zip on the page. `room_scene.json` on its own works too, but then there is no photo to compare with.

The page can't turn a photo into 3D itself: that step needs a GPU, and this page is static so that hosting stays
free. Files you open are read in the browser and are not uploaded.

## What it does

- **Room:** size, a stability check, and the photo laid over the 3D room from the photo's camera position.
- **Gravity:** strength, tilt and earthquake shaking, with a log of what slid, toppled or fell.
- **Robot test:** the push test from [`phase2`](../phase2/README.md). Each object ends up safe, may tip, may fall,
  rolls away, too heavy or blocked. Results export as `.md` and `.json`.

It draws a frame only when something moves, and switches to low-power drawing if the computer is slow.

## Meshes (.glb)

Drop `.glb` files together with the room, include them in the zip, or add them to a room that is already open. A mesh
is matched to an object or furniture piece by:

- a `"mesh": "name.glb"` (or `"mesh": {"file": "name.glb"}`) field in `room_scene.json`, or
- its file name: `chair_1.glb` goes with `"label": "chair 1"`.

Meshes must be y-up and turned to match the room's axes. Each is stood on its object's base and scaled to the measured
height. A mesh changes only how the object looks: the physics still uses the box, cylinder or sphere. Draco or
meshopt compressed files are not supported.

## Tested

Headless Chromium with software graphics: both sample rooms, a Kaggle-style zip, a hand-made test `.glb`, wrong files,
and a phone-sized screen. Not tested with a real SAM 3D mesh.

Sample photo: NYU Depth V2 (from the Open3D sample data).
