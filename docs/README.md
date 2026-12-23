# Room Twin Simulator (web page)

Live page: https://srinixo.github.io/Photo-to-3D-Scene-Twin/

`index.html` is the whole app, with no build step. It needs internet, because three.js and Rapier load from
cdn.jsdelivr.net.

## Use your own room

- **On your PC:** double-click `Start simulator.bat` in the project folder and choose **Add a photo**. The helper sends
  it to the helper, which makes the 3D room on your own GPU (or on Kaggle), and the room opens by itself. See [`helper/README.md`](../helper/README.md).
- **On the public page:** choose **Open a room file** and pick a room zip. It is read in the browser
  and not uploaded. The page can't make rooms there, because it can't reach your GPU.

## What it shows

Room size, the size of each object, and the photo laid over the 3D room from the photo's camera position.

Gravity, shaking and the robot push test are hidden for now. Add `?tests` to the address to bring them back.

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

Headless Chromium with software graphics: the photo button with a stand-in for Kaggle, both sample rooms, a Kaggle-style zip, a hand-made test `.glb`, wrong files,
and a phone-sized screen. Also with real SAM 3D meshes from one room.

Sample photo: NYU Depth V2 (from the Open3D sample data).
