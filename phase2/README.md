# Phase 2–4: Robot Safety Lab (virtual pusher + safety map)

One HTML file, no install, no build: `robot_safety_lab.html`.

It loads a room twin (`room_scene.json` from Phase 1, or the hand-built sample room), checks that the
twin sits still in the physics engine (Phase 2), then a **virtual robot fingertip** pushes every object
from 4 or 8 sides (Phase 3) and each object gets a safety verdict, shown as a colour in 3D and in a
table (Phase 4). No robot hardware is needed.

| Colour | Verdict | Meaning |
|---|---|---|
| green | **Safe** | slides or stays put from every side it can be pushed from |
| orange | **May tip** | ends up knocked over from at least one side |
| red | **May fall** | drops off its support (more than 20 cm), or knocks another object off |
| purple | **Rolls away** | ends up more than 30 cm away, or a ball is still rolling 6 s later |
| blue | **Too heavy** | needs more than the robot's force limit to move from every side |
| grey | **Blocked** | no free side to push from, or every push jams it against a wall or furniture |

## How to open it

1. Download `robot_safety_lab.html` and double-click it (Chrome, Edge or Firefox). It needs internet the
   first time, because three.js and Rapier load from the jsDelivr CDN.
   If the browser blocks it, run `python -m http.server 8000` in this folder and open
   http://localhost:8000/robot_safety_lab.html.
2. Pick a scene in the **Scene** list, or drag your own `room_scene.json`
   (for example `phase1/results/own_photo_room/room_scene.json`) onto the page.
3. Read the **Phase 2 check** box: it says whether every object stays at rest for 3 s with nothing touching it.
4. Press **Run push test**. It takes about 2 s for a small twin and about 8 s for the 26-object sample room.
5. Click a row on the right to see each side's result and to **replay** the worst (or safest) push live,
   with the robot fingertip visible. **Photo view** puts the camera where the photo was taken.
6. **Export**: `safety_map.json` (all numbers, per object and per side) and `safety_report.md` (a short report).

## What the virtual pusher does

For each object and each side (front = camera side +z, right = +x, back = back wall −z):

1. Restore a settled copy of the room (Rapier snapshot), so every push starts from the same state and
   pushes don't affect each other.
2. Place a ball fingertip (6–20 mm radius, scaled to the object) 5 cm away, at 60% of the object's height.
   The side is **blocked** if the fingertip would start inside, or move through, a wall or furniture, or if
   there isn't 35 cm of free space behind it for the arm. If a neighbouring object is in the way it starts
   closer (down to 5 mm).
3. Move the fingertip at a fixed speed (default 0.25 m/s) until it is 10 cm past the point where it first
   touches, hold 0.25 s, back off, then watch for 2 s (up to 6 s if the object is still rolling or sliding).
   Like a force-limited robot, the fingertip **stops** if the push force stays above the force limit.
4. Record slide distance, largest tilt, drop, peak speed, impact energy (½mv²), the push force measured
   by Rapier, and any other object that fell or tipped.
5. When the robot stops, the side counts as **too heavy** if sliding that object alone needs at least half
   the force limit (friction × mass × g), otherwise as **jammed** (it was pushed into a wall, furniture or
   other objects). Balls get a little rolling resistance (angular damping), since Rapier has none.

Sliders change speed, push depth, force limit, push height and 4/8 directions. The gravity slider
(under *Gravity & shake*) also applies to the push test.

## Tested

Headless Chromium + Playwright with the real page (three.js 0.187, Rapier 0.21), on:

| Scene | Phase 2 check | Push test (8 sides) | Result |
|---|---|---|---|
| Sample living room (hand-built, 26 objects) | 26/26 at rest | 208 pushes, ~8 s | 11 safe, 3 may tip, 10 may fall, 1 too heavy, 1 blocked |
| Phase 1 twin, NYU basement sample (6 objects) | 6/6 at rest | 48 pushes, ~2 s | 2 safe, 3 may tip, 1 too heavy |
| Phase 1 synthetic test room (3 objects) | 3/3 at rest | 24 pushes, <1 s | 1 safe, 1 may fall, 1 too heavy |
| Own photo twin (from `phase1/results/own_photo_room`) | 8/9 at rest, bottle 2 moves by itself | 72 pushes, ~2 s | 3 safe, 3 may tip, 2 may fall, 1 too heavy |

Spot checks that match intuition: the mug at the table edge falls only when pushed towards the edge;
pushing the bottom of the block tower knocks the top blocks off; the 4.8 kg moving box with another box on
top needs ~41 N (friction 0.55 × 7.7 kg × 9.81 ≈ 41 N), so it is too heavy for a 25 N robot.
Example outputs (`safety_map.json`, `safety_report.md`) are in `results/`.

Not tested: on a real GPU or on the user's own PC browser (only headless Chromium with software
WebGL); against a real robot.

## Limits

- Shapes are boxes, cylinders and spheres from one photo; the hidden back of each object is guessed.
- Mass and friction come from a class table, not the photo, so "too heavy" depends on those guesses.
- The fingertip is position-controlled with a force cut-off; a real robot's force control is smoother.
- The football on the bookshelf is rated safe: from the sides the robot can reach, it either rolls
  about 20 cm along the shelf or is pushed into the back panel (robot stops). Clicking an object is a
  separate, much harder kick (1.2 m/s) and can knock it off the shelf.
- Only the fingertip touches things in the physics; the arm is only checked for free space.
- Furniture is fixed in place, so a robot pushing a table or shelf isn't covered.
