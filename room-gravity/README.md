# Room Gravity Lab (spike)

A small browser demo: a room with ~26 everyday objects (mugs, books, a bottle, a block tower,
balls, a lamp, boxes) sitting on a table, a bookshelf and a wall ledge. You change gravity,
tilt it, shake the room, or click objects, and it tells you which objects **slid, toppled or fell off**.

Stack: three.js (rendering) + Rapier (physics, runs as WebAssembly in the browser). No install, no server, $0.

## Run it

Quickest: open the hosted copy at https://claude.ai/artifact/NtQ7SXJvbhHEgNCGA7jzCK (Download JSON is hidden there; Load JSON works).

Option A (simplest): download `index.html` and double-click it. It opens in Chrome / Edge / Firefox.
It needs internet the first time, because three.js and Rapier load from the jsDelivr CDN.

Option B (if your browser blocks it from a file): in the folder with `index.html` run

    python -m http.server 8000

and open http://localhost:8000.

## What to try

1. **Compare gravities** (left panel). Runs the same test under Zero-g, Moon, Mars, Earth and Jupiter
   off-screen and gives a table. With the default 2 cm shake I got (stable / slid / toppled / fell off, out of 26):

   | Gravity | Stable | Slid | Toppled | Fell off |
   |---|---|---|---|---|
   | Zero-g | 0 | 1 | 6 | 19 (floated away) |
   | Moon 1.62 | 3 | 7 | 10 | 6 |
   | Mars 3.71 | 8 | 1 | 11 | 6 |
   | Earth 9.81 | 10 | 1 | 10 | 5 |
   | Jupiter 24.8 | 17 | 1 | 8 | 0 |

2. Pick **Moon**, press **Shake 3 s**, then **Reset**, pick **Jupiter**, shake again. Watch the difference.
3. **Tilt** the gravity direction (like tipping the whole room). Balls roll at any tilt; flat objects only start sliding once the tilt beats their friction, and tall ones topple.
4. **Click** an object to nudge it. Every object gets the same speed kick, so heavy ones get a bigger push.

## Why lower gravity alone does nothing

If you only drag the gravity slider, nothing moves. An object resting on a flat surface stays put
under *any* downward gravity: the surface holds it up. What gravity changes is **how hard friction and
weight hold things in place**:

- Friction force = friction coefficient x mass x g. Lower g means less grip, so the same shake makes things slide.
- A tall thin object topples when the sideways push beats its weight's righting effect
  (roughly when sideways acceleration > g x width / height). Lower g, easier to topple.
- In zero-g there is nothing pulling things back down, so any bump sends them floating.

That's why the demo needs a disturbance (shake, tilt or click) to show the effect of gravity.

## Where the masses come from

A photo gives **shape and position, not weight**. Each object gets a type (mug, book, bottle, ball...)
and the type gives a density, friction and bounciness (see `MATERIALS` near the top of the script in
`index.html`). Mass = density x volume of the shape. You can override per object with `"mass"`,
`"friction"`, `"restitution"` in the JSON (the football and tennis ball do this).

## Using a reconstructed room instead of the hand-built one

`room_to_scene.py` turns **metric depth + segmentation masks** (what the Phase 0 notebook produces:
Depth Anything for depth, SAM for masks) into the same JSON format. Then press **Load scene JSON** or
drag the file onto the page.

    python room_to_scene.py --depth depth.npy --hfov 70 --masks masks/ --out room_scene.json

Masks are PNGs named `<class>__<label>.png`, e.g. `mug__mug_1.png`, `table__table.png`,
`floor__floor.png`. The floor mask is used to find which way is down. Or call `build_scene(depth, K, masks)`
from Colab.

What it does: back-projects each mask's pixels to 3D, levels the room using the floor plane, makes a
box / cylinder / sphere per object by class, turns tables and shelves into furniture (shelf boards are
placed where objects rest), and snaps each object onto the surface under it.

Tested on a synthetic ray-cast room (known table, mug, bottle, book, 0.5% depth noise): positions came
back within about 1 to 2 cm and heights within 1 cm. It has not been run on a real photo yet.

Known limits of a single photo: the back of an object isn't seen, so thickness is guessed; furniture is
assumed axis-aligned (no rotation); tables are modelled as a top plus four legs; anything hidden behind
something else is missing. Furniture is fixed in place (it shakes with the room but can't fall over).

## Files

- `index.html`: the whole demo (sample room is embedded).
- `sample_room.json`: the sample room as a separate file, to copy and edit.
- `room_to_scene.py`: depth + masks to scene JSON.
