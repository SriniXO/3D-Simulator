# Robot push safety report

Scene: **Room twin (sample)**  
Created: 2026-12-21T07:26:42.866Z with Rapier 0.21 (rapier3d-compat) in the browser, 120 Hz

## Summary

| Safe | May tip | May fall | Rolls away | Too heavy | Blocked |
|---|---|---|---|---|---|
| 2 | 3 | 0 | 0 | 1 | 0 |

**Phase 2 check:** 6/6 objects stay at rest for 3 s with no push.

## Virtual pusher

- Tool: kinematic ball fingertip (radius 6-20 mm, scaled to object height) on a horizontal arm that needs 35 cm of free space
- 8 directions per object, 3 push(es) in a row per side, 0.25 m/s, 10 cm past first touch, at 60% of object height
- Force limit 25 N: the fingertip stops when the push force stays above it ("too heavy" if sliding the object alone needs at least half the limit, otherwise "jammed" against something)
- Gravity 9.81 m/s². Rolls away = ends more than 20 cm further than the robot pushed it. Fell = dropped more than 0.2 m; tipped = ends tilted more than 40°
- Directions: front = +z (camera side), right = +x, back = -z (back wall)

## Objects

| Object | Mass | Verdict | Why | Safest side | Median push force |
|---|---|---|---|---|---|
| bottle 1 | 667 g | May tip | tips over when pushed from front, front-right, right, back-right, back, back-left, left, front-left | - | 4.2 N |
| chair 1 | 2.0 kg | May tip | tips over when pushed from front-right, right, back-right, back-left, left, front-left | front | 4.8 N |
| box 3 | 728 g | May tip | tips over when pushed from front-right, right; jams against something from 2/8 sides; 1/8 sides blocked | front-left | 3.2 N |
| chair 2 | 8.1 kg | Too heavy | needs 45 N or more, limit 25 N | - | 51.1 N |
| box 1 | 2.6 kg | Safe | slides up to 32 cm | front-right | 16.5 N |
| box 2 | 2.4 kg | Safe | slides up to 32 cm; 2/8 sides blocked | front-right | 16 N |

## Limits

- Shapes are simple boxes, cylinders and spheres from one photo; the hidden back of each object is guessed.
- Mass and friction come from a class table, not from the photo, so "too heavy" depends on those guesses.
- The fingertip is position-controlled with a force cut-off; a real robot's force control is smoother.
- Furniture is fixed in place. Only the fingertip touches things in the physics; the arm is only checked for free space (35 cm, straight back from the fingertip).
