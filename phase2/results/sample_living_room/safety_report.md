# Robot push safety report

Scene: **Sample living room (hand-built)**  
Created: 2026-12-21T07:26:37.132Z with Rapier 0.21 (rapier3d-compat) in the browser, 120 Hz

## Summary

| Safe | May tip | May fall | Rolls away | Too heavy | Blocked |
|---|---|---|---|---|---|
| 5 | 3 | 16 | 0 | 1 | 1 |

**Phase 2 check:** 26/26 objects stay at rest for 3 s with no push.

## Virtual pusher

- Tool: kinematic ball fingertip (radius 6-20 mm, scaled to object height) on a horizontal arm that needs 35 cm of free space
- 8 directions per object, 3 push(es) in a row per side, 0.25 m/s, 10 cm past first touch, at 60% of object height
- Force limit 25 N: the fingertip stops when the push force stays above it ("too heavy" if sliding the object alone needs at least half the limit, otherwise "jammed" against something)
- Gravity 9.81 m/s². Rolls away = ends more than 20 cm further than the robot pushed it. Fell = dropped more than 0.2 m; tipped = ends tilted more than 40°
- Directions: front = +z (camera side), right = +x, back = -z (back wall)

## Objects

| Object | Mass | Verdict | Why | Safest side | Median push force |
|---|---|---|---|---|---|
| mug | 312 g | May fall | falls off when pushed from front; knocks off tennis ball | back-left | 1.7 N |
| mug at edge | 312 g | May fall | falls off when pushed from back-right, back, back-left, left, front-left | right | 2.1 N |
| water bottle | 520 g | May fall | falls off when pushed from front, front-right, back-left, front-left | - | 0.9 N |
| laptop | 2.0 kg | May fall | falls off when pushed from back | front-right | 10.9 N |
| block 1 | 600 g | May fall | falls off when pushed from left | back-left | 16.1 N |
| block 2 | 600 g | May fall | falls off when pushed from back-left, left, front-left; knocks off block 3, block 4, water bottle | - | 17.6 N |
| block 3 | 600 g | May fall | falls off when pushed from front, front-right, back-right, back, back-left, left, front-left; knocks off block 4 | - | 9.1 N |
| block 4 | 600 g | May fall | falls off when pushed from front, front-right, right, back-right, back, back-left, left, front-left | - | 4.8 N |
| tennis ball | 58 g | May fall | falls off when pushed from front, front-right, right, back-right, front-left | back-left | 0 N |
| cardboard box | 900 g | May fall | falls off when pushed from front-right, right, back-right, back, back-left | front-left | 6.5 N |
| pen holder | 233 g | May fall | falls off when pushed from front, front-right, front-left; knocks off tennis ball | - | 1.9 N |
| vase | 1.7 kg | May fall | knocks off photo frame; jams against something from 1/8 sides; 4/8 sides blocked | - | 6 N |
| plant pot | 1.1 kg | May fall | falls off when pushed from right; jams against something from 3/8 sides; 3/8 sides blocked | left | 7.4 N |
| candle | 382 g | May fall | falls off when pushed from front-right, left, front-left; jams against something from 1/8 sides; 3/8 sides blocked | - | 1.1 N |
| floor lamp | 7.9 kg | May fall | falls off when pushed from right, back-right, back, back-left | front | 11.3 N |
| moving box (top) | 2.9 kg | May fall | falls off when pushed from front, front-right, right, back, back-left, left, front-left | back-right | 19.2 N |
| book 4 | 796 g | May tip | tips book 5, book 6 (loose); jams against something from 1/8 sides; 6/8 sides blocked | - | 4 N |
| book 6 (loose) | 796 g | May tip | tips over when pushed from front-right, right, left, front-left; 3/8 sides blocked | front | 0.9 N |
| photo frame | 700 g | May tip | tips over when pushed from front, front-right, front-left; 4/8 sides blocked | left | 4.8 N |
| moving box (bottom) | 4.8 kg | Too heavy | needs 71 N or more, limit 25 N | - | 73.4 N |
| storage box | 1.3 kg | Blocked | every reachable side pushes it into a wall, furniture or other objects | - | 9.7 N |
| book 1 | 796 g | Safe | slides up to 11 cm; 7/8 sides blocked | front | 4 N |
| book 2 | 796 g | Safe | slides up to 11 cm; 7/8 sides blocked | front | 4 N |
| book 3 | 796 g | Safe | slides up to 11 cm; 7/8 sides blocked | front | 4 N |
| book 5 | 796 g | Safe | slides up to 11 cm; jams against something from 2/8 sides; 5/8 sides blocked | front | 8.4 N |
| football | 430 g | Safe | rolls up to 26 cm; jams against something from 1/8 sides; 4/8 sides blocked | left | 42.5 N |

## Limits

- Shapes are simple boxes, cylinders and spheres from one photo; the hidden back of each object is guessed.
- Mass and friction come from a class table, not from the photo, so "too heavy" depends on those guesses.
- The fingertip is position-controlled with a force cut-off; a real robot's force control is smoother.
- Furniture is fixed in place. Only the fingertip touches things in the physics; the arm is only checked for free space (35 cm, straight back from the fingertip).
