# v2: sticks 15° down, then a smaller cube

Same grip and same stages 1 and 2 as [v1](../v1_original_grip/). Only the pick changes.

## Setup

- **Hand pose:** tilted so the sticks point 15° below horizontal when picking.
- **Task:** first the 30 mm cube, then the 25 mm cube that every later version uses.
- **Starting point:** the pick runs start from v1's pick policy, then from each other.

## Runs

| Run | From | What's different | Best check | Test episodes |
|---|---|---|---|---|
| `s3_pick15` | v1's `s3_pick` | Sticks 15° down, 30 mm cube | 100% | 29/32 |
| `s3_pick_hard` | `s3_pick15` | Cube placed up to ±1.5 cm off | 54% | 21/32 |
| `s3_pick25` | `s3_pick15` | 25 mm cube | 71% | 20/32 |
| `s3_pick25r` | `s3_pick25` | Finger range ±0.2 rad | 57% | 14/32 |
| **`s3_pick25b`** | `s3_pick25` | 25 mm cube, trained longer with 56-episode checks | **88%** | **26/32** |
| `s3_pick25s` | `s3_pick25b` | Sticks must end within 15 mm of the grip | 88% | 18/32 |

Curves: [pick](results/curves_pick.svg)

## What we learned

- Tilting the sticks was easy: 100% on the 30 mm cube within an hour.
- The 25 mm cube was much harder. It took the longest run (4.6 h) to reach 88%.
- Moving the cube around (`s3_pick_hard`) hurt a lot, which came back in v6.
- Asking the sticks to stay put after letting go (`s3_pick25s`) made the policy worse at placing the cube.

## What we changed next and why

We didn't like how the hand held the sticks. It didn't look like a person holding chopsticks. So we designed a new, human-style grip with `chopstix/tools/human_grip.py`:

- **Upper stick:** thumb pad, index and middle fingers.
- **Lower stick:** thumb base, index base and ring finger.

We tried it with the hand turned over (v3).
