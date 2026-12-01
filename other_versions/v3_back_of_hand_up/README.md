# v3: human-style grip, back of the hand up

The first try with the new grip.

## Setup

- **Grip** (`hg_1` closed, `hg_1_open74mm` open). We made it in three steps with `chopstix/tools/human_grip.py`:
  1. Search finger angles and stick positions so each finger touches the right stick.
  2. Settle it with real contacts in the simulator.
  3. Search an opening motion and keep the pair that passes the open/close test (`cycle_test`) in at least 90% of runs.
- **Hand pose:** turned over (back of the hand up, `pick_hand_flip`), sticks 20° down.
- **Task:** 25 mm cube. Pick only, from scratch. There was no hold or open/close stage for this pose yet.

## Runs

| Run | From | Best check | Test episodes | How it ended |
|---|---|---|---|---|
| `s4_human` | scratch | 0% | 0/32 | No new best in 60 checks |

## What we learned

- The grip itself was fine. It held the sticks and opened and closed in the pose.
- But with the back of the hand up, the tips open and close **up and down**. The upper tip ended about 8 cm above the cube, so the sticks never pinched it. Training can't fix that: there was nothing to learn from, because no episode ever got close.

## What we changed next and why

We kept the back of the hand up, but turned the hand around the sticks so the tips open and close **sideways**, like pinching something on a table (`pick_level_open`). With that, the grip alone got 17/32 with no training. That's v4.
