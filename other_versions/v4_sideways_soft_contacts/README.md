# v4: tips closing sideways, default contacts

The pose that the best version uses. But here the hold stage got stuck.

## Setup

- **Grip:** `hg_1` and `hg_1_open74mm`, the same as v3. In this pose it passes 98% of open/close tests and picks 17/32 with no training.
- **Hand pose:** back of the hand up, sticks 20° down, tips closing sideways (`pick_level_open`). Stages 1 and 2 hold the palm in this same pose (`hold_palm_rot`), so what they learn carries over to the pick.
- **Physics:** MuJoCo's default finger-stick contacts (`solref` 0.02).

## Runs

| Run | What we tried | Best check | Test episodes | How it ended |
|---|---|---|---|---|
| `s4_level` | Pick from scratch, learning rate 2e-4 with no cap | 20% | 10/32 | Stopped by hand: the learning rate hit 1e-2 within 15 updates |
| `s4l_hold` | Stage 1, finger range ±0.1 rad, learning rate capped at 1e-4 | 80% | 26/32 | Stopped by hand after an hour at exactly 80% |
| `s4t_hold` | Stage 1, finger range ±0.2 rad, cap 3e-4 | 80% | 26/32 | Stopped by hand: same 80% |

Curves: [hold](results/curves_hold.svg), [pick](results/curves_pick.svg)

## What we learned

- **Skipping stages 1 and 2 didn't work.** The pick from scratch went backwards, and the uncapped learning rate made it worse.
- **The hold stage failed the same 9 to 11 episodes every time:**
  - They were the episodes with the strongest wobble (4–5°). The trained policy failed exactly the same ones as the grip alone.
  - We looked at those episodes. Both sticks crept 9–13 mm along their length toward the tips, and up to 18 mm toward the back of the hand.
- **What we ruled out:**
  - a bad starting position (only 1 mm off);
  - low friction (stick friction 2.0 changed nothing);
  - a weak squeeze: re-forming the grip with 1.5× to 3× the pinch didn't help and broke the open/close, and holding the fingers harder in any direction moved it from 47 to 49 of 56 at best.
- **Stiffer contacts fixed it.** With `solref` 0.0125 the grip alone held 56/56. The soft default let the sticks ratchet through the fingers a little on every shake.

## What we changed next and why

We kept this pose and made three changes:

- finger-stick contacts set to `solref` 0.0125;
- the grip settled again under that setting (`hg_1s125`);
- finger range ±0.2 rad and the learning rate capped at 3e-4.

Then we trained all three stages in order with a 90% gate. That's the [best version](../../best_version/).
