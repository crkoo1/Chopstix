# v1: original grip

The first working version, built straight on Makis' setup.

## Setup

- **Grips:**
  - Stage 1 uses `closed_v5_mj3`, the closed grip from the grip lab.
  - Stages 2 and 3 use the open/close pair `closed_v5_mj3_open68mm_g_makis240` → `closed_v5_mj3_sq35_makis240`. The opening follows Makis' motion, and the closed grip squeezes a little past touching.
- **Hand pose:** palm facing the table. Stages 1 and 2 hold the hand the way the grip was made. The pick keeps the sticks at the grip's own angle.
- **Task:** a 30 mm cube, picked up and put down 10 cm away.
- **Finger range:** ±0.1 rad around the grip.

## Runs

| Stage | Run | From | Best check | Test episodes | How it ended |
|---|---|---|---|---|---|
| 1. Hold | `s1_hold` | scratch | 96% | 28/32 | Hit 90% on 3 checks in a row |
| 1. Hold | `s1_hold95` | `s1_hold` | 96% | 27/32 | No new best in 30 checks |
| 2. Open/close | `s2_openclose` | `s1_hold` | 86% | 20/32 | Stopped by hand |
| 2. Open/close | `s2_openclose_v2` | `s2_openclose` | 86% | 21/32 | No new best in 30 checks |
| 2. Open/close | `s2_openclose_b` | `s1_hold95` | 57% | 11/32 | No new best in 30 checks |
| 3. Pick | `s3_pick` | `s2_openclose_v2` | 96% | 31/32 | Hit 90% on 3 checks in a row |

Curves: [hold](results/curves_hold.svg), [open/close](results/curves_openclose.svg), [pick](results/curves_pick.svg)

## Settings

- **First runs** (`s1_hold`, `s2_openclose`) used the PPO defaults:
  - learning rate 3e-4, KL target 0.01;
  - 64 steps × 14 envs per update, 5 epochs;
  - no entropy bonus;
  - checks of 28 episodes every 25 updates.
- **Later runs** used:
  - learning rate 1e-4, KL target 0.02;
  - 128 steps × 14 envs, 3 epochs;
  - entropy bonus 0.005;
  - checks every 12 updates;
  - 20 critic-only updates first, because only the actor carries over.

## What we learned

- Stage by stage works. The pick reached 96% because it started from a policy that already held the sticks and could open and close them.
- Open/close was the weak stage, stuck at 86%. Retraining it from the 96% hold policy made it worse (57%), not better.
- The old settings let the learning rate drop to its floor (1e-5) and stay there. That's why the later runs use a higher KL target.

## What we changed next and why

The sticks came in at a shallow angle. We wanted them pointing down more, the way people hold chopsticks over a plate, and we wanted a smaller cube. So in v2 we tilted the hand so the sticks point 15° down, then moved to a 25 mm cube.
