# v6: robust pick

The pick stage trained under disturbances, to get the policy into near-failure states and teach it to recover.

## Setup

- **Same grip, pose and physics as the best version.** Only the pick is trained, starting from the best pick policy (98%).
- **Disturbances, all on at once:**
  - pushes of 0.05 N on the sticks during the whole pick;
  - shoves of 0.1 N on the cube at random moments of the lift and carry;
  - the cube starting up to ±2 cm off its spot and turned up to ±0.4 rad;
  - finger joint noise of ±0.04 rad at the start;
  - each parallel env drawing its own physics once: stick and cube friction 0.6–1.4×, cube mass 0.5–2×, cube size ±12%;
  - restarts from failures: when a held cube starts sliding, the env saves the state from 0.25 s before. 20% of training episodes start from one of those saved states. Checks never use them.
- **Training settings:**
  - entropy bonus off;
  - learning rate from 2e-5, kept between 5e-6 and 1e-4;
  - 512 steps × 14 envs per update;
  - 112-episode checks;
  - gate 90%, up to 4 runs.

All of these are env settings, so they work in any recipe:

| Disturbance | Env setting |
|---|---|
| Stick pushes | `pick_push` |
| Cube shoves | `pick_object_push` |
| Cube start position and turn | `pick_object_noise`, `pick_object_yaw_noise` |
| Finger joint noise | `hold_joint_noise` |
| Random physics per env | `domain_rand` |
| Restarts from failures | `pick_restart_prob` |

## Before training

We tested the best pick policy under each disturbance alone (32 episodes, 30/32 with none):

| Disturbance | Success |
|---|---|
| Stick pushes 0.05 / 0.1 N | 29/32, 29/32 |
| Cube shoves 0.05 / 0.1 / 0.15 N | 29/32, 30/32, 30/32 |
| Random friction, mass and size | 28/32 |
| Cube up to ±2 cm off, ±0.4 rad, joint noise 0.04 | 18/32 |
| Everything at once | 17–19/32 |

Pushes and random physics barely matter. Moving the cube's start is what breaks it.

## Runs

| Run | From | Best check | Last checks | Test episodes (hard test) | Time |
|---|---|---|---|---|---|
| `s4r_pick` | best pick | 59% | about 46% | 19/32 | 12 h |
| **`s4r_pick_2`** | `s4r_pick` | **72%** | about 57% | **24/32** | 19 h |
| `s4r_pick_3` | `s4r_pick_2` | 68% | about 46% | 24/32 | 7.5 h |
| `s4r_pick_4` | `s4r_pick_2` | 64% | about 41% | 16/32 | 5.9 h (crashed) |

"Last checks" is the average of the last 10 checks. `s4r_pick_4` didn't finish. It crashed at 6.77M steps when a connection to a training process closed. We don't know why yet.

The test episodes use one fixed set of disturbances (physics seed 0). The grip alone gets 11/32 on it.

Curves: [pick](results/curves_pick.svg)

## What we learned

- **It got better, but not to 90%.** The best robust policy went from 17–19/32 to 24/32 on the hard test. And it rarely knocks the cube away now: 2 knocked off instead of 12 for the grip alone. Most of its failures are cubes put down short of the target.
- **The runs follow a similar pattern.** Each run drops (to 16–22% in the first three, and 37% in `s4r_pick_4`), then partly recovers. The last checks averaged 41–57%. Retrying from the best never broke through 72%.
- **Turning off the entropy bonus didn't stop the drift.** The learning rate still climbs to its cap, and the disturbances make every update noisy.

## What we'd change next and why

- **A curriculum.** Start with small pushes and ±1 cm cube shifts, and make them harder each time it passes 90%. Jumping straight to the hardest setting is probably why it stalls.
- **An early stop for drift.** End a run when its checks stay far below its best, instead of waiting 100 checks.
- **A lower learning-rate cap** (around 3e-5) for runs that start from a policy that's already good.
