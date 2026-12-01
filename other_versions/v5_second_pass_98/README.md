# v5: second pass with a 98% gate

The best version trained again, more carefully, to push every stage to 98%.

## Setup

- **Same as the best version:** grip, pose and physics.
- **Starting point:** each stage starts from the best version's policy for that stage.
- **Training settings:**
  - smaller learning rate: starts at 2e-5, kept between 5e-6 and 1e-4;
  - bigger batch: 512 steps × 14 envs = 7,168 steps per update;
  - bigger checks: 112 episodes;
  - a run stops after 100 checks with no new best;
  - gate: 98%.
- **Entropy bonus:** still on (0.005).

## Runs

| Stage | Run | From | Best check | Test episodes | How it ended |
|---|---|---|---|---|---|
| 1. Hold | `s4v_hold` | best hold | 100% | 32/32 | Hit 98% on 3 checks in a row |
| 2. Open/close | `s4v_openclose` | best open/close | 96% | 30/32 | No new best in 100 checks. It drifted from 96% down to about 50% |
| 2. Open/close | `s4v_openclose_2` | `s4v_openclose` | 95% | 28/32 | Same drift, down to about 40% |
| 1. Hold | `s4v_hold_2` | `s4v_hold` | 100% | 32/32 | Went back one stage, passed again |
| 2. Open/close | **`s4v_openclose_3`** | `s4v_hold_2` | **99%** | **31/32** | Passed the 98% gate |
| 3. Pick | `s4v_pick` | best pick | 95% | **32/32** | Stopped by hand. It drifted from 95% to 70–77% |

"Best check" is the highest score. In two open/close runs, the saved model came from a slightly lower check: 94% for `s4v_openclose_2` and 98% for `s4v_openclose_3`. Training only saves a new model if it beats the last saved one by at least 2 points.

Curves: [hold](results/curves_hold.svg), [open/close](results/curves_openclose.svg), [pick](results/curves_pick.svg)

## What we learned

- **Starting from a policy that's already good and training it more can make it worse.** Two open/close runs drifted down slowly and kept going for 6 hours each. The stop rule only ends a run after 100 checks with no new best.
- **Going back a stage helped.** Open/close run 3 started from the stage 1 policy, not from the drifted one, and reached 99%.
- **The pick at its first check scored 32/32 on the test episodes**, the best of any policy. Its own checks fell after that.
- **The entropy bonus keeps pushing the policy to be more random.** We think that's part of the drift.

## What we changed next and why

We stopped this pass during its pick stage. We wanted the pick to hold up when things go wrong: pushes, a cube that isn't where it should be, different friction. So v6 trains only the pick, starting from the best pick policy, with all of that turned on and the entropy bonus off.
