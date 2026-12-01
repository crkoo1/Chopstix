# Best version: human-style grip, sticks closing sideways

This is the version that works best. The hand holds the sticks like a person does. Then it learns three skills in a row. Its highest check was 98% or better on each one.

![Pick and place](results/pick.gif)

Full video of all three stages: [results/all_stages.mp4](results/all_stages.mp4)

## Setup

**Grip** (`hg_1s125` closed, `hg_1s125_open` open):
- The thumb pad, index and middle fingers hold the upper stick. The thumb base, index base and ring finger hold the lower stick.
- We designed it with `chopstix/tools/human_grip.py`, then settled it again under the stiffer contacts below.
- The open grip spreads the tips about 77 mm.

**Hand pose:**
- The back of the hand faces up and the sticks point 20° down.
- The hand is turned so the tips open and close sideways (left and right, not up and down).
- In the env settings: `pick_hand_flip`, `pick_stick_pitch: 20`, `pick_level_open`.

**Physics:**
- MuJoCo, 5 ms steps, control at 20 Hz.
- Finger motors lag 0.15 s, like a real tendon hand.
- Finger-stick contacts are stiffer than MuJoCo's default (`solref` 0.0125 instead of 0.02).

**Task:** a 25 mm cube that weighs 5 g. The palm follows a script that takes 10.5 s:

| settle | come down | close | lift 6 cm | carry 10 cm | lower | let go | move away |
|---|---|---|---|---|---|---|---|
| 0.5 s | 1.5 s | 1.5 s | 1.5 s | 2.0 s | 1.0 s | 1.5 s | 1.0 s |

**What the policy controls:** small corrections, up to ±0.2 rad, on all 22 finger joints at each step. The wrist and arm are scripted, so the policy never moves them.

## The three stages

| Stage | What it trains | Disturbances | How it passes |
|---|---|---|---|
| 1. Hold | Keep both sticks in place, palm 30 cm up, for 10 s | 0.1 N pushes on the sticks, 5° wobble, 10 m/s² shaking | Sticks end within 1 cm and 10° of the grip |
| 2. Open/close | Follow open and close commands at random times | 0.02 N pushes | Tip gap close to the commanded one, sticks still in place |
| 3. Pick | The full pick and place above | Cube placed up to ±5 mm off and turned up to ±0.1 rad | Cube lifted 4 cm, put down within 2 cm of the target, sticks still in the hand |

Each stage starts from the best policy of the stage before it. Stage 1 starts from scratch.

## Results

| Stage | Run | Highest check | Test episodes | Training | How it ended |
|---|---|---|---|---|---|
| 1. Hold | `s4u_hold` | 100% (56 episodes) | 32/32 | 0.1M steps, 5 min | Hit 95% on 3 checks in a row |
| 2. Open/close | `s4u_openclose` | 98% | 31/32 | 2.4M steps, 1.5 h | Hit 95% on 3 checks in a row |
| 3. Pick | `s4u_pick` | 98% | 30/32 | 6.5M steps, 5.8 h | Hit 95% on 3 checks in a row |

Both failed test episodes put the cube down short of the target. It never dropped the cube or lost a stick.

### Training graphs

During training, we stop every 12 updates and test the policy on 56 episodes. That's one check.

- **Light dot:** the score from one check. It moves around a lot, so don't read too much into one dot.
- **Line:** the average of the last 5 checks. This shows the trend. Hold only had 3 checks, so it has no line.
- **Dark dot:** the check the saved model came from.
- **Dashed line:** the 90% score a stage needs before we move on to the next one.

The open/close table says 98%, but its dark dot says 96%. Here's why: training only saves a new model if it beats the last saved one by at least 2 points. The 98% check was 1.8 points higher, so it wasn't saved. The 31/32 test score is from the saved model.

![hold](results/curves_hold.svg)
![open and close](results/curves_openclose.svg)
![pick](results/curves_pick.svg)

## Training settings

The same for all three stages:

| Setting | Value |
|---|---|
| Algorithm | PPO, our own (`chopstix/rl/ppo.py`) |
| Parallel envs | 14, one per CPU core |
| Batch per update | 256 steps × 14 envs = 3,584 steps |
| Epochs × minibatches | 2 × 4 |
| Learning rate | starts at 5e-5. It adapts to keep the KL at 0.02, but only between 1e-5 and 3e-4 |
| Clip, gamma, GAE lambda | 0.2, 0.99, 0.95 |
| Entropy bonus | 0.005 (fingers only) |
| Starting noise on actions | std = e^-2.5 ≈ 0.08 |
| Finger range | ±0.2 rad around the grip |
| Checks | 56 episodes (4 per env) every 12 updates, fixed seeds |
| Stop rule | 95% on 3 checks in a row, or 60 checks with no new best |
| Gate to the next stage | best check of 90% or more, else retry from its own best (up to 4 runs) |
| Critic warm-up | only the critic trains for the first 20 updates of stages 2 and 3, because only the actor gets carried over |

All of this is in [recipe.json](recipe.json). The exact settings of each run are in [configs/](configs/).

## Why we did it this way

- **Three stages instead of one.** Learning the pick from scratch went nowhere (see v4). Holding comes first because nothing else works if the sticks slip.
- **The hand pose was picked by us, not learned.** In v3 the tips closed up and down and the policy never found the cube. We turned the hand so the tips close sideways, like you'd pinch something on a table.
- **Stiffer contacts.** With the default, the sticks crept 9 to 13 mm through the fingers whenever the hand shook. Stage 1 sat at 80% for hours (v4). The stiffer setting stopped the creep.
- **Learning rate capped at 3e-4.** Without a cap it climbed to 1e-2 within 15 updates and the first sideways run fell apart (v4). We tried 1e-4 and 3e-4 as caps, and 3e-4 is what this version trained with.
- **Bigger batches, fewer epochs.** We doubled the batch to 3,584 steps and dropped to 2 epochs, so each update sees more data and reuses it less. It trained fine, so we kept it.
- **Finger range ±0.2 rad.** ±0.1 rad wasn't enough for the policy to stop a slip.
- **A gate between stages.** A weak hold policy makes a weak pick policy, so a stage only hands over once it passes 90%.

## Files

```
recipe.json          the three stages and every setting (re-run with chopstix.tools.chain)
configs/             the exact config of each training run
logs/                the score of every training check, one CSV per run (the graphs use these)
models/              hold.pt, openclose.pt, pick.pt (saved policy of each stage)
results/             training graphs, runs.json (all numbers), pick.gif, all_stages.mp4
```

## Run it

```bash
python -m chopstix.tools.evaluate best_version/recipe.json --stage pick --actor best_version/models/pick.pt
python -m chopstix.tools.video best_version/recipe.json --stages hold openclose pick \
    --actors best_version/models/hold.pt best_version/models/openclose.pt best_version/models/pick.pt --mp4 out.mp4
python -m chopstix.tools.graphs best_version                 # redraw the training graphs
python -m chopstix.tools.chain best_version/recipe.json      # train it again from scratch
```
