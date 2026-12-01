# Chopstix: Findings

This is the full write-up. For the short version, see the [README](README.md).

A simulated Shadow Hand that holds a pair of chopsticks, picks up a small cube with them and puts it down somewhere else. Everything runs in MuJoCo. The fingers are trained with reinforcement learning (PPO), one skill at a time.

![The best policy picking up a 25 mm cube and placing it 10 cm away](best_version/results/pick.gif)

## Quick Description

The hand starts with a fixed chopstick grip. A script moves the palm down, up, across and back down. The policy only moves the fingers, on top of the grip. It learns three things in order:

1. Hold the sticks while the hand gets pushed and shaken.
2. Open and close the sticks on command.
3. Pick a 25 mm cube, carry it 10 cm and let go of it on a target.

The best version gets the cube to the target in 30 of 32 test episodes.

## Problem Statement

Chopsticks are hard for a robot hand. Two thin sticks have to stay in place while the fingers push them. A small slip at the fingers turns into a big miss at the tips. And the hand needs a grip that can open and close without dropping a stick.

So the question was: can a simulated hand learn a stable chopstick grip and use it to pick things up? And what has to be true about the grip, the hand pose and the physics before learning works?

## Team Contributions

This project uses code from a private repo by [makislam](https://github.com/makislam). [JonZ21](https://github.com/JonZ21) helped develop this code.

## Key Features

- Shadow Hand model from Shadow Robot's [sr_common](https://github.com/shadow-robot/sr_common), 22 finger motors, two chopsticks and a cube in MuJoCo.
- Grips are plain JSON files (finger angles and stick poses) in `chopstix/grips/`.
- Tools to design a grip (`human_grip`) and test that it opens and closes (`cycle_test`) before any training.
- PPO that learns small finger corrections on top of the grip (`chopstix/train.py`).
- One recipe file per version, trained stage by stage. Each stage starts from the one before it and has to pass a gate (`chopstix/tools/chain.py`).
- Robustness options: pushes on the sticks, shoves on the cube, wider cube starts, random friction, mass and cube size per env, and restarts from moments just before a slip.
- Test, video and graph tools (`evaluate.py`, `video.py`, `graphs.py`).

## Simulated Results Summary

Best version: human-style grip, back of the hand up, sticks closing sideways ([best_version/](best_version/)).

| Stage | Best check | Test episodes |
|---|---|---|
| 1. Hold under pushes and shaking | 100% | 32/32 |
| 2. Open and close on command | 98% | 31/32 |
| 3. Pick and place the cube | 98% | 30/32 |

A check is a test we run during training. Test episodes are 32 separate runs after training. For open and close, the highest check was 98%, but the saved model came from a 96% check. Training only saves a new model if it beats the last saved one by at least 2 points. The 31/32 score is from the saved model.

The training graphs are in [best_version/](best_version/README.md#results).

Video of all three stages: [best_version/results/all_stages.mp4](best_version/results/all_stages.mp4)

How we got there, one version at a time:

| Version | What changed | Pick result |
|---|---|---|
| [v1](other_versions/v1_original_grip/) | Makis' grip, sticks at the grip's own angle, 30 mm cube | 31/32 |
| [v2](other_versions/v2_sticks_15_down/) | Sticks 15° down, then the smaller 25 mm cube | 26/32 |
| [v3](other_versions/v3_back_of_hand_up/) | New human-style grip, back of the hand up | 0/32 |
| [v4](other_versions/v4_sideways_soft_contacts/) | Hand turned so the tips close sideways | hold stuck at 80% |
| **[best](best_version/)** | **Stiffer finger-stick contacts, wider finger range** | **30/32** |
| [v5](other_versions/v5_second_pass_98/) | Second pass with a 98% gate | 32/32 (but its checks drifted) |
| [v6](other_versions/v6_robust_pick/) | Pick under pushes, shifted cubes and random physics | 24/32 (hard test) |

## Key Findings

- **The hand pose matters more than any training setting.** With the back of the hand up and the tips closing up and down, the policy never pinched the cube (0/32). Turning the hand so the tips close sideways fixed it. The grip alone then got 17/32 with no training at all.
- **Check the physics before blaming the policy.** In v4 the hold stage was stuck at 80% for hours. The sticks were creeping through the fingers when the hand shook, because the contacts were too soft. Stiffer contacts took it to 100% right away.
- **Training one skill at a time works.** Hold, then open and close, then pick. Each stage starts from the last one, and the pick reached 98%.
- **Pushes and random physics barely hurt a good policy. Moving the cube's start does.** The best policy dropped from 30/32 to 18/32 when the cube could start 2 cm off. Robust training got it back to 24/32, but not to 90%.
- **Starting from a policy that's already good and training more can make it worse.** Several retries drifted from 96% down to 40–60% before stopping.

## 3 Things Learnt

1. RL tends to turn the hand into unnatural positions, because it has no idea there's an arm attached. We had to pick the hand pose ourselves and keep the wrist scripted.
2. The simulator can hide the real problem. Soft contacts made the sticks slide slowly under shaking, and no amount of training fixed that. One contact setting did.
3. Watch what the learning rate is actually doing. Our adaptive learning rate climbed to its cap (1e-2) within 15 updates on one run. Once it was capped properly, training was steady.

## 3 Things to Improve Next Time

1. Constrain the hand more so it stays realistic: joint limits closer to a human hand, and a wrist and arm the policy has to work with.
2. Stop a run as soon as it drifts well below its best check. Drifting runs wasted 5 to 12 hours each before the normal stop rule kicked in.
3. Make it robust step by step. Start with small pushes and small cube shifts, then make them harder each time it passes. Going straight to the hardest version stalled at about 70%.

## How to Run

### 1. Set up

```bash
git clone --recurse-submodules https://github.com/crkoo1/Chopstix.git
cd Chopstix
uv venv --python 3.12
uv pip install -r requirements.txt
```

Then turn on the environment. Do this each time you open a new terminal:

```bash
.venv\Scripts\activate         # Windows
source .venv/bin/activate      # Mac or Linux
```

`sr_common` (the Shadow Hand model) comes in as a git submodule. Run `git submodule update --init` if you cloned without `--recurse-submodules`.

### 2. Watch and test the best policy

```bash
# Record the pick as a GIF (or --mp4 for a video file)
python -m chopstix.tools.video best_version/recipe.json --stages pick --actors best_version/models/pick.pt --gif pick.gif

# Run 32 test episodes and show how each one ended
python -m chopstix.tools.evaluate best_version/recipe.json --stage pick --actor best_version/models/pick.pt

# Same test with the grip alone, no policy
python -m chopstix.tools.evaluate best_version/recipe.json --stage pick
```

### 3. Train

```bash
# All three stages of the best version, in order (about 8 hours on 14 CPU cores)
python -m chopstix.tools.chain best_version/recipe.json

# Quick check that everything runs: tiny stages, 2 envs
python -m chopstix.tools.chain best_version/recipe.json --steps 2000 --num-envs 2 --out runs/test

# One PPO run by hand
python -m chopstix.train --run-dir runs/train/my_run --num-envs 14 --env stage=hold hold_grip=hg_1s125
```

Runs go to `runs/train/<name>/`: the training log, checkpoints and `actor_best.pt`.

### 4. Make your own grip

```bash
python -m chopstix.tools.human_grip design --restarts 8    # finger and stick layout
python -m chopstix.tools.human_grip physics                # settle it with real contacts
python -m chopstix.tools.human_grip opening                # find an opening motion, save the pair
python -m chopstix.tools.cycle_test --open hg_1_open74mm   # open/close test; use the name of your new open grip
```

### 5. Redraw the graphs

```bash
python -m chopstix.tools.graphs                # all versions
python -m chopstix.tools.graphs best_version   # just the best one
```

## Repo Layout

```
chopstix/            the code
  sim.py             MuJoCo scene: hand, sticks, cube
  envs/              the gym environment (hold and pick stages, rewards, robustness options)
  rl/                PPO and the policy network
  train.py           one PPO run
  tools/             chain (stage-by-stage training), evaluate, video, graphs, grip design and grip test
  grips/             the grips the versions use
best_version/        recipe, configs, models, training check logs, results and notes for the best version
other_versions/      v1 to v6, same layout, each ending with what we changed next and why
sr_common/           Shadow Hand model (submodule)
```
