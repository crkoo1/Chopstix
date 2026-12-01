# Chopstix

A simulated robot hand that uses chopsticks to pick up a small cube and put it down somewhere else. It runs in MuJoCo, a physics simulator. The fingers learn with PPO, a type of reinforcement learning (RL). The best version worked in 30 of 32 test episodes.

![The hand picks up a 25 mm cube and puts it down 10 cm away](best_version/results/pick.gif)

For the full results, see [findings.md](findings.md).

**Team Contributions**

This project uses code from a private repo by [makislam](https://github.com/makislam). [JonZ21](https://github.com/JonZ21) helped develop this code.

**3 Things We Learnt**

1. **Choose the hand pose yourself.** RL doesn't know there's an arm, so it can put the hand in weird positions.
2. **Check the physics first.** Soft contacts made the sticks slide. More training didn't fix it, but stiffer contacts did.
3. **Limit the learning rate.** This controls how big each training update is. In one run, it got too high within 15 updates.

**3 Things to Improve Next Time**

1. Add an arm and wrist, and make the joint limits closer to a real hand's, or simply add more constraints on how the arm can move
2. Stop training early when the score stays well below its best to improve CPU usage
3. Start with small pushes and cube shifts, then slowly make them harder.

**How to Run**

You need [Git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/).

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

**Train**

```bash
# Train all 3 stages (about 8 hours on 14 CPU cores)
python -m chopstix.tools.chain best_version/recipe.json

# Or do a quick test to check that training runs
python -m chopstix.tools.chain best_version/recipe.json --steps 2000 --num-envs 2 --out runs/test
```

**Watch the Best Policy**

A policy is the trained model that moves the fingers.

```bash
# Save a GIF of the pick, then open pick.gif
python -m chopstix.tools.video best_version/recipe.json --stages pick --actors best_version/models/pick.pt --gif pick.gif

# Run the 32 test episodes
python -m chopstix.tools.evaluate best_version/recipe.json --stage pick --actor best_version/models/pick.pt
```

**Make Your Own Grip**
```bash
python -m chopstix.tools.human_grip design --restarts 8    # design the grip
python -m chopstix.tools.human_grip physics                # test it with real contacts
python -m chopstix.tools.human_grip opening                # find how it opens, then save it
python -m chopstix.tools.cycle_test --open hg_1_open74mm   # test it; use the name of your new open grip
```
