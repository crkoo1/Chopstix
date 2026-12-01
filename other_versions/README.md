# Other versions

Every version we trained before and after the best one, in order. Each folder has the same layout as [best_version/](../best_version/):

- `recipe.json` to train it again with `python -m chopstix.tools.chain`
- `configs/` with the exact settings of every run
- `models/` with the best policies, where they're worth keeping
- `logs/` with the score of every training check, one CSV per run (the graphs use these)
- `results/` with training graphs and `runs.json` (all the numbers)
- a README that ends with what we changed next and why

| Version | Hand and grip | Best pick (test episodes) | Why we moved on |
|---|---|---|---|
| [v1](v1_original_grip/) | Makis' grip, palm down, sticks at the grip's angle, 30 mm cube | 31/32 | We wanted the sticks pointing down more, and a smaller cube |
| [v2](v2_sticks_15_down/) | Same grip, sticks 15° down, then a 25 mm cube | 26/32 | The grip didn't look like a person holding chopsticks |
| [v3](v3_back_of_hand_up/) | New human-style grip, back of the hand up | 0/32 | The tips closed up and down, so they never pinched the cube |
| [v4](v4_sideways_soft_contacts/) | Hand turned so the tips close sideways | hold stuck at 80% | The sticks crept under shaking (contacts too soft) |
| [best](../best_version/) | v4 with stiffer contacts and a wider finger range | 30/32 | — |
| [v5](v5_second_pass_98/) | Best version trained again with a 98% gate | 32/32, but its checks drifted | Wanted it to hold up under disturbances too |
| [v6](v6_robust_pick/) | Pick under pushes, shifted cubes and random physics | 24/32 on the hard test | Stalled at about 70% on its checks |

"Best check" in these notes means the training check: deterministic episodes on fixed seeds, 28 to 112 per check depending on the version. "Test episodes" means 32 fresh episodes on seeds 0 to 31, the same for every policy (`chopstix.tools.evaluate`). The two can differ a bit.
