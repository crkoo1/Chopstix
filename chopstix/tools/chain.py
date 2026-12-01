"""Train a version stage by stage from its recipe (a JSON file in the version's folder).

A recipe lists stages in order (here: hold -> open/close -> pick). Each stage is one PPO run (chopstix.train) that
starts from the best policy of the stage before it (or from a saved actor, or from scratch). A stage only hands over
once its best check reaches its gate; below it, the stage runs again from its own best with a new seed, up to
max_runs times, and the chain stops there if it still misses.

    python -m chopstix.tools.chain best_version/recipe.json             # run every stage
    python -m chopstix.tools.chain best_version/recipe.json --only pick # one stage (its "from" must already exist)
    python -m chopstix.tools.chain best_version/recipe.json --dry-run   # print the train commands only

Runs go to runs/train/<recipe name>_<stage>[_<n>]. Recipe fields per stage: name, env (ChopsticksEnvCfg overrides), ppo (PPOCfg overrides), eval {every, rounds,
plateau, target}, gate, total_steps, max_runs, and from: "previous", null (scratch) or a path to an actor .pt.
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from chopstix.tools.common import ROOT


def as_args(d: dict) -> list[str]:
    return [f"{k}={v if isinstance(v, str) else json.dumps(v)}" for k, v in d.items()]


def best_check(run_dir: Path) -> float:
    log = run_dir / "train_log.txt"
    found = re.findall(r"eval it\s+\d+: success ([0-9.]+)", log.read_text(encoding="utf-8")) if log.exists() else []
    return max(map(float, found), default=0.0)


def train_cmd(recipe: dict, stage: dict, run_dir: Path, pretrained: str | None, seed: int) -> list[str]:
    ev = stage.get("eval", {})
    cmd = [sys.executable, "-m", "chopstix.train", "--run-dir", str(run_dir), "--num-envs", str(recipe.get("num_envs", 14)),
           "--device", "cpu", "--seed", str(seed), "--total-steps", str(int(stage.get("total_steps", 30e6))),
           "--eval-every", str(ev.get("every", 12)), "--eval-rounds", str(ev.get("rounds", 4)),
           "--eval-plateau-patience", str(ev.get("plateau", 60)), "--eval-target-success", str(ev.get("target", 0.95)),
           "--checkpoint-every", "25", "--policy", *as_args(recipe.get("policy", {"init_log_std": -2.5})),
           "--ppo", *as_args(stage.get("ppo", {})), "--env", *as_args(stage["env"])]  # fmt: skip
    return cmd + (["--pretrained", pretrained] if pretrained else [])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("recipe", type=Path)
    p.add_argument("--only", help="run just this stage")
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "train", help="where the run folders go")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--steps", type=float, help="quick test: this many env steps per stage instead of the recipe's")
    p.add_argument("--num-envs", type=int, help="quick test: fewer parallel envs")
    args = p.parse_args()
    recipe = json.loads(args.recipe.read_text(encoding="utf-8"))
    if args.num_envs:
        recipe["num_envs"] = args.num_envs
    prev_best = None  # actor of the previous stage's best run
    for stage in recipe["stages"]:
        if args.steps:
            stage = {**stage, "total_steps": args.steps}
        name, src = stage["name"], stage.get("from", "previous")
        if args.only and name != args.only:
            prev_best = args.out / f"{recipe['name']}_{name}" / "actor_best.pt"
            continue
        start = prev_best if src == "previous" else (ROOT / src if src else None)
        best, best_dir = -1.0, None
        for run in range(1, stage.get("max_runs", 1) + 1):
            run_dir = args.out / (f"{recipe['name']}_{name}" + (f"_{run}" if run > 1 else ""))
            pre = str(start) if run == 1 else str(best_dir / "actor_best.pt")
            cmd = train_cmd(recipe, stage, run_dir, pre if (run > 1 or start) else None, seed=run - 1)
            print(f"[{name} run {run}] " + " ".join(cmd[1:]), flush=True)
            if args.dry_run:
                best, best_dir = 1.0, run_dir
                break
            subprocess.run(cmd, cwd=ROOT, check=True)
            b = best_check(run_dir)
            print(f"[{name} run {run}] best check {b:.1%} (gate {stage.get('gate', 0):.0%})", flush=True)
            if b > best:
                best, best_dir = b, run_dir
            if best >= stage.get("gate", 0):
                break
        if best < stage.get("gate", 0):
            print(f"[{name}] missed its gate after {stage.get('max_runs', 1)} runs (best {best:.1%}); stopping here.")
            return
        prev_best = best_dir / "actor_best.pt"
    print("done")


if __name__ == "__main__":
    main()
