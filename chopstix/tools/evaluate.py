"""Test a policy: deterministic episodes on fixed seeds, success rate and how the failures happened.

    python -m chopstix.tools.evaluate best_version/recipe.json --stage pick --actor best_version/models/pick.pt
    python -m chopstix.tools.evaluate best_version/recipe.json --stage pick              # the grip alone, no policy

Pick episodes end in one of: success, not_placed (carried but not put down at B), dropped (lost before the release),
never (never pinched the cube), knocked (ended early, cube pushed away), slipped (ended early, a stick slid out).
Seeds 0..N-1 are the same every time, so two policies tested here see the same episodes.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

LIFTED = 0.005  # m: the cube counts as pinched off the table above this (while both sticks touch it)


def load_actor(path: str | None):
    if not path:
        return None
    import torch

    from chopstix.envs.chopsticks_env import ACTION_DIM, PROPRIO_DIM, TASK_DIM
    from chopstix.rl.policy import ActorCritic, PolicyCfg

    torch.set_num_threads(1)
    model = ActorCritic(PROPRIO_DIM, TASK_DIM, ACTION_DIM, PolicyCfg())
    model.load_pretrained(path)
    model.eval()
    return model


def episode(job: dict) -> dict:
    """One deterministic episode; returns its outcome."""
    import torch

    from chopstix.envs.chopsticks_env import make_env

    env = make_env(job["env"])
    model = load_actor(job["actor"])
    obs, _ = env.reset(seed=job["seed"])
    max_lift, held_at_release, info, term = 0.0, False, {}, False
    for step in range(env.cfg.steps_per_episode):
        if model is None:
            action = np.zeros(env.action_space.shape)
        else:
            with torch.no_grad():
                action = model.act(torch.as_tensor(obs[None], dtype=torch.float32), deterministic=True)[0][0].numpy()
        obs, _, term, trunc, info = env.step(action)
        if env.cfg.stage == "pick":
            if info["both_touch"]:
                max_lift = max(max_lift, info["object_lift"])
            if step == sum(env._pick_steps[:6]) - 1:
                held_at_release = bool(info["both_touch"])
        if term or trunc:
            break
    ok = bool(info.get("is_success"))
    if env.cfg.stage != "pick":
        return {"seed": job["seed"], "outcome": "success" if ok else ("ended_early" if term else "failed")}
    if ok:
        outcome = "success"
    elif term:
        outcome = "slipped" if max(info["upper_drift"], info["lower_drift"]) > env.cfg.pick_max_drift else "knocked"
    elif max_lift <= LIFTED:
        outcome = "never"
    elif not held_at_release:
        outcome = "dropped"
    else:
        outcome = "not_placed"
    return {"seed": job["seed"], "outcome": outcome}


def env_from(path: Path, stage: str | None) -> dict:
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if "stages" in cfg:  # a recipe
        env = next(s["env"] for s in cfg["stages"] if stage in (None, s["name"]) or s["name"].endswith(f"_{stage}"))
    else:  # a run's config.json
        env = cfg["env"]
    if env.get("domain_rand") and env.get("domain_rand_seed", -1) < 0:
        env = {**env, "domain_rand_seed": 0}  # one fixed randomized world, so results are comparable
    return env


def evaluate(env: dict, actor: str | None, episodes: int = 32, workers: int = 8) -> dict:
    with ProcessPoolExecutor(workers) as ex:
        eps = list(ex.map(episode, [{"env": env, "actor": actor, "seed": s} for s in range(episodes)]))
    counts = {}
    for e in eps:
        counts[e["outcome"]] = counts.get(e["outcome"], 0) + 1
    return {"episodes": episodes, "success": counts.get("success", 0), "outcomes": counts}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config", type=Path, help="a recipe.json (with --stage) or a run's config.json")
    p.add_argument("--stage", help="stage name in the recipe (e.g. pick)")
    p.add_argument("--actor", help="actor .pt; leave out to test the grip alone")
    p.add_argument("--episodes", type=int, default=32)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    r = evaluate(env_from(args.config, args.stage), args.actor, args.episodes, args.workers)
    print(f"success {r['success']}/{r['episodes']}  outcomes {r['outcomes']}")


if __name__ == "__main__":
    main()
