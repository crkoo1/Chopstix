"""Record episodes as a GIF and/or MP4: one clip per stage, played back to back, with a title on each.

    python -m chopstix.tools.video best_version/recipe.json --stages pick --actors best_version/models/pick.pt \
        --gif best_version/results/pick.gif
    python -m chopstix.tools.video best_version/recipe.json --stages hold openclose pick \
        --actors best_version/models/hold.pt best_version/models/openclose.pt best_version/models/pick.pt \
        --mp4 best_version/results/all_stages.mp4

The MP4 needs imageio and imageio-ffmpeg (pip install imageio imageio-ffmpeg); the GIF only needs Pillow.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from chopstix.tools.evaluate import env_from, load_actor

TITLES = {"hold": "Stage 1 · hold under pushes and wobble", "openclose": "Stage 2 · open and close on command",
          "pick": "Stage 3 · pick the cube and place it at B"}  # fmt: skip


def record(env_cfg: dict, actor: str | None, seed: int, title: str, size=(450, 800)) -> list[np.ndarray]:
    import mujoco
    import torch

    from chopstix.envs.chopsticks_env import make_env

    env = make_env(env_cfg)
    model = load_actor(actor)
    obs, _ = env.reset(seed=seed)
    r = mujoco.Renderer(env.sim.model, *size)
    cam = mujoco.MjvCamera()
    look = None
    try:
        font = ImageFont.truetype("arial.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    frames = []
    for _ in range(env.cfg.steps_per_episode):
        p, R = env.sim.palm_pose()
        target = p + R[:, 2] * 0.07
        if env.cfg.stage == "pick":
            target = (p + env.sim.object_pose()[0]) / 2  # between the hand and the cube
        look = target if look is None else 0.9 * look + 0.1 * target  # smooth camera follow
        cam.lookat[:] = look
        cam.distance, cam.azimuth, cam.elevation = (0.42, 145, -22) if env.cfg.stage == "pick" else (0.34, 200, -20)
        r.update_scene(env.sim.data, cam)
        img = Image.fromarray(r.render())
        ImageDraw.Draw(img).text((14, 10), title, fill=(255, 255, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
        frames.append(np.asarray(img))
        if model is None:
            action = np.zeros(env.action_space.shape)
        else:
            with torch.no_grad():
                action = model.act(torch.as_tensor(obs[None], dtype=torch.float32), deterministic=True)[0][0].numpy()
        obs, _, term, trunc, info = env.step(action)
        if term or trunc:
            break
    r.close()
    return frames


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config", type=Path, help="a recipe.json")
    p.add_argument("--stages", nargs="+", required=True)
    p.add_argument("--actors", nargs="+", required=True, help="one actor .pt per stage ('none' = the grip alone)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gif", type=Path)
    p.add_argument("--mp4", type=Path)
    args = p.parse_args()
    frames = []
    for stage, actor in zip(args.stages, args.actors):
        frames += record(env_from(args.config, stage), None if actor == "none" else actor, args.seed, TITLES.get(stage, stage))
    fps = 20  # one frame per control step
    if args.mp4:
        import imageio.v2 as imageio

        args.mp4.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimwrite(args.mp4, frames, fps=fps, codec="libx264", quality=7, macro_block_size=1)
        print("wrote", args.mp4)
    if args.gif:  # half the frames, smaller, so it stays a few MB
        args.gif.parent.mkdir(parents=True, exist_ok=True)
        small = [Image.fromarray(f).resize((480, 270), Image.LANCZOS) for f in frames[::2]]
        small[0].save(args.gif, save_all=True, append_images=small[1:], duration=int(2000 / fps), loop=0, optimize=True)
        print("wrote", args.gif)


if __name__ == "__main__":
    main()
