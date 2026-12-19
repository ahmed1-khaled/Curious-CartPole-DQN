"""Create an animated GIF of a random or trained CartPole policy."""

from __future__ import annotations

import math
import os
from pathlib import Path

from PIL import Image, ImageDraw

from .checkpoints import load_model
from .environment import make_env


def record_demo(
    model_path: str | Path | None = None,
    seed: int = 2000,
    output: str | Path = "results/videos/trained_agent.gif",
) -> tuple[Path, int]:
    """Record the actual state trajectory to an animated GIF."""
    env = make_env()
    state, _ = env.reset(seed=seed)
    env.action_space.seed(seed)
    model = load_model(model_path)[0] if model_path is not None else None
    frames: list[Image.Image] = []
    step = 0
    done = False
    policy_name = "DQN" if model is not None else "Random agent"
    backend = os.getenv("CARTPOLE_BACKEND", "gymnasium")

    def draw_frame(current_state, current_step: int) -> Image.Image:
        position, _, angle, _ = current_state
        cart_x = 260 + float(position) * 86
        cart_y = 150
        frame = Image.new("RGB", (520, 230), "#f3f6fa")
        draw = ImageDraw.Draw(frame)
        draw.text((14, 12), f"{policy_name} | {backend} | step {current_step}", fill="#172c44")
        draw.line((40, 184, 480, 184), fill="#8294a5", width=2)
        for marker_x in (53, 467):
            draw.line((marker_x, 85, marker_x, 190), fill="#c0c9d2", width=1)
        pole_x = cart_x + 110 * math.sin(float(angle))
        pole_y = cart_y - 110 * math.cos(float(angle))
        draw.line((cart_x, cart_y, pole_x, pole_y), fill="#ae7948", width=8)
        draw.rounded_rectangle(
            (cart_x - 34, cart_y - 4, cart_x + 34, cart_y + 23),
            radius=4,
            fill="#244864",
        )
        for offset in (-22, 22):
            draw.ellipse(
                (cart_x + offset - 7, cart_y + 18, cart_x + offset + 7, cart_y + 32),
                fill="#172c44",
            )
        draw.text(
            (14, 207),
            "Trajectory rendered from observed environment states",
            fill="#465d73",
        )
        return frame

    try:
        frames.append(draw_frame(state, step))
        while not done:
            action = model.act(state, 0.0) if model is not None else env.action_space.sample()
            state, _, terminated, truncated, _ = env.step(action)
            step += 1
            done = terminated or truncated
            if step % 2 == 0 or done:
                frames.append(draw_frame(state, step))
    finally:
        env.close()

    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        destination,
        save_all=True,
        append_images=frames[1:],
        duration=40,
        loop=0,
        optimize=True,
    )
    return destination, step
