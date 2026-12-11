#!/usr/bin/env python3
"""Render the two actual shelf-drop runs with a measured contact close-up."""

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scene_reduce import BoxGapCheck, box_gap_reader


WIDTH, HEIGHT, FPS = 1600, 900, 30
PANEL_WIDTH, VIEW_HEIGHT, VIEW_TOP = 740, 356, 132
STEPS, DT, LIMIT = 500, 0.001, 0.015
PAPER, WHITE, INK, MUTED = "#f4f4ef", "#ffffff", "#262e2b", "#53615d"
BLUE, RED, RUST = "#405a60", "#a52e1b", "#bd5b33"
BG_RGB = (234, 237, 233)
PANEL_X = (48, 812)


@dataclass
class Replay:
    model: mujoco.MjModel
    qpos: np.ndarray
    gap: np.ndarray
    half_width: float
    half_height: float
    shelf_height: float


def record(path: Path) -> Replay:
    model = mujoco.MjModel.from_xml_path(str(path))
    if model.opt.timestep != DT:
        raise ValueError(f"{path} must use a 1 ms timestep")
    sample_gap = box_gap_reader(model, BoxGapCheck("probe_geom", "shelf", LIMIT, STEPS, 1))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    box_size = model.geom("probe_geom").size
    shelf_size = model.geom("shelf").size
    qpos = [data.qpos.copy()]
    gaps = [sample_gap(data)]
    for _ in range(STEPS):
        mujoco.mj_step(model, data)
        mujoco.mj_kinematics(model, data)
        qpos.append(data.qpos.copy())
        gaps.append(sample_gap(data))
    if data.warning.number.any():
        raise ValueError(f"{path} produced a simulation warning")
    return Replay(model, np.array(qpos), np.array(gaps), box_size[0], box_size[2], 2 * shelf_size[2])


def draw_closeup(frame, x, replay, step, first_overlap, first_failure, font, bold, mono):
    gap = replay.gap[step]
    bottom_y = 676 - gap * 640
    surface_y = 676
    limit_y = surface_y + LIMIT * 640
    shelf_left, shelf_right = x + 24, x + 468
    center_x = x + 244
    half_width = replay.half_width * 640
    draw = ImageDraw.Draw(frame)
    draw.text((shelf_left, 521), "Contact close-up", font=bold, fill=INK, anchor="lm")

    draw.rectangle(
        (shelf_left, surface_y, shelf_right, surface_y + replay.shelf_height * 640),
        fill="#e1e8e5",
    )
    draw.rectangle(
        (center_x - half_width, max(550, bottom_y - 2 * replay.half_height * 640), center_x + half_width, bottom_y),
        fill="#f5d4c4",
    )
    draw.line((center_x - half_width, bottom_y, center_x + half_width, bottom_y), fill=RUST, width=3)
    if gap < 0:
        draw.rectangle(
            (center_x - half_width, surface_y, center_x + half_width, bottom_y),
            fill="#f6ae91" if gap < -LIMIT else "#edbfac",
        )
    draw.line((shelf_left, surface_y, shelf_right, surface_y), fill=BLUE, width=2)
    for start in range(shelf_left, shelf_right, 16):
        draw.line((start, limit_y, min(start + 9, shelf_right), limit_y), fill=RED, width=2)
    draw.text((shelf_right + 16, surface_y - 3), "Shelf surface", font=font, fill=BLUE, anchor="lb")
    draw.text((shelf_right + 16, limit_y + 4), "15 mm limit", font=font, fill=RED, anchor="lt")

    draw.text(
        (shelf_left, 792), f"{'Gap' if gap >= 0 else 'Penetration'}  {abs(gap) * 1000:.1f} mm",
        font=mono, fill=RED if gap < -LIMIT else INK, anchor="lm",
    )
    if step >= first_failure:
        status = f"Limit exceeded at {first_failure * DT:.3f} s"
    elif step >= first_overlap:
        status = f"First overlap at {first_overlap * DT:.3f} s"
    else:
        status = "Clear of shelf"
    draw.text(
        (x + PANEL_WIDTH - 24, 792), status,
        font=bold, fill=RED if step >= first_failure else BLUE, anchor="rm",
    )


def render(replays: list[Replay], output: Path, ffmpeg: str) -> None:
    if not np.allclose(replays[0].gap, replays[1].gap, rtol=0, atol=1e-12):
        raise ValueError("The two shelf-gap histories differ")
    gap = replays[0].gap
    first_overlap = int(np.flatnonzero(gap < 0)[0])
    first_failure = int(np.flatnonzero(gap < -LIMIT)[0])

    fonts = Path("/System/Library/Fonts")
    avenir = str(fonts / "Avenir Next.ttc")
    title = ImageFont.truetype(avenir, 39, index=2)
    heading = ImageFont.truetype(avenir, 26, index=2)
    normal = ImageFont.truetype(avenir, 18, index=5)
    bold = ImageFont.truetype(avenir, 19, index=2)
    mono = ImageFont.truetype(str(fonts / "Menlo.ttc"), 22)

    plate = Image.new("RGB", (WIDTH, HEIGHT), PAPER)
    draw = ImageDraw.Draw(plate)
    draw.text((48, 50), "How far does the box sink?", font=title, fill=INK, anchor="lm")
    draw.text((1552, 51), "MuJoCo 3.1.6 · 12× slow motion", font=normal, fill=MUTED, anchor="rm")
    for x, label, replay in zip(PANEL_X, ("Original", "Reduced"), replays, strict=True):
        draw.rounded_rectangle((x, 88, x + PANEL_WIDTH, 820), radius=12, fill=WHITE, outline="#d8ddd7")
        draw.text((x + 24, 110), label, font=heading, fill=INK, anchor="lm")
        draw.text(
            (x + PANEL_WIDTH - 24, 111), f"{replay.model.ngeom} shapes",
            font=normal, fill=MUTED, anchor="rm",
        )
        visual = replay.model.vis
        visual.global_.offwidth, visual.global_.offheight = PANEL_WIDTH, VIEW_HEIGHT
        visual.global_.fovy = 34
        visual.headlight.ambient[:] = (0.54, 0.54, 0.54)
        visual.headlight.diffuse[:] = (0.62, 0.62, 0.62)
        visual.headlight.specular[:] = (0.10, 0.10, 0.10)

    camera = mujoco.MjvCamera()
    camera.lookat[:] = (0.05, 0.2, 0.18)
    camera.distance, camera.azimuth, camera.elevation = 7.25, 103, -25

    steps = set(np.rint(np.linspace(0, STEPS, 181)).astype(int)) | {first_overlap, first_failure}
    pauses = {0: 12, first_overlap: 22, first_failure: 22, STEPS: 37}
    with TemporaryDirectory(dir=output.parent) as directory, ExitStack() as stack:
        staged = Path(directory) / "shelf-drop.mp4"
        renderers = [
            stack.enter_context(mujoco.Renderer(replay.model, height=VIEW_HEIGHT, width=PANEL_WIDTH))
            for replay in replays
        ]
        playbacks = [mujoco.MjData(replay.model) for replay in replays]
        encoder = stack.enter_context(subprocess.Popen(
            [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
                "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS), "-i", "pipe:0",
                "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "17", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(staged),
            ],
            stdin=subprocess.PIPE,
        ))
        for step in sorted(steps):
            frame = plate.copy()
            for x, replay, renderer, playback in zip(PANEL_X, replays, renderers, playbacks, strict=True):
                playback.qpos[:] = replay.qpos[step]
                mujoco.mj_forward(replay.model, playback)
                renderer.update_scene(playback, camera=camera)
                rgb = renderer.render()
                rgb[~rgb.any(axis=2)] = BG_RGB
                frame.paste(Image.fromarray(rgb), (x, VIEW_TOP))
                draw_closeup(frame, x, replay, step, first_overlap, first_failure, normal, bold, mono)
            draw = ImageDraw.Draw(frame)
            draw.text((48, 861), f"Sim. time  {step * DT:.3f} / 0.500 s", font=normal, fill=MUTED, anchor="lm")
            progress = 285 + (1552 - 285) * step / STEPS
            draw.line((285, 860, 1552, 860), fill="#d1d9d3", width=4)
            draw.line((285, 860, progress, 860), fill=BLUE, width=4)
            draw.ellipse((progress - 4, 856, progress + 4, 864), fill=BLUE)
            rgb_bytes = frame.tobytes()
            for _ in range(1 + pauses.get(step, 0)):
                encoder.stdin.write(rgb_bytes)
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("FFmpeg could not encode the shelf-drop replay")
        staged.replace(output)
    print(f"Saved {output} | first overlap {first_overlap * DT:.3f} s, 15 mm exceeded {first_failure * DT:.3f} s")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("reduced", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    if mujoco.__version__ != "3.1.6" or args.output.exists():
        parser.error("use MuJoCo 3.1.6 and a fresh MP4 output path")
    render([record(args.original), record(args.reduced)], args.output, args.ffmpeg)


if __name__ == "__main__":
    main()
