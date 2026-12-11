#!/usr/bin/env python3
"""Make a synchronized MP4 of the shelf contact demo with MuJoCo 3.1.6."""

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont


WIDTH, HEIGHT = 1600, 900
VIEW_WIDTH, VIEW_HEIGHT = 752, 538
LEFT, RIGHT, VIEW_TOP = 40, 808, 153
FPS, STEPS, SLOWDOWN = 30, 500, 12
THRESHOLD = 0.8
INK, MUTED, GOLD = "#f1f5f7", "#aebecb", "#ffc675"
PANEL, BORDER = "#17222d", "#2b3a48"


@dataclass
class Replay:
    model: mujoco.MjModel
    positions: np.ndarray
    centers: np.ndarray
    crossing: int


def record(path: Path) -> Replay:
    model = mujoco.MjModel.from_xml_path(str(path))
    if model.opt.timestep != 0.001:
        raise ValueError(f"{path} must use the demo's 1 ms timestep")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    box_id = model.body("probe_box").id
    positions = [data.qpos.copy()]
    centers = [data.xpos[box_id].copy()]
    for _ in range(STEPS):
        mujoco.mj_step(model, data)
        mujoco.mj_kinematics(model, data)
        positions.append(data.qpos.copy())
        centers.append(data.xpos[box_id].copy())
    centers = np.array(centers)
    crossings = np.flatnonzero(centers[:, 2] < THRESHOLD)
    if not crossings.size or data.warning.number.any() or not np.isfinite(centers).all():
        raise ValueError(f"{path} did not produce a valid crossing")
    return Replay(model, np.array(positions), centers, int(crossings[0]))


def project(scene: mujoco.MjvScene, points: np.ndarray) -> np.ndarray:
    left, right = scene.camera
    position = (left.pos + right.pos) / 2
    forward, up = left.forward, left.up
    horizontal = np.cross(forward, up)
    relative = points - position
    near_plane = left.frustum_near / (relative @ forward)
    frustum_height = left.frustum_top - left.frustum_bottom
    frustum_width = frustum_height * VIEW_WIDTH / VIEW_HEIGHT
    x = (relative @ horizontal) * near_plane - left.frustum_center
    y = (relative @ up) * near_plane - left.frustum_bottom
    return np.column_stack(
        (VIEW_WIDTH * (0.5 + x / frustum_width), VIEW_HEIGHT * (1 - y / frustum_height))
    )


def draw_panel(frame, renderer, replay, playback, camera, x, step, timestep, status_font, body_font, mono):
    playback.qpos[:] = replay.positions[step]
    mujoco.mj_forward(replay.model, playback)
    renderer.update_scene(playback, camera=camera)
    frame.paste(Image.fromarray(renderer.render()), (x, VIEW_TOP))

    center = replay.centers[step]
    points = np.array([[-2.9, center[1], THRESHOLD], [2.9, center[1], THRESHOLD], center])
    start, stop, mark = project(renderer.scene, points) + (x, VIEW_TOP)
    draw = ImageDraw.Draw(frame)
    for part in range(0, 40, 2):
        a = tuple(start + (stop - start) * part / 40)
        b = tuple(start + (stop - start) * (part + 1) / 40)
        draw.line((a, b), fill="#23190f", width=5)
        draw.line((a, b), fill=GOLD, width=2)
    lx, ly = stop
    draw.rounded_rectangle((lx - 39, ly - 34, lx + 39, ly - 8), radius=6, fill="#382b20")
    draw.text((lx, ly - 21), "80 cm", fill=GOLD, font=body_font, anchor="mm")

    mx, my = mark
    crossed = step >= replay.crossing
    accent = "#ff967f" if crossed else "#fef4dc"
    draw.ellipse((mx - 8, my - 8, mx + 8, my + 8), fill="#261d18", outline=accent, width=2)
    draw.ellipse((mx - 3, my - 3, mx + 3, my + 3), fill=accent)

    draw.text((x + 20, 722), "Box center", fill=MUTED, font=body_font, anchor="lm")
    draw.text((x + 20, 759), f"{center[2] * 100:.2f} cm", fill=INK, font=mono, anchor="lm")
    status = f"Crossed at {replay.crossing * timestep:.3f} s" if crossed else "Above 80 cm"
    label_w = draw.textlength(status, font=status_font)
    badge_left = x + VIEW_WIDTH - 20 - label_w - 28
    draw.rounded_rectangle(
        (badge_left, 724, x + VIEW_WIDTH - 20, 768), radius=10,
        fill="#4d2c2b" if crossed else "#263a46",
    )
    draw.text(
        (badge_left + 14, 746), status,
        fill=accent if crossed else INK, font=status_font, anchor="lm",
    )


def render(original: Replay, reduced: Replay, output: Path, ffmpeg: str) -> None:
    fonts = Path("/System/Library/Fonts")
    avenir = fonts / "Avenir Next.ttc"
    title = ImageFont.truetype(str(avenir), 37, index=2)
    panel_title = ImageFont.truetype(str(avenir), 27, index=2)
    status = ImageFont.truetype(str(avenir), 20, index=2)
    normal = ImageFont.truetype(str(avenir), 19, index=5)
    mono = ImageFont.truetype(str(fonts / "Menlo.ttc"), 31)
    time_font = ImageFont.truetype(str(fonts / "Menlo.ttc"), 19)

    base = Image.new("RGB", (WIDTH, HEIGHT), "#101821")
    draw = ImageDraw.Draw(base)
    draw.text((LEFT, 52), "Box sinking into a shelf", font=title, fill=INK, anchor="lm")
    draw.text((WIDTH - LEFT, 53), "MuJoCo 3.1.6  ·  12× slower", font=normal, fill=MUTED, anchor="rm")
    panels = [(LEFT, "Original", original), (RIGHT, "Reduced", reduced)]
    for x, label, replay in panels:
        draw.rounded_rectangle((x, 101, x + VIEW_WIDTH, 786), radius=14, fill=PANEL, outline=BORDER)
        draw.text((x + 20, 126), label, fill=INK, font=panel_title, anchor="lm")
        draw.text(
            (x + VIEW_WIDTH - 20, 128), f"{replay.model.ngeom} shapes",
            fill=MUTED, font=normal, anchor="rm",
        )
        model = replay.model
        model.vis.global_.offwidth = VIEW_WIDTH
        model.vis.global_.offheight = VIEW_HEIGHT
        model.vis.headlight.ambient[:] = (0.45, 0.45, 0.45)
        model.vis.headlight.diffuse[:] = (0.72, 0.72, 0.72)
        model.vis.headlight.specular[:] = (0.12, 0.12, 0.12)

    camera = mujoco.MjvCamera()
    camera.lookat[:] = (0.05, 0.15, 0.38)
    camera.distance = 7.25
    camera.azimuth = 103
    camera.elevation = -27

    dt = original.model.opt.timestep
    motion_frames = round(FPS * STEPS * dt * SLOWDOWN)
    steps = [0] * 16 + [round(i * STEPS / motion_frames) for i in range(motion_frames + 1)] + [STEPS] * 39
    timeline_x, timeline_end, timeline_y = 325, WIDTH - LEFT, 846
    crossing_x = timeline_x + (timeline_end - timeline_x) * original.crossing / STEPS

    with TemporaryDirectory(dir=output.parent) as scratch, ExitStack() as stack:
        temporary = Path(scratch) / "comparison.mp4"
        renderers = [
            stack.enter_context(mujoco.Renderer(replay.model, height=VIEW_HEIGHT, width=VIEW_WIDTH))
            for _, _, replay in panels
        ]
        playbacks = [mujoco.MjData(replay.model) for _, _, replay in panels]
        encoder = stack.enter_context(subprocess.Popen(
            [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
                "-pixel_format", "rgb24", "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS),
                "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "17",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary),
            ],
            stdin=subprocess.PIPE,
        ))
        previous = -1
        for step in steps:
            if step != previous:
                frame = base.copy()
                for (x, _, replay), renderer, playback in zip(panels, renderers, playbacks, strict=True):
                    draw_panel(frame, renderer, replay, playback, camera, x, step, dt, status, normal, mono)
                draw = ImageDraw.Draw(frame)
                draw.text((LEFT, 828), "Simulation time", font=normal, fill=MUTED, anchor="lm")
                draw.text((LEFT, 854), f"{step * dt:.3f} / {STEPS * dt:.3f} s", font=time_font, fill=INK, anchor="lm")
                draw.line((timeline_x, timeline_y, timeline_end, timeline_y), fill=BORDER, width=5)
                progress = timeline_x + (timeline_end - timeline_x) * step / STEPS
                draw.line((timeline_x, timeline_y, progress, timeline_y), fill="#91aabd", width=5)
                draw.line((crossing_x, timeline_y - 8, crossing_x, timeline_y + 8), fill=GOLD, width=2)
                draw.text(
                    (crossing_x, timeline_y - 15), f"80 cm at {original.crossing * dt:.3f} s",
                    font=normal, fill=GOLD, anchor="mb",
                )
                draw.ellipse((progress - 5, timeline_y - 5, progress + 5, timeline_y + 5), fill=INK)
                pixels = frame.tobytes()
                previous = step
            encoder.stdin.write(pixels)
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("FFmpeg failed to encode the comparison")
        temporary.replace(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("reduced", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    if mujoco.__version__ != "3.1.6":
        parser.error("this demo requires MuJoCo 3.1.6")
    if args.output.exists():
        parser.error("choose a fresh output path")
    original, reduced = record(args.original), record(args.reduced)
    if (original.model.ngeom, reduced.model.ngeom) != (23, 2):
        parser.error("expected the original 23-shape scene and the reduced 2-shape scene")
    if not np.allclose(original.centers, reduced.centers, rtol=0, atol=1e-12):
        parser.error("the original and reduced box trajectories differ")
    render(original, reduced, args.output, args.ffmpeg)
    print(
        f"Saved {args.output} | crossing at step {original.crossing} "
        f"({original.crossing * original.model.opt.timestep:.3f} s) in both scenes"
    )


if __name__ == "__main__":
    main()
