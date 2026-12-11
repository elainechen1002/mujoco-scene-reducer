"""Make a studio-style comparison from three recorded MuJoCo rail runs."""

from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scene_reduce import BoxGapCheck, box_gap_reader


WIDTH, HEIGHT, FPS = 1600, 960, 30
PANELS = ((32, 106, 1008, 672), (1056, 106, 512, 328), (1056, 450, 512, 328))
SUPERSAMPLE = 1.5
PAPER, INK, MUTED = "#f6f5f0", "#263533", "#4e605d"
AMBER, TEAL, LIMIT_COLOR = "#b35626", "#367275", "#956384"


@dataclass
class Run:
    model: mujoco.MjModel
    positions: np.ndarray
    gap: np.ndarray


def record(path: Path, check: BoxGapCheck) -> Run:
    model = mujoco.MjModel.from_xml_path(str(path))
    sample_gap = box_gap_reader(model, check)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    positions, gaps = [data.qpos.copy()], [sample_gap(data)]
    for _ in range(check.steps):
        mujoco.mj_step(model, data)
        mujoco.mj_kinematics(model, data)
        positions.append(data.qpos.copy())
        gaps.append(sample_gap(data))
    if data.warning.number.any() or not np.isfinite(gaps).all():
        raise ValueError(f"{path} produced an invalid simulation")
    return Run(model, np.array(positions), np.array(gaps))


def font(filename: str, size: int, index: int = 0):
    path = Path("/System/Library/Fonts") / filename
    if path.exists():
        return ImageFont.truetype(str(path), size, index=index)
    return ImageFont.load_default(size=size)


def render_panel(frame, panel, renderer, playback, run, camera, step):
    x, y, width, height = panel
    playback.qpos[:] = run.positions[step]
    mujoco.mj_forward(run.model, playback)
    renderer.update_scene(playback, camera=camera)
    # Skip the shadow map so it cannot crawl across the small painted blocks as the camera orbits.
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
    rgb = renderer.render()
    rgb[~rgb.any(axis=2)] = (222, 229, 229)
    frame.paste(Image.fromarray(rgb).resize((width, height), Image.Resampling.LANCZOS), (x, y))


def draw_chart(draw, step, check, runs, normal, small, mono):
    start_x, end_x, top_y, bottom_y = 325, 1568, 809, 921
    dt = runs[0].model.opt.timestep
    peak = max(check.max_penetration * 2, -runs[0].gap.min()) * 1.08
    cutoff = bottom_y - (bottom_y - top_y) * check.max_penetration / peak
    draw.text((32, 829), "Face overlap", fill=INK, font=normal, anchor="lm")
    draw.text((32, 866), f"{step * dt:.3f} s", fill=INK, font=mono, anchor="lm")
    draw.text((32, 903), "Original / reduced", fill=AMBER, font=small, anchor="lm")
    draw.text((202, 903), "Control", fill=TEAL, font=small, anchor="lm")
    draw.line((start_x, bottom_y, end_x, bottom_y), fill="#d4dbd7", width=2)
    for x in range(start_x, end_x, 16):
        draw.line((x, cutoff, min(x + 8, end_x), cutoff), fill=LIMIT_COLOR, width=2)
    draw.text((end_x, cutoff - 6), f"{check.max_penetration * 1000:g} mm limit",
              fill=LIMIT_COLOR, font=small, anchor="rb")

    sample = list(range(0, step, 3)) + [step]
    for run, color in ((runs[0], AMBER), (runs[2], TEAL)):
        points = [
            (
                start_x + (end_x - start_x) * i / check.steps,
                bottom_y - (bottom_y - top_y) * max(0, -run.gap[i]) / peak,
            )
            for i in sample
        ]
        if len(points) > 1:
            draw.line(points, fill=color, width=3)
        x, y = points[-1]
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color)


def playback_steps(steps: int, timestep: float, impact: int) -> np.ndarray:
    sim_steps = np.arange(steps + 1)
    # Spread the impact across more video frames with a continuous change in speed.
    seconds_from_impact = (sim_steps - impact) * timestep
    slowdown = 5 + 12 * np.exp(-0.5 * (seconds_from_impact / 0.075) ** 2)
    video_times = np.r_[0, np.cumsum((slowdown[:-1] + slowdown[1:]) * (timestep / 2))]
    frame_times = np.linspace(0, video_times[-1], round(video_times[-1] * FPS) + 1)
    return np.rint(np.interp(frame_times, video_times, sim_steps)).astype(int)


def render(original: Path, reduced: Path, control: Path, check: BoxGapCheck, output: Path, ffmpeg: str) -> None:
    runs = [record(path, check) for path in (original, reduced, control)]
    if not np.allclose(runs[0].gap, runs[1].gap, rtol=0, atol=1e-12):
        raise ValueError("The original and reduced runs have different gap traces")
    if runs[2].gap.min() < check.below:
        raise ValueError("The control exceeded the penetration limit")
    first_overlap = int(np.flatnonzero(runs[0].gap < 0)[0])

    title = font("Avenir Next.ttc", 42, 2)
    normal = font("Avenir Next.ttc", 24, 2)
    small = font("Avenir Next.ttc", 17, 5)
    mono = font("Menlo.ttc", 29)
    base = Image.new("RGB", (WIDTH, HEIGHT), PAPER)
    draw = ImageDraw.Draw(base)
    draw.text((32, 54), "Rail stop", font=title, anchor="lm", fill=INK)
    draw.text((1568, 55), "MuJoCo 3.1.6  ·  Contact-compliance fixture", font=small, anchor="rm", fill=MUTED)

    hero, detail = mujoco.MjvCamera(), mujoco.MjvCamera()
    detail.azimuth, detail.elevation = 102, -31
    steps = playback_steps(check.steps, runs[0].model.opt.timestep, first_overlap)
    end_holds = {0: 12, check.steps: 27}

    with TemporaryDirectory(dir=output.parent) as directory, ExitStack() as stack:
        staged = Path(directory) / "rail-stop.mp4"
        renderers = []
        for run, (_, _, width, height) in zip(runs, PANELS, strict=True):
            width, height = round(width * SUPERSAMPLE), round(height * SUPERSAMPLE)
            run.model.vis.global_.offwidth = width
            run.model.vis.global_.offheight = height
            renderers.append(stack.enter_context(mujoco.Renderer(run.model, height=height, width=width)))
        playbacks = [mujoco.MjData(run.model) for run in runs]
        encoder = stack.enter_context(subprocess.Popen(
            [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
                "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS), "-i", "pipe:0",
                "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "17", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(staged),
            ],
            stdin=subprocess.PIPE,
        ))
        for step in steps:
            frame = base.copy()
            progress = step / check.steps
            pullback = progress * progress * (3 - 2 * progress)
            hero.distance = 6.05 + pullback * 1.2
            hero.azimuth = 122 - pullback * 22
            hero.elevation = -31 - pullback * 13
            hero.lookat[:] = (-0.30 + pullback * 0.31, 0.05, 0.26)
            approach = min(step / first_overlap, 1)
            approach = approach * approach * (3 - 2 * approach)
            detail.distance = 3.16 - approach * 0.82
            detail.lookat[:] = (0.04 + 0.50 * approach, 0, 0.4)
            for panel, renderer, playback, run, camera in zip(
                PANELS, renderers, playbacks, runs, (hero, detail, detail), strict=True
            ):
                render_panel(frame, panel, renderer, playback, run, camera, step)

            draw = ImageDraw.Draw(frame)
            for panel, label, run in zip(PANELS, ("Original", "Reduced", "Control"), runs, strict=True):
                x, y, w, _ = panel
                draw.rectangle((x, y, x + w, y + 49), fill="#f0f3ef")
                draw.text((x + 16, y + 24), label, font=normal, fill=INK, anchor="lm")
                draw.text((x + w - 16, y + 25), f"{run.model.ngeom} shapes",
                          font=small, fill=MUTED, anchor="rm")
                depth = max(0, -run.gap[step]) * 1000
                gap = run.gap[step] * 1000
                readout = f"{gap:,.1f} mm clear" if gap > 0 else f"{depth:.1f} mm overlap"
                draw.rounded_rectangle((x + 16, y + panel[3] - 45, x + 222, y + panel[3] - 13),
                                       radius=5, fill="#f0f3ef")
                draw.text((x + 27, y + panel[3] - 29), readout, font=small,
                          fill=AMBER if depth > check.max_penetration * 1000 else INK, anchor="lm")
            draw_chart(draw, step, check, runs, normal, small, mono)

            pixels = frame.tobytes()
            for _ in range(1 + end_holds.get(step, 0)):
                encoder.stdin.write(pixels)
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("FFmpeg failed to encode the rail replay")
        staged.replace(output)
    print(f"Saved {output}")
