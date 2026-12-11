"""Play a recorded MuJoCo trajectory with its failure highlighted."""

from queue import Empty, SimpleQueue
from time import monotonic, sleep

import mujoco

from interference_outline import draw_highlights


def play_recording(model, data, states, describe, *, focus, camera=None, loop=False):
    import glfw
    from mujoco import viewer

    keys = SimpleQueue()
    state_type = mujoco.mjtState.mjSTATE_INTEGRATION
    frame = 0 if loop else focus
    playing = loop
    cursor = 0
    mujoco.mj_setState(model, data, states[frame], state_type)
    mujoco.mj_forward(model, data)
    started = monotonic()

    with viewer.launch_passive(model, data, key_callback=keys.put, show_left_ui=False, show_right_ui=False) as live:
        with live.lock():
            if camera is not None:
                live.cam.lookat[:] = camera["lookat"]
                live.cam.distance = camera["distance"]
                live.cam.azimuth = camera["azimuth"]
                live.cam.elevation = camera["elevation"]
            live.opt.sitegroup[:] = 0
            live.user_scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        while live.is_running():
            now = monotonic()
            while True:
                try:
                    key = keys.get_nowait()
                except Empty:
                    break
                if key == glfw.KEY_R:
                    frame = cursor = 0
                    started, playing = now, True
                elif key == glfw.KEY_SPACE:
                    if playing:
                        cursor = frame
                    elif cursor == len(states) - 1:
                        cursor = 0
                    started, playing = now, not playing
                elif key == glfw.KEY_P:
                    frame = cursor = focus
                    playing = False
            if playing:
                elapsed = int((now - started) * .25 / model.opt.timestep)
                frame = min(cursor + elapsed, len(states) - 1)
                if frame == len(states) - 1:
                    if loop:
                        cursor, started = 0, now
                    else:
                        playing, cursor = False, frame

            hits, title, metric, labels = describe(frame)
            with live.lock():
                mujoco.mj_setState(model, data, states[frame], state_type)
                mujoco.mj_forward(model, data)
                draw_highlights(live.user_scn, model, data, hits)
            live.set_texts([
                (mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, title, metric),
                (mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                 f"{labels}\nSpace play/pause   R restart   P focus", ""),
            ])
            live.sync()
            sleep(max(0., 1 / 60 - (monotonic() - now)))
