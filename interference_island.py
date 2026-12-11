"""Draw live interference highlights in the MuJoCo Studio viewport."""

from dataclasses import dataclass

import mujoco
from mujoco.studio import messages, plugin
import numpy as np

from interference_monitor import InterferenceMonitor
from interference_outline import draw_segment, highlight_segments


DEFAULT_LIMIT = 0.010


@dataclass(frozen=True)
class InterferencePairs(messages.Snapshot):
    model_id: int
    pairs: tuple[tuple[int, int], ...]


class InterferenceDetector(plugin.SimPlugin):
    def __init__(self, limit=DEFAULT_LIMIT, pairs=()):
        self.limit = limit
        self.pairs = tuple(pairs)
        self.monitor = None
        self.pose = None
        self.last_time = None
        self.active = ()

    @messages.handler
    def on_model(self, event: messages.PostModelEvent):
        self.monitor = InterferenceMonitor(event.model, self.limit, self.pairs)
        self.pose = mujoco.MjData(event.model)
        self.last_time = None
        self.active = ()
        self.handle.send_to_viewer(InterferencePairs(id(event.model), ()))

    @messages.handler
    def on_step(self, event: messages.PostStepEvent):
        if self.monitor is None:
            return
        data, pose = event.data, self.pose
        if (data.time == self.last_time and np.array_equal(data.qpos, pose.qpos)
                and np.array_equal(data.mocap_pos, pose.mocap_pos)
                and np.array_equal(data.mocap_quat, pose.mocap_quat)):
            return
        self.last_time = data.time
        pose.qpos[:] = data.qpos
        pose.mocap_pos[:] = data.mocap_pos
        pose.mocap_quat[:] = data.mocap_quat
        mujoco.mj_kinematics(event.model, pose)

        active = tuple(sorted(hit.pair for hit in self.monitor.scan(pose, data)))
        if active != self.active:
            self.active = active
            self.handle.send_to_viewer(InterferencePairs(id(event.model), active))


class InterferenceIsland(plugin.ViewerPlugin):
    def __init__(self):
        self.model_id = None
        self.active = None
        self.strokes = []

    @messages.handler
    def on_model(self, event: messages.ModelEvent):
        # Use the supplied model identity before Studio replaces it with its viewer copy.
        self.model_id = id(event.model)

    @messages.handler
    def on_pairs(self, snapshot: InterferencePairs):
        self.active = snapshot

    @messages.handler
    def on_update(self, event: messages.UpdateEvent):
        extra_geoms = self.viewer.extra_geoms
        if self.strokes:
            owned = {id(stroke) for stroke in self.strokes}
            extra_geoms[:] = [geom for geom in extra_geoms if id(geom) not in owned]
            self.strokes.clear()

        if self.active is None or self.active.model_id != self.model_id:
            return
        for width, start, end in highlight_segments(self.viewer.model, self.viewer.data, self.active.pairs):
            stroke = mujoco.MjvGeom()
            draw_segment(stroke, width, start, end)
            self.strokes.append(stroke)
        extra_geoms.extend(self.strokes)
