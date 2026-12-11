"""MuJoCo Studio add-on for live interference alerts and isolated pair views."""

from dataclasses import dataclass
from time import monotonic

import mujoco
from mujoco.studio import messages, plugin
from mujoco.studio.dear_imgui import dear_imgui as imgui
import numpy as np

from interference_monitor import InterferenceMonitor, Overlap
from interference_preview import project_pair


DEFAULT_LIMIT = 0.010
WINDOW_FLAGS = sum(int(flag) for flag in (
    imgui.WindowFlags.NoTitleBar,
    imgui.WindowFlags.NoSavedSettings,
    imgui.WindowFlags.NoMove,
    imgui.WindowFlags.NoDocking,
    imgui.WindowFlags.NoFocusOnAppearing,
    imgui.WindowFlags.AlwaysAutoResize,
))


@dataclass(frozen=True)
class InterferenceStatus(messages.Snapshot):
    limit: float
    active: int
    depth: float


@dataclass(frozen=True)
class InterferenceDetected(messages.Event):
    hit: Overlap
    time: float
    positions: np.ndarray
    rotations: np.ndarray


class InterferenceDetector(plugin.SimPlugin):
    def __init__(self, limit=DEFAULT_LIMIT, pairs=()):
        self.limit = limit
        self.pairs = tuple(pairs)
        self.monitor = None
        self.pose = None
        self.last_time = None
        self.last_update = 0.0
        self.active = set()

    @messages.handler
    def on_model(self, event: messages.PostModelEvent):
        self.monitor = InterferenceMonitor(event.model, self.limit, self.pairs)
        self.pose = mujoco.MjData(event.model)
        self.active.clear()
        self.last_time = None
        self.handle.send_to_viewer(InterferenceStatus(self.limit, 0, 0.0))

    @messages.handler
    def on_step(self, event: messages.PostStepEvent):
        if self.monitor is None:
            return
        data, pose = event.data, self.pose
        if (data.time == self.last_time and np.array_equal(data.qpos, pose.qpos)
                and np.array_equal(data.mocap_pos, pose.mocap_pos)
                and np.array_equal(data.mocap_quat, pose.mocap_quat)):
            return
        rewound = self.last_time is not None and data.time < self.last_time
        if rewound:
            self.active.clear()
        self.last_time = data.time
        pose.qpos[:] = data.qpos
        pose.mocap_pos[:] = data.mocap_pos
        pose.mocap_quat[:] = data.mocap_quat
        mujoco.mj_kinematics(event.model, pose)

        hits = self.monitor.scan(pose, data)
        active = {hit.pair for hit in hits}
        for hit in hits:
            if hit.pair not in self.active:
                ids = list(hit.pair)
                self.handle.send_to_viewer(InterferenceDetected(
                    hit, data.time, pose.geom_xpos[ids].copy(), pose.geom_xmat[ids].copy()
                ))
        now = monotonic()
        if rewound or active != self.active or (active and now - self.last_update > 0.08):
            self.handle.send_to_viewer(InterferenceStatus(
                self.limit, len(active), hits[0].depth if hits else 0.0,
            ))
            self.last_update = now
        self.active = active


class InterferenceIsland(plugin.ViewerPlugin):
    def __init__(self):
        self.status = InterferenceStatus(DEFAULT_LIMIT, 0, 0.0)
        self.recent = []
        self.selected = None
        self.expanded = False
        self.preview = None
        self.preview_width = None

    @messages.handler
    def on_model(self, event: messages.PostModelEvent):
        self.recent.clear()
        self.selected = None
        self.expanded = False
        self.preview = None

    @messages.handler
    def on_status(self, status: InterferenceStatus):
        self.status = status

    @messages.handler
    def on_alert(self, alert: InterferenceDetected):
        self.recent = [alert, *(entry for entry in self.recent if entry.hit.pair != alert.hit.pair)][:6]

    def names(self, alert):
        model = self.viewer.model
        names = []
        for geom_id in alert.hit.pair:
            body = model.body(int(model.geom_bodyid[geom_id])).name
            names.append(model.geom(geom_id).name or f"{body or 'body'} (geom {geom_id})")
        return names

    def select(self, alert):
        if self.selected is not alert:
            self.selected = alert
            self.preview = None

    def draw_preview(self, alert):
        width, height = max(64.0, imgui.GetContentRegionAvail().x), 162
        if self.preview is None or self.preview_width != width:
            self.preview = project_pair(
                self.viewer.model, alert.hit.pair, alert.positions, alert.rotations, width, height,
            )
            self.preview_width = width
        origin = imgui.GetCursorScreenPos()
        draw = imgui.GetWindowDrawList()
        background = imgui.ColorConvertFloat4ToU32(imgui.Vec4(0.060, 0.073, 0.090, 1))
        draw.AddRectFilled(origin, imgui.Vec2(origin.x + width, origin.y + height), background, 8)
        colors = (imgui.Vec4(1.0, 0.67, 0.39, 1), imgui.Vec4(0.43, 0.82, 0.87, 1))
        for lines, color in zip(self.preview, colors, strict=True):
            packed = imgui.ColorConvertFloat4ToU32(color)
            for (x1, y1), (x2, y2) in lines:
                draw.AddLine(imgui.Vec2(origin.x + x1, origin.y + y1), imgui.Vec2(origin.x + x2, origin.y + y2), packed, 1.3)
        imgui.Dummy(imgui.Vec2(width, height))
        for name, color in zip(self.names(alert), colors, strict=True):
            imgui.TextColored(color, name)

    @messages.handler
    def build_gui(self, event: messages.BuildGuiEvent):
        display = imgui.GetIO().DisplaySize
        if display.x < 100:
            return
        pos = imgui.Vec2(display.x - 14, 38)
        imgui.SetNextWindowPos(pos, imgui.Cond.Always, imgui.Vec2(1, 0))
        if self.expanded:
            imgui.SetNextWindowSize(imgui.Vec2(min(326, display.x - 30), 0))
        imgui.PushStyleVar(imgui.StyleVar.WindowRounding, 14.0)
        imgui.PushStyleVar(imgui.StyleVar.WindowPadding, imgui.Vec2(13, 10))
        imgui.PushStyleColor(imgui.Col.WindowBg, imgui.Vec4(0.10, 0.12, 0.15, 0.96))
        imgui.PushStyleColor(imgui.Col.Text, imgui.Vec4(0.94, 0.96, 0.98, 1))
        visible, _ = imgui.Begin("Interference###InterferenceIsland", flags=WINDOW_FLAGS)
        try:
            if not visible:
                return
            if self.status.active:
                imgui.TextColored(imgui.Vec4(1.0, 0.67, 0.39, 1), "Interference detected")
                pairs = "pair" if self.status.active == 1 else "pairs"
                imgui.TextUnformatted(f"{self.status.active} {pairs}   {self.status.depth * 1000:.1f} mm max")
            else:
                imgui.TextUnformatted("No interference")
            imgui.TextUnformatted(f"Alert limit {self.status.limit * 1000:g} mm")

            if not self.recent:
                return
            if imgui.Button("Hide pairs" if self.expanded else "Inspect overlap"):
                self.expanded = not self.expanded
                if self.expanded:
                    self.select(self.recent[0])
            if not self.expanded:
                return
            imgui.Separator()
            for alert in self.recent:
                first, second = self.names(alert)
                name = f"{first} / {second}##interference-{alert.hit.pair}"
                if imgui.Selectable(name, self.selected is alert):
                    self.select(alert)
            if self.selected is not None:
                hit = self.selected.hit
                imgui.TextUnformatted(f"{hit.depth * 1000:.1f} mm   {hit.source}")
                imgui.TextUnformatted(f"Captured at {self.selected.time:.3f} s")
                self.draw_preview(self.selected)
        finally:
            imgui.End()
            imgui.PopStyleColor(2)
            imgui.PopStyleVar(2)
