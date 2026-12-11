"""A small custom task and two policies for the evaluation adapter demo."""

import mujoco
import numpy as np

from policy_eval import Task


def goal_reached(data):
    return np.linalg.norm(data.qpos - [.18, 0.]) < .025


def grader(_model, data, _metadata):
    return goal_reached(data)


def task():
    model = mujoco.MjModel.from_xml_string("""
    <mujoco model="tabletop detour">
      <option timestep=".002" gravity="0 0 0"/>
      <statistic center="0 0 .04" extent=".55"/>
      <visual><global azimuth="130" elevation="-45"/></visual>
      <worldbody>
        <geom type="plane" size="1 1 .01" rgba=".14 .19 .23 1" contype="0" conaffinity="0"/>
        <geom name="obstacle" type="box" pos="0 0 .04" size=".033 .045 .035"
              solref=".05 1" rgba=".25 .60 .58 1"/>
        <geom type="cylinder" pos=".18 0 .002" size=".025 .002"
              rgba=".75 .82 .5 1" contype="0" conaffinity="0"/>
        <body name="slider" pos="0 0 .04">
          <joint name="x" type="slide" axis="1 0 0" damping="5"/>
          <joint name="y" type="slide" axis="0 1 0" damping="5"/>
          <geom name="puck" type="box" size=".022 .022 .022" mass=".4" rgba=".93 .76 .43 1"/>
        </body>
      </worldbody>
      <actuator>
        <position joint="x" kp="100" ctrlrange="-.30 .30"/>
        <position joint="y" kp="100" ctrlrange="-.20 .20"/>
      </actuator>
    </mujoco>
    """)

    def reset(data, seed):
        data.qpos[:] = [-.18, np.random.default_rng(seed).uniform(-.008, .008)]
        data.ctrl[:] = data.qpos

    return Task(
        "Tabletop detour", model, reset, goal_reached,
        ticks=60, substeps=10, instruction="Move the puck to the marked destination.",
    )


def direct(_model):
    return lambda _observation: [.18, 0.]


def detour(_model):
    def action(observation):
        tick = observation["tick"]
        if tick < 15:
            return [-.18, .11]
        if tick < 42:
            return [.18, .11]
        return [.18, 0.]

    return action
