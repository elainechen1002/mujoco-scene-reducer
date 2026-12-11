"""Measure overlap in MuJoCo scenes and active simulation loops."""

from dataclasses import dataclass
from itertools import combinations
import math

import mujoco
import numpy as np


def box_bounds(data: mujoco.MjData, ids: np.ndarray, sizes: np.ndarray):
    rotations = np.abs(data.geom_xmat[ids].reshape(-1, 3, 3))
    alignment = np.rint(rotations)
    aligned = np.all(np.abs(rotations - alignment) <= 1e-9, axis=(1, 2))
    half_extents = (alignment @ sizes[..., None]).squeeze(-1)
    return data.geom_xpos[ids] - half_extents, data.geom_xpos[ids] + half_extents, aligned


@dataclass(frozen=True)
class Overlap:
    pair: tuple[int, int]
    depth: float
    source: str


class InterferenceMonitor:
    """Report overlaps past a tolerance in meters without changing the model."""

    def __init__(self, model: mujoco.MjModel, limit: float = 0.010, pairs=(), *, body_pairs=()):
        if not math.isfinite(limit) or limit < 0:
            raise ValueError("The interference limit must be finite and nonnegative.")
        self.model = model
        self.limit = limit
        self.pose = None
        self.boxes = np.flatnonzero(model.geom_type == mujoco.mjtGeom.mjGEOM_BOX)
        self.box_sizes = model.geom_size[self.boxes].copy()
        self.box_index = {int(geom): i for i, geom in enumerate(self.boxes)}
        explicit = {
            tuple(sorted((int(first), int(second))))
            for first, second in zip(model.pair_geom1, model.pair_geom2, strict=True)
        }
        watched = set()
        for first, second in pairs:
            a, b = (mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name) for name in (first, second))
            if min(a, b) < 0 or a == b:
                raise ValueError(f"Choose two distinct geom names for --pair. Got {first!r} and {second!r}.")
            watched.add(tuple(sorted((a, b))))
        if body_pairs:
            colliders = set(np.flatnonzero(model.geom_contype | model.geom_conaffinity))
            colliders.update(geom for pair in explicit for geom in pair)
            for first, second in body_pairs:
                a, b = (mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in (first, second))
                if min(a, b) < 0 or a == b:
                    raise ValueError(f"Choose two distinct body names for --body-pair. Got {first!r} and {second!r}.")
                left, right = (
                    [int(i) for i in np.flatnonzero(model.geom_bodyid == body_id) if i in colliders]
                    for body_id in (a, b)
                )
                if not left or not right:
                    raise ValueError(f"Both bodies in --body-pair need collision geoms. Got {first!r} and {second!r}.")
                watched.update(tuple(sorted((i, j))) for i in left for j in right)
        self.watched = tuple(sorted(watched))
        box_pairs = {
            pair for pair in explicit | watched if pair[0] != pair[1] and all(i in self.box_index for i in pair)
        }
        # Collision masks and body filters keep purely decorative assembly parts out of the scan.
        eligible = [int(i) for i in self.boxes if model.geom_contype[i] or model.geom_conaffinity[i]]
        welds = model.body_weldid[model.geom_bodyid]
        parents = model.body_weldid[model.body_parentid[welds]]
        bodies = model.geom_bodyid
        exclude = set(model.exclude_signature.tolist())
        filter_parent = not (model.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_FILTERPARENT))
        for a, b in combinations(eligible, 2):
            compatible = (
                (model.geom_contype[a] & model.geom_conaffinity[b])
                or (model.geom_contype[b] & model.geom_conaffinity[a])
            )
            if not compatible or welds[a] == welds[b]:
                continue
            if filter_parent and welds[a] and welds[b] and (parents[a] == welds[b] or parents[b] == welds[a]):
                continue
            body1, body2 = sorted((int(bodies[a]), int(bodies[b])))
            if ((body1 << 16) | body2) not in exclude:
                box_pairs.add((a, b))
        self.box_pairs = np.asarray(sorted(box_pairs), dtype=np.intp).reshape(-1, 2)
        local_pairs = [(self.box_index[a], self.box_index[b]) for a, b in self.box_pairs]
        self.left, self.right = np.asarray(local_pairs, dtype=np.intp).reshape(-1, 2).T

    def sample(self, data: mujoco.MjData) -> tuple[Overlap, ...]:
        """Check the integrated pose without writing to the running simulation."""
        if self.pose is None:
            self.pose = mujoco.MjData(self.model)
        pose = self.pose
        pose.qpos[:] = data.qpos
        pose.mocap_pos[:] = data.mocap_pos
        pose.mocap_quat[:] = data.mocap_quat
        mujoco.mj_fwdPosition(self.model, pose)
        return self.scan(pose)

    def scan(self, pose: mujoco.MjData, contacts: mujoco.MjData | None = None) -> tuple[Overlap, ...]:
        """Use box intervals, reported contacts, and distances for watched geoms."""
        contact_data = pose if contacts is None else contacts
        lows, highs, aligned = box_bounds(pose, self.boxes, self.box_sizes)
        left, right = self.left, self.right
        overlap = np.minimum(highs[left], highs[right]) - np.maximum(lows[left], lows[right])
        depths = np.min(overlap, axis=1)
        hits = {}
        for index in np.flatnonzero(aligned[left] & aligned[right] & (depths > self.limit)):
            pair = tuple(int(i) for i in self.box_pairs[index])
            hits[pair] = Overlap(pair, float(depths[index]), "Box geometry")

        for a, b in self.watched:
            box_a, box_b = self.box_index.get(a), self.box_index.get(b)
            if box_a is not None and box_b is not None and aligned[box_a] and aligned[box_b]:
                continue
            depth = -mujoco.mj_geomDistance(self.model, pose, a, b, 0.0, None)
            if depth > self.limit:
                hits[(a, b)] = Overlap((a, b), depth, "Geom distance")

        for index in np.flatnonzero(contact_data.contact.dist < -self.limit):
            contact = contact_data.contact[index]
            a, b = sorted(int(i) for i in contact.geom)
            if a < 0:
                continue
            pair = (a, b)
            box_a, box_b = self.box_index.get(a), self.box_index.get(b)
            if box_a is not None and box_b is not None and aligned[box_a] and aligned[box_b]:
                depth = float(
                    (np.minimum(highs[box_a], highs[box_b]) - np.maximum(lows[box_a], lows[box_b])).min()
                )
                source = "Box geometry"
            else:
                depth, source = -float(contact.dist), "Solver contact"
            if depth > self.limit and (pair not in hits or depth > hits[pair].depth):
                hits[pair] = Overlap(pair, depth, source)
        return tuple(sorted(hits.values(), key=lambda result: result.depth, reverse=True))


def geom_label(model: mujoco.MjModel, geom_id: int) -> str:
    geom = model.geom(geom_id)
    body = model.body(int(model.geom_bodyid[geom_id])).name
    return f"{body or 'world'}/{geom.name or f'geom[{geom_id}]'}"
