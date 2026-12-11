"""Geometric box overlap and solver contact monitoring for MuJoCo."""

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

    def __init__(self, model: mujoco.MjModel, limit: float = 0.010, pairs=()):
        if not math.isfinite(limit) or limit < 0:
            raise ValueError("The interference limit must be finite and nonnegative.")
        self.limit = limit
        self.boxes = np.flatnonzero(model.geom_type == mujoco.mjtGeom.mjGEOM_BOX)
        self.box_sizes = model.geom_size[self.boxes].copy()
        self.box_index = {int(geom): i for i, geom in enumerate(self.boxes)}
        explicit = {
            tuple(sorted((int(first), int(second))))
            for first, second in zip(model.pair_geom1, model.pair_geom2, strict=True)
        }
        for first, second in pairs:
            a, b = (mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name) for name in (first, second))
            if a == b or a not in self.box_index or b not in self.box_index:
                raise ValueError(f"Choose two distinct box geom names for --pair. Got {first!r} and {second!r}.")
            explicit.add(tuple(sorted((a, b))))
        box_pairs = {
            pair for pair in explicit if pair[0] != pair[1] and all(i in self.box_index for i in pair)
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

    def scan(self, pose: mujoco.MjData, contacts: mujoco.MjData | None = None) -> tuple[Overlap, ...]:
        """Use exact intervals for world-aligned boxes and contact depths for other shapes."""
        contact_data = pose if contacts is None else contacts
        lows, highs, aligned = box_bounds(pose, self.boxes, self.box_sizes)
        left, right = self.left, self.right
        overlap = np.minimum(highs[left], highs[right]) - np.maximum(lows[left], lows[right])
        depths = np.min(overlap, axis=1)
        hits = {}
        for index in np.flatnonzero(aligned[left] & aligned[right] & (depths > self.limit)):
            pair = tuple(int(i) for i in self.box_pairs[index])
            hits[pair] = Overlap(pair, float(depths[index]), "Box geometry")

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
