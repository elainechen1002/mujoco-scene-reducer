"""Small wireframe snapshots of the colliding MuJoCo shapes."""

from itertools import product

import mujoco
import numpy as np


CORNERS = np.array(list(product((-1, 1), repeat=3)))
EDGES = [(i, i ^ bit) for i in range(8) for bit in (1, 2, 4) if i < (i ^ bit)]
ANGLES = np.linspace(0, 2 * np.pi, 25)


def lines_from_path(path):
    return np.stack([path[:-1], path[1:]], axis=1)


def box_lines(half_sizes):
    return (CORNERS * half_sizes)[EDGES, :]


def shape_lines(model, geom_id, plane_center, plane_radius):
    shape = model.geom_type[geom_id]
    size = model.geom_size[geom_id]
    geom = mujoco.mjtGeom
    if shape == geom.mjGEOM_BOX:
        return box_lines(size)
    if shape == geom.mjGEOM_PLANE:
        corners = plane_center + plane_radius * np.array(
            [[-1, -1, 0], [-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]]
        )
        return lines_from_path(corners)
    if shape in (geom.mjGEOM_SPHERE, geom.mjGEOM_ELLIPSOID):
        radii = np.full(3, size[0]) if shape == geom.mjGEOM_SPHERE else size
        circles = []
        for a, b in ((0, 1), (0, 2), (1, 2)):
            path = np.zeros((len(ANGLES), 3))
            path[:, a] = np.cos(ANGLES) * radii[a]
            path[:, b] = np.sin(ANGLES) * radii[b]
            circles.append(lines_from_path(path))
        return np.concatenate(circles)
    if shape in (geom.mjGEOM_CYLINDER, geom.mjGEOM_CAPSULE):
        radius, half = size[:2]
        ring = radius * np.column_stack([np.cos(ANGLES), np.sin(ANGLES), np.zeros(len(ANGLES))])
        top, bottom = ring + [0, 0, half], ring - [0, 0, half]
        lines = [lines_from_path(top), lines_from_path(bottom), np.stack([top[::6], bottom[::6]], axis=1)]
        if shape == geom.mjGEOM_CAPSULE:
            semicircle = ANGLES[:13]
            for z in (-half, half):
                for dimension in (0, 1):
                    path = np.zeros((len(semicircle), 3))
                    path[:, dimension] = radius * np.cos(semicircle)
                    path[:, 2] = z + np.sign(z) * radius * np.sin(semicircle)
                    lines.append(lines_from_path(path))
        return np.concatenate(lines)
    if shape == geom.mjGEOM_MESH:
        mesh_id = model.geom_dataid[geom_id]
        vertex = model.mesh_vertadr[mesh_id]
        vertices = model.mesh_vert[vertex : vertex + model.mesh_vertnum[mesh_id]]
        face = model.mesh_faceadr[mesh_id]
        count = int(model.mesh_facenum[mesh_id])
        faces = model.mesh_face[face : face + count : max(1, (count + 119) // 120)]
        if faces.size:
            edges = np.concatenate([faces[:, (0, 1)], faces[:, (1, 2)], faces[:, (2, 0)]])
            return vertices[np.unique(np.sort(edges, axis=1), axis=0)]

    # Compiled bounds give a useful footprint for colliders such as height fields.
    center, half = model.geom_aabb[geom_id].reshape(2, 3)
    return box_lines(half) + center


def project_pair(model, pair, positions, rotations, width, height):
    """Return two line arrays in panel pixels, preserving the captured relative pose."""
    forward = np.array([-0.52, 0.76, -0.44])
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    up /= np.linalg.norm(up)
    basis = np.stack([right, -up], axis=1)
    projected = []
    for index, geom_id in enumerate(pair):
        other = 1 - index
        rotation = rotations[index].reshape(3, 3)
        center = (positions[other] - positions[index]) @ rotation
        center[2] = 0
        radius = max(float(model.geom_rbound[pair[other]]), 0.025)
        local = shape_lines(model, geom_id, center, 1.35 * radius)
        projected.append((local @ rotation.T + positions[index]) @ basis)
    all_points = np.concatenate(projected).reshape(-1, 2)
    low, high = all_points.min(axis=0), all_points.max(axis=0)
    scale = min((width - 26) / max(high[0] - low[0], 1e-6), (height - 24) / max(high[1] - low[1], 1e-6))
    return [(lines - (low + high) / 2) * scale + [width / 2, height / 2] for lines in projected]
