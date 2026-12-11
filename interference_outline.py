"""World-space outlines for the colliding MuJoCo shapes."""

from itertools import product

import mujoco
import numpy as np


CORNERS = np.array(list(product((-1, 1), repeat=3)))
EDGES = [(i, i ^ bit) for i in range(8) for bit in (1, 2, 4) if i < (i ^ bit)]
ANGLES = np.linspace(0, 2 * np.pi, 25)
HIGHLIGHT = np.array([1.0, 0.29, 0.22, 1.0], dtype=np.float32)
ZERO = np.zeros(3)
IDENTITY = np.eye(3).ravel()
CAPSULE = int(mujoco.mjtGeom.mjGEOM_CAPSULE)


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
        lines = [lines_from_path(top)]
        if half > 0:
            lines.extend((lines_from_path(bottom), np.stack([top[:-1:6], bottom[:-1:6]], axis=1)))
        if shape == geom.mjGEOM_CAPSULE:
            semicircle = ANGLES[:13]
            for side in (-1, 1):
                for dimension in (0, 1):
                    path = np.zeros((len(semicircle), 3))
                    path[:, dimension] = radius * np.cos(semicircle)
                    path[:, 2] = side * (half + radius * np.sin(semicircle))
                    lines.append(lines_from_path(path))
        return np.concatenate(lines)
    if shape == geom.mjGEOM_MESH:
        mesh_id = model.geom_dataid[geom_id]
        vertex = model.mesh_vertadr[mesh_id]
        vertices = model.mesh_vert[vertex : vertex + model.mesh_vertnum[mesh_id]]
        face = model.mesh_faceadr[mesh_id]
        count = int(model.mesh_facenum[mesh_id])
        faces = model.mesh_face[face : face + count : max(1, (count + 39) // 40)]
        if faces.size:
            edges = np.concatenate([faces[:, (0, 1)], faces[:, (1, 2)], faces[:, (2, 0)]])
            return vertices[np.unique(np.sort(edges, axis=1), axis=0)]

    # Compiled bounds give a useful footprint for colliders such as height fields.
    center, half = model.geom_aabb[geom_id].reshape(2, 3)
    return box_lines(half) + center


def world_outline(model, data, geom_id, other_id):
    """Return world-space line segments for the geom's current pose."""
    position = data.geom_xpos[geom_id]
    rotation = data.geom_xmat[geom_id].reshape(3, 3)
    # Draw only a local patch of an infinite plane around the other collider.
    center = (data.geom_xpos[other_id] - position) @ rotation
    center[2] = 0
    radius = max(float(model.geom_rbound[other_id]), 0.025)
    local = shape_lines(model, geom_id, center, 1.35 * radius)
    return local @ rotation.T + position


def highlight_segments(model, data, pairs, *, geomgroup=None):
    """Yield the width and endpoints for each active outline segment."""
    outlined = set()
    for pair in pairs:
        for collider, other_id in (pair, pair[::-1]):
            geom_id = collider
            group = model.geom_group[collider]
            body_id = model.geom_bodyid[collider]
            if body_id and geomgroup is not None and 0 <= group < len(geomgroup) and not geomgroup[group]:
                first = model.body_geomadr[body_id]
                visible = [
                    i for i in range(first, first + model.body_geomnum[body_id])
                    if 0 <= model.geom_group[i] < len(geomgroup) and geomgroup[model.geom_group[i]]
                ]
                if visible:
                    geom_id = max(visible, key=model.geom_rbound.__getitem__)
            plane = model.geom_type[geom_id] == mujoco.mjtGeom.mjGEOM_PLANE
            key = (geom_id, other_id if plane else geom_id)
            if key in outlined:
                continue
            outlined.add(key)
            radius = model.geom_rbound[other_id if plane else geom_id]
            width = max(0.0001, min(0.0015 * model.stat.extent, 0.045 * radius))
            for start, end in world_outline(model, data, geom_id, other_id):
                yield width, start, end


def draw_segment(geom, width, start, end):
    mujoco.mjv_initGeom(geom, CAPSULE, ZERO, ZERO, IDENTITY, HIGHLIGHT)
    mujoco.mjv_connector(geom, CAPSULE, width, start, end)
    geom.emission = 0.75
    geom.specular = 0


def draw_highlights(scene, model, pose, hits, *, geomgroup=None, start=0):
    """Write outlines into a native viewer's user scene from the given offset."""
    segments = highlight_segments(model, pose, (hit.pair for hit in hits), geomgroup=geomgroup)
    geoms = scene.geoms
    scene.ngeom = start
    for segment in segments:
        if scene.ngeom == scene.maxgeom:
            break
        draw_segment(geoms[scene.ngeom], *segment)
        scene.ngeom += 1
