"""Edits that bring the plan outline of the mesh to the footprint, one area at a time.

  clip_to_footprint     an area of the mesh that lies outside the footprint: every vertex in it
                        moves to the nearest point of the footprint outline. A roof vertex slides
                        on its roof plane, so the roof keeps its slope and ends at the outline.
  extend_to_footprint   an area of the footprint the mesh does not cover: the vertices of the
                        mesh outline along that area move straight out across it, to where the
                        area ends (the footprint outline), at the height they have.

Both only move vertices. No face is cut and none is added, so a closed mesh stays closed and
an open one gets no new opening. Faces that a move flattens to a line are taken out by
`collapse_degenerate`, which re-stitches their neighbours instead of leaving a T-junction.
snap_wall does the same for one wall that already runs along a footprint edge; these two work
where no such wall exists (a mesh that is shifted, turned, too wide or too short).
"""
import numpy as np

from .fit import footprint_polygon
from .local_fix import FixError, collapse_degenerate
from .mesh import Mesh
from .surfaces import SurfaceModel, weld

NEAR_M = 0.05          # a vertex this close to a line is on it
MAX_MOVE_SHARE = 0.75  # a vertex that would move further than this share of the footprint's width is left: no local fix


def _result(V: np.ndarray, F: list[tuple], notes: list[str]) -> tuple[Mesh, list[str]]:
    faces, gone = collapse_degenerate(V, F)
    if not faces:
        raise FixError("the edit would leave the mesh without faces")
    if gone:
        notes.append(f"{gone} faces that the move flattened were taken out, their neighbours re-stitched")
    used = sorted({v for f in faces for v in f})
    index = {v: i for i, v in enumerate(used)}
    mesh = Mesh([tuple(float(c) for c in V[v]) for v in used], [tuple(index[v] for v in f) for f in faces])
    return weld(mesh), notes


def _nearest(line, xy: np.ndarray) -> np.ndarray:
    import shapely
    pts = shapely.points(xy)
    return shapely.get_coordinates(shapely.line_interpolate_point(line, shapely.line_locate_point(line, pts)))


def _lines(geom):
    """The line work of a geometry as one (multi)linestring, or None when it has none."""
    import shapely
    parts = [g for g in shapely.get_parts(geom) if g.geom_type in ("LineString", "LinearRing") and g.length > 1e-6]
    if not parts:
        return None
    return shapely.line_merge(shapely.multilinestrings([shapely.linestrings(shapely.get_coordinates(g)) for g in parts]))


def _width(fp) -> float:
    return 2.0 * fp.area / fp.convex_hull.length


def clip_to_footprint(model: SurfaceModel, building: dict, piece) -> tuple[Mesh, list[str]]:
    """Pull the vertices of the mesh that lie in `piece` (an area outside the footprint) onto
    the footprint outline."""
    import shapely
    fp = footprint_polygon(building)
    V = model.V.copy()
    inside = shapely.contains_xy(piece.buffer(NEAR_M), V[:, 0], V[:, 1])
    off = shapely.distance(shapely.points(V[:, :2]), fp) > 1e-4
    move = np.flatnonzero(inside & off)
    if not len(move):
        raise FixError("no vertex of the mesh lies in this area outside the footprint: only parts of faces reach "
                       "into it; clip_to_footprint moves vertices")
    target = _nearest(fp.exterior, V[move, :2])
    step = np.linalg.norm(target - V[move, :2], axis=1)
    limit = MAX_MOVE_SHARE * _width(fp)
    if step.max() > limit:
        raise FixError(f"a vertex would move {step.max():.1f} m, more than {limit:.1f} m: this area is not an "
                       "overhang of the building but a part that stands off it")
    roofs = {}
    for s in model.roofs():
        for v in s.vertices:
            roofs.setdefault(int(v), []).append(s)
    slid = 0
    for v, (x, y) in zip(move, target):
        zs = []
        for s in roofs.get(int(v), []):
            z = model.plane_z(s.id, float(x), float(y))
            if z is not None:
                zs.append(min(max(z, s.z_min), s.z_max))       # stay within the heights the roof surface has
        if zs:
            V[v, 2] = max(float(np.mean(zs)), model.ground_z)
            slid += 1
        V[v, 0], V[v, 1] = x, y
    notes = [f"{len(move)} vertices pulled onto the footprint outline, mean move {step.mean():.2f} m, largest "
             f"{step.max():.2f} m; {slid} of them slid on their roof plane"]
    return _result(V, [tuple(int(v) for v in f) for f in model.F], notes)


def extend_to_footprint(model: SurfaceModel, building: dict, piece) -> tuple[Mesh, list[str]]:
    """Push the vertices of the mesh outline along `piece` (an area of the footprint the mesh
    does not cover) straight out across the area, to where it ends: the footprint outline.
    Each vertex moves along the outward normal of the outline it stands on. Heights stay."""
    import shapely
    fp = footprint_polygon(building)
    front = _lines(shapely.difference(piece.boundary, fp.exterior.buffer(1e-3)))    # the mesh outline along the area
    if front is None or front.is_empty:
        raise FixError("the mesh outline does not border this area; extend_to_footprint has no wall to push out")
    segments = []                                         # (a, b, unit normal pointing into the area)
    for line in shapely.get_parts(front):
        xy = shapely.get_coordinates(line)
        for a, b in zip(xy[:-1], xy[1:]):
            t = b - a
            if np.linalg.norm(t) < 1e-9:
                continue
            n = np.array([-t[1], t[0]]) / np.linalg.norm(t)
            mid = (a + b) / 2.0
            if not shapely.contains_xy(piece, *(mid + 1e-3 * n)):
                n = -n
            segments.append((a, b, n))
    V = model.V.copy()
    limit = MAX_MOVE_SHARE * _width(fp)
    room = piece.buffer(1e-3)
    moved, steps, blocked = [], [], 0
    for v in np.flatnonzero(shapely.distance(shapely.points(V[:, :2]), front) <= NEAR_M):
        p = V[v, :2]
        normals = [n for a, b, n in segments
                   if shapely.LineString([a, b]).distance(shapely.Point(p)) <= NEAR_M]
        d = np.sum(normals, axis=0) if normals else np.zeros(2)
        if np.linalg.norm(d) < 1e-6:
            continue
        d = d / np.linalg.norm(d)
        ray = shapely.LineString([p + 1e-4 * d, p + (limit + 1.0) * d])
        reach = [g for g in shapely.get_parts(shapely.intersection(ray, room)) if g.geom_type == "LineString"]
        reach = [g for g in reach if g.distance(shapely.Point(p)) < 0.01]
        if not reach:
            continue
        far = max(shapely.get_coordinates(reach[0]), key=lambda c: float(np.linalg.norm(c - p)))
        step = float(np.linalg.norm(far - p))
        if step <= NEAR_M:
            continue
        if step > limit:
            blocked += 1
            continue
        V[v, :2] = far
        moved.append(int(v))
        steps.append(step)
    if not moved:
        raise FixError(f"no vertex could move: {blocked} would move more than {limit:.1f} m, so this area is a "
                       "missing part of the building, not a wall that stands too far in" if blocked else
                       "no vertex of the mesh stands on the border of this area; extend_to_footprint moves vertices")
    notes = [f"{len(moved)} vertices of the mesh outline pushed out across the area to the footprint outline, mean "
             f"move {np.mean(steps):.2f} m, largest {max(steps):.2f} m; heights kept"
             + (f"; {blocked} left in place (they would move more than {limit:.1f} m)" if blocked else "")]
    return _result(V, [tuple(int(v) for v in f) for f in model.F], notes)
