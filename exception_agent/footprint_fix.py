"""Edits that bring the plan outline of the mesh to the footprint, one area at a time.

  clip_to_footprint     an area of the mesh that lies outside the footprint: every vertex in it
                        moves to the nearest point of the footprint outline. A roof vertex slides
                        on its roof plane, so the roof keeps its slope and ends at the outline.
  extend_to_footprint   an area of the footprint the mesh does not cover: the vertices of the
                        mesh outline along that area move straight out across it, to where the
                        area ends (the footprint outline), at the height they have.

Both move vertices. Where no vertex stands in the area (an edge of the mesh cuts across a corner
of the footprint), the edges that cross it first get a new vertex there: every face on such an
edge is split in two, so a closed mesh stays closed and an open one gets no new opening. Faces
that a move flattens to a line are taken out by `collapse_degenerate`, which re-stitches their
neighbours instead of leaving a T-junction.
snap_wall does the same for one wall that already runs along a footprint edge; these two work
where no such wall exists (a mesh that is shifted, turned, too wide or too short).
"""
import numpy as np

from .fit import fit_position, footprint_polygon
from .gate import structure_defects
from .local_fix import FixError, collapse_degenerate
from .mesh import Mesh
from .surfaces import SurfaceModel, build_model, weld

NEAR_M = 0.05          # a vertex this close to a line is on it
MIN_CUT_M = 0.2        # an edge gets a new vertex only where this much of it lies in the area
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
    """Nearest point on a line, or on the nearest of several lines (an outline with courtyards)."""
    import shapely
    pts = shapely.points(xy)
    best, best_d = None, None
    for part in shapely.get_parts(line):
        part = shapely.linestrings(shapely.get_coordinates(part))
        on = shapely.line_interpolate_point(part, shapely.line_locate_point(part, pts))
        d = shapely.distance(on, pts)
        if best is None:
            best, best_d = shapely.get_coordinates(on), d
        else:
            closer = d < best_d
            best = np.where(closer[:, None], shapely.get_coordinates(on), best)
            best_d = np.where(closer, d, best_d)
    return best


def _outline(fp):
    """The footprint outline: the outer ring and the rings of its courtyards."""
    return fp.boundary


def _outline_corners(fp) -> np.ndarray:
    import shapely
    return np.vstack([shapely.get_coordinates(r)[:-1] for r in [fp.exterior, *fp.interiors]])


def _lines(geom):
    """The line work of a geometry as one (multi)linestring, or None when it has none."""
    import shapely
    parts = [g for g in shapely.get_parts(geom) if g.geom_type in ("LineString", "LinearRing") and g.length > 1e-6]
    if not parts:
        return None
    return shapely.line_merge(shapely.multilinestrings([shapely.linestrings(shapely.get_coordinates(g)) for g in parts]))


def _width(fp) -> float:
    return 2.0 * fp.area / fp.convex_hull.length


def _split_edges(model: SurfaceModel, cuts: dict) -> SurfaceModel:
    """The mesh with new vertices on the edges of `cuts` ({(i, j): [share of the way from i to
    j, ...]}); every face on such an edge is split there. The shape does not change."""
    V = [tuple(float(c) for c in v) for v in model.V]
    F = [tuple(int(v) for v in f) for f in model.F]
    for (i, j), shares in cuts.items():
        start, done = int(i), 0.0                    # the part from `start` to j is still one edge
        for t in sorted(shares):
            m = len(V)
            V.append(tuple((1.0 - t) * np.array(V[int(i)]) + t * np.array(V[int(j)])))
            out = []
            for f in F:
                k = next((k for k in range(3) if {f[k], f[(k + 1) % 3]} == {start, int(j)}), None)
                if k is None:
                    out.append(f)
                else:
                    a, b, c = f[k], f[(k + 1) % 3], f[(k + 2) % 3]
                    out += [(a, m, c), (m, b, c)]
            F, start, done = out, m, t
    return build_model(Mesh(V, F), model.ground_z)


def _edges(model: SurfaceModel) -> list[tuple[int, int]]:
    return sorted({(min(a, b), max(a, b)) for f in model.F for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0]))})


def _front(fp, piece):
    """The border of `piece` that is not footprint outline: the mesh outline along the area."""
    import shapely
    return _lines(shapely.difference(piece.boundary, _outline(fp).buffer(1e-3)))


def _corners(fp, piece) -> np.ndarray:
    """The corners of the footprint on the border of `piece` that the mesh outline does not reach."""
    import shapely
    xy = _outline_corners(fp)
    keep = shapely.distance(shapely.points(xy), piece) <= 1e-3
    front = _front(fp, piece)
    if front is not None and not front.is_empty:
        keep &= shapely.distance(shapely.points(xy), front) > NEAR_M
    return xy[keep].reshape(-1, 2)


def _cuts_across(model: SurfaceModel, fp, piece, at: str = "corners") -> dict:
    """Edges of which a part lies in `piece`, off the footprint: a cut opposite each footprint
    corner of the piece, or at the middle of that part when there is none."""
    import shapely
    V, cuts = model.V, {}
    room, inside = piece.buffer(1e-3), fp.buffer(1e-3)
    corners = _corners(fp, piece) if at == "corners" else np.zeros((0, 2))
    for i, j in _edges(model):
        a, b = V[i, :2], V[j, :2]
        length = float(np.linalg.norm(b - a))
        if length < MIN_CUT_M:
            continue
        out = shapely.difference(shapely.intersection(shapely.LineString([a, b]), room), inside)
        parts = [g for g in shapely.get_parts(out) if g.geom_type == "LineString" and g.length >= MIN_CUT_M]
        if not parts:
            continue
        part = max(parts, key=lambda g: g.length)
        feet = _nearest(part, corners) if len(corners) else np.zeros((0, 2))
        shares = sorted({round(float(np.dot(p - a, b - a) / length ** 2), 4) for p in feet})
        shares = [t for t in shares if min(t, 1.0 - t) * length >= MIN_CUT_M / 2]
        shares = [t for k, t in enumerate(shares) if k == 0 or (t - shares[k - 1]) * length >= MIN_CUT_M / 2]
        if not shares:
            mid = shapely.get_coordinates(part.interpolate(0.5, normalized=True))[0]
            shares = [float(np.dot(mid - a, b - a) / length ** 2)]
        cuts[(i, j)] = shares
    return cuts


def _cuts_along(model: SurfaceModel, front, points: np.ndarray) -> dict:
    """Edges that run along `front` and pass one of `points` away from their ends: a cut there."""
    import shapely
    V, cuts = model.V, {}
    on_front = shapely.distance(shapely.points(V[:, :2]), front) <= NEAR_M
    for i, j in _edges(model):
        if not (on_front[i] or on_front[j]) and shapely.LineString([V[i, :2], V[j, :2]]).distance(front) > 1e-3:
            continue
        a, b = V[i, :2], V[j, :2]
        length = float(np.linalg.norm(b - a))
        if length < MIN_CUT_M:
            continue
        for p in points:
            t = float(np.dot(p - a, b - a) / length ** 2)
            foot = a + t * (b - a)
            if np.linalg.norm(foot - p) <= 1e-3 and min(t, 1.0 - t) * length >= MIN_CUT_M / 2:
                cuts.setdefault((i, j), []).append(t)
    return cuts


def _soundest(model: SurfaceModel, building: dict, tries) -> tuple[Mesh, list[str]]:
    """The best of `tries` (callables that return (mesh, notes)). The ways differ in where an
    edge is cut and whether a roof vertex slides on its plane; which one keeps the mesh sound
    depends on the faces around the area. First come those that leave no more open, over-shared
    or wrongly wound edges than the mesh had; among them the one closest to the footprint, and
    of two equally close the one with fewer faces. If none is sound, the least unsound."""
    had = sum(structure_defects(model.mesh).values())
    found, error = [], None
    for attempt in tries:
        try:
            mesh, notes = attempt()
        except FixError as e:
            error = error or e
            continue
        more = max(sum(structure_defects(mesh).values()) - had, 0)
        try:
            fit = fit_position(mesh, building)[0]
        except Exception:
            fit = 0.0
        found.append((more, -round(fit, 2), len(mesh.faces), len(found), mesh, notes))
    if not found:
        raise error
    best = min(found, key=lambda f: f[:4])
    return best[4], best[5]


def clip_to_footprint(model: SurfaceModel, building: dict, piece) -> tuple[Mesh, list[str]]:
    """Pull the part of the mesh that lies in `piece` (an area outside the footprint) onto the
    footprint outline."""
    return _soundest(model, building, [lambda at=at, slide=slide: _clip(model, building, piece, True, at, slide)
                             for slide in (True, False) for at in ("corners", "middle")])


def _clip(model: SurfaceModel, building: dict, piece, cut: bool, at: str, slide: bool) -> tuple[Mesh, list[str]]:
    import shapely
    fp = footprint_polygon(building)
    V = model.V.copy()
    inside = shapely.contains_xy(piece.buffer(NEAR_M), V[:, 0], V[:, 1])
    off = shapely.distance(shapely.points(V[:, :2]), fp) > 1e-4
    move = np.flatnonzero(inside & off)
    if not len(move):
        cuts = _cuts_across(model, fp, piece, at) if cut else {}
        if not cuts:
            raise FixError("no vertex of the mesh lies in this area outside the footprint and no edge passes "
                           f"through it over {MIN_CUT_M} m or more: nothing to pull in")
        mesh, notes = _clip(_split_edges(model, cuts), building, piece, False, at, slide)
        return mesh, [f"no vertex stood in the area: {len(cuts)} edges that cross it got a new vertex there first"] + notes
    target = _nearest(_outline(fp), V[move, :2])
    corners = _corners(fp, piece)
    if not cut and len(corners):
        # The new vertices of a cut go to the footprint corner the edge ran across, so the
        # outline folds into that corner.
        gap = np.linalg.norm(V[move, None, :2] - corners[None, :, :], axis=2)
        target = corners[gap.argmin(axis=1)]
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
        for s in roofs.get(int(v), []) if slide else []:
            z = model.plane_z(s.id, float(x), float(y))
            if z is not None:
                zs.append(min(max(z, s.z_min), s.z_max))       # stay within the heights the roof surface has
        if zs:
            V[v, 2] = max(float(np.mean(zs)), model.ground_z)
            slid += 1
        V[v, 0], V[v, 1] = x, y
    notes = [f"{len(move)} vertices pulled onto the footprint outline, mean move {step.mean():.2f} m, largest "
             f"{step.max():.2f} m; " + (f"{slid} of them slid on their roof plane" if slide else "heights kept")]
    return _result(V, [tuple(int(v) for v in f) for f in model.F], notes)


def extend_to_footprint(model: SurfaceModel, building: dict, piece) -> tuple[Mesh, list[str]]:
    """Push the vertices of the mesh outline along `piece` (an area of the footprint the mesh
    does not cover) straight out across the area, to where it ends: the footprint outline.
    Each vertex moves along the outward normal of the outline it stands on. Heights stay."""
    return _soundest(model, building, [lambda at=at: _extend(model, building, piece, True, at) for at in ("corners", "middle")])


def _extend(model: SurfaceModel, building: dict, piece, cut: bool, at: str) -> tuple[Mesh, list[str]]:
    import shapely
    fp = footprint_polygon(building)
    front = _front(fp, piece)                             # the mesh outline along the area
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
    corners_all = _outline_corners(fp)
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
        if shapely.Point(far).distance(_outline(fp)) <= 5e-3:
            far = _nearest(_outline(fp), far[None, :])[0]      # exactly on the outline, not a hair past it
            near_corner = corners_all[np.linalg.norm(corners_all - far, axis=1) <= 5e-3]
            far = near_corner[0] if len(near_corner) else far
        step = float(np.linalg.norm(far - p))
        if step <= NEAR_M:
            continue
        if step > limit:
            blocked += 1
            continue
        V[v, :2] = far
        moved.append(int(v))
        steps.append(step)
    if not moved and not blocked and cut:
        # No vertex on the mesh outline along the area: the outline cuts straight across a corner
        # of the footprint. A new vertex opposite each such corner (or at the middle) can go out.
        corners = _corners(fp, piece) if at == "corners" else np.zeros((0, 2))
        feet = _nearest(front, corners) if len(corners) else np.zeros((0, 2))
        longest = max(shapely.get_parts(front), key=lambda g: g.length)
        feet = np.vstack([feet, shapely.get_coordinates(longest.interpolate(0.5, normalized=True))])
        cuts = _cuts_along(model, front, feet)
        if cuts:
            mesh, notes = _extend(_split_edges(model, cuts), building, piece, False, at)
            return mesh, [f"no vertex stood on the mesh outline along the area: {len(cuts)} edges of the outline "
                          "got a new vertex there first"] + notes
    if not moved:
        raise FixError(f"no vertex could move: {blocked} would move more than {limit:.1f} m, so this area is a "
                       "missing part of the building, not a wall that stands too far in" if blocked else
                       "no vertex of the mesh stands on the border of this area and no edge of the mesh outline "
                       "runs along it: nothing to push out")
    notes = [f"{len(moved)} vertices of the mesh outline pushed out across the area to the footprint outline, mean "
             f"move {np.mean(steps):.2f} m, largest {max(steps):.2f} m; heights kept"
             + (f"; {blocked} left in place (they would move more than {limit:.1f} m)" if blocked else "")]
    return _result(V, [tuple(int(v) for v in f) for f in model.F], notes)
