"""A 2.5D roof map of a mesh, edits on it, and the closed solid rebuilt from it.

A roof map is a set of plan cells. Each cell is a polygon with one plane z = a x + b y + c above
it. The solid of a roof map is everything between the ground and those planes: a top face per
cell, a wall wherever two neighbouring cells stand at different heights, a wall down to the
ground along the outline, and a bottom. Meshes of the plane-fitting pipeline are such solids,
so `RoofMap.from_model(model).to_mesh()` gives the same roof back.

Why: a part of a roof surface can then be cut out along any plan line and stood at its own
height or on its own plane (a terrace step, a skirt roof under a gable wall), and a surface can
take another plane, without squashing neighbours: the walls are made again from the map.

Limits: no overhangs (where two roof surfaces overlap in plan, the higher one is kept); walls
are vertical; every wall, top and bottom face of the solid is triangulated again, so face and
vertex ids of the source mesh do not survive.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .mesh import Mesh
from .surfaces import SurfaceModel

GRID_M = 1e-4          # plan coordinates are snapped to this grid
NODE_M = 2.5e-4        # a corner of one cell this close to an edge of another is a vertex of that edge
WELD_M = 0.01          # corners of the plan closer than this are one corner (PLATEAU vertex proximity, 0.01 m)
SLIVER_M2 = 0.05       # a piece a cut leaves that is smaller than this goes with the part cut out
SLIVER_W = 0.05        # ...or narrower than this (2 * area / perimeter)
Z_M = 1e-4             # heights are kept on this grid
MIN_WALL_M = 0.01      # heights at one corner closer than this are one height: no hairline wall, no sliver face


class RoofMapError(ValueError):
    pass


@dataclass
class Cell:
    id: str
    polygon: object                      # shapely Polygon, plan
    plane: tuple[float, float, float]    # z = a x + b y + c
    source: str | None = None            # surface id of the mesh it came from

    def z(self, x, y):
        a, b, c = self.plane
        return a * x + b * y + c

    @property
    def pitch_deg(self) -> float:
        return float(np.degrees(np.arctan(np.hypot(self.plane[0], self.plane[1]))))


def level(z: float) -> tuple[float, float, float]:
    return (0.0, 0.0, float(z))


def _shapely():
    try:
        import shapely
    except ImportError as e:        # pragma: no cover
        raise RoofMapError("the roof map needs shapely") from e
    return shapely


def _polygons(geom) -> list:
    shapely = _shapely()
    return [g for g in shapely.get_parts(geom) if g.geom_type == "Polygon" and g.area > 1e-8]


def _snap(geom):
    shapely = _shapely()
    return shapely.set_precision(shapely.make_valid(geom), GRID_M)


@dataclass
class RoofMap:
    cells: list[Cell] = field(default_factory=list)
    ground_z: float = 0.0
    last_cut: list[Cell] = field(default_factory=list, repr=False, compare=False)

    # --- from a mesh -------------------------------------------------------------------------

    @classmethod
    def from_model(cls, model: SurfaceModel) -> "RoofMap":
        """One cell per roof surface: its faces seen from above, under the surface's plane.
        Where two surfaces overlap in plan the higher one keeps the area."""
        shapely = _shapely()
        raw = []
        for s in model.roofs():
            if abs(s.normal[2]) < 1e-6:
                continue
            tris = [shapely.Polygon(model.V[list(model.F[f])][:, :2]) for f in s.faces]
            tris = [t for t in tris if t.area > 1e-10]
            if not tris:
                continue
            poly = _snap(shapely.union_all(tris))
            n = np.asarray(s.normal, dtype=float)
            plane = (-n[0] / n[2], -n[1] / n[2], s.d / n[2])
            raw.append((float(s.centroid[2]), s.id, poly, plane))
        cells, taken = [], None
        for _, sid, poly, plane in sorted(raw, key=lambda r: -r[0]):          # highest first
            if taken is not None:
                poly = _snap(shapely.difference(poly, taken))
            parts = _polygons(poly)
            if not parts:
                continue
            taken = poly if taken is None else _snap(shapely.union(taken, poly))
            for k, part in enumerate(parts):
                cells.append(Cell(sid if len(parts) == 1 else f"{sid}.{k + 1}", part, plane, sid))
        if not cells:
            raise RoofMapError("the mesh has no roof surface to make a roof map from")
        # a hairline gap the surfaces leave between them (a steep or degenerate face of the mesh) would be
        # a shaft down to the ground in the solid, with four walls on one corner: it goes to the cell
        # with the longest common border. Courtyards are wider than SLIVER_W and stay open.
        for g in _polygons(shapely.union_all([c.polygon for c in cells])):
            for ring in g.interiors:
                hole = shapely.Polygon(ring)
                if hole.area <= 0 or 2 * hole.area / hole.length >= SLIVER_W:
                    continue
                best = max(cells, key=lambda c: shapely.intersection(c.polygon.boundary, hole.boundary).length)
                merged = _polygons(_snap(shapely.union(best.polygon, hole)))
                if len(merged) == 1:
                    best.polygon = merged[0]
        # a sliver cell (under SLIVER_M2) lying on a neighbour's plane at all its corners (within
        # MIN_WALL_M) is that neighbour: the mesh split it off only because to_mesh joined a corner's
        # height to the neighbour's and so tilted a thin triangle past the surface join angle
        for c in sorted([c for c in cells if c.polygon.area < SLIVER_M2], key=lambda c: c.polygon.area):
            q = np.asarray(c.polygon.exterior.coords)[:, :2]
            zc = c.plane[0] * q[:, 0] + c.plane[1] * q[:, 1] + c.plane[2]
            near = []
            for o in cells:
                if o is c or o.polygon.is_empty:
                    continue
                L = float(shapely.intersection(c.polygon.boundary, o.polygon.buffer(1e-6)).length)
                if L <= 1e-6:
                    continue
                zo = o.plane[0] * q[:, 0] + o.plane[1] * q[:, 1] + o.plane[2]
                if float(np.abs(zo - zc).max()) <= MIN_WALL_M:
                    near.append((L, o))
            if not near:
                continue
            _, best = max(near, key=lambda t: t[0])
            merged = _polygons(_snap(shapely.union(best.polygon, c.polygon)))
            if len(merged) == 1:
                best.polygon = merged[0]
                c.polygon = shapely.Polygon()
        cells = [c for c in cells if not c.polygon.is_empty]
        return cls(cells, model.ground_z)

    # --- edits -------------------------------------------------------------------------------

    def cell(self, cid: str) -> Cell:
        for c in self.cells:
            if c.id == cid:
                return c
        raise RoofMapError(f"no cell {cid!r}")

    def of_surface(self, sid: str) -> list[Cell]:
        return [c for c in self.cells if c.source == sid or c.id == sid]

    def plan(self):
        return _shapely().union_all([c.polygon for c in self.cells])

    def replane(self, sid: str, plane) -> list[str]:
        """Every cell of surface `sid` takes `plane`."""
        hit = self.of_surface(sid)
        if not hit:
            raise RoofMapError(f"no roof surface {sid!r} in the roof map")
        for c in hit:
            c.plane = tuple(float(v) for v in plane)
        return [c.id for c in hit]

    def cut(self, part, plane, new_id: str = "new", scrap_w: float = SLIVER_W) -> Cell:
        """Cut the plan area `part` out of the cells it lies on and stand it on `plane` as one
        new cell. Only area the roof already covers is taken. Scraps and needles the cut leaves
        (smaller than SLIVER_M2 or narrower than `scrap_w`) go with the new cell. `last_cut` holds
        every new cell (the part can come out in more than one piece)."""
        shapely = _shapely()
        part = _snap(shapely.intersection(_snap(part), self.plan()))
        pieces = _polygons(part)
        if not pieces:
            raise RoofMapError("the part does not lie on the roof")
        part = _snap(shapely.union_all(pieces))
        kept: list[Cell] = []
        for c in self.cells:
            if not c.polygon.intersects(part):
                kept.append(c)
                continue
            left = _snap(shapely.difference(c.polygon, part))
            # (what the opening leaves along a whole border, a fraction of a millimetre wide, is no needle)
            # a needle the cut leaves between the part and a border (narrower than scrap_w) would pinch
            # the solid where it runs out: it goes with the part, like a scrap
            wide = shapely.buffer(shapely.buffer(left, -scrap_w / 2, join_style="mitre"), scrap_w / 2, join_style="mitre")
            needles = [n for n in _polygons(_snap(shapely.difference(left, wide)))
                       if n.area > 1e-4 and 2 * n.area / n.length > NODE_M and shapely.dwithin(n, part, 2 * GRID_M)]
            if needles:
                part = _snap(shapely.union_all([part, *needles]))
                left = _snap(shapely.difference(c.polygon, part))
            rest = _polygons(left)
            scraps = [r for r in rest if r.area < SLIVER_M2 or 2 * r.area / max(r.length, 1e-9) < scrap_w]
            rest = [r for r in rest if not any(r is s for s in scraps)]
            if scraps:
                part = _snap(shapely.union_all([part, *scraps]))
            for k, r in enumerate(rest):
                kept.append(Cell(c.id if len(rest) == 1 else f"{c.id}.{k + 1}", r, c.plane, c.source or c.id))
        # scraps may have grown the part into cells handled before: cut again, without scraps
        self.cells = []
        for c in kept:
            rest = _polygons(_snap(shapely.difference(c.polygon, part))) if c.polygon.intersects(part) else [c.polygon]
            for k, r in enumerate(rest):
                self.cells.append(Cell(c.id if len(rest) == 1 else f"{c.id}.{k + 1}", r, c.plane, c.source))
        news = []
        for k, piece in enumerate(_polygons(part)):
            news.append(Cell(new_id if k == 0 else f"{new_id}.{k + 1}", piece, tuple(float(v) for v in plane), None))
        self.cells.extend(news)
        self.last_cut = news
        return news[0]

    # --- the solid ---------------------------------------------------------------------------

    def to_mesh(self) -> Mesh:
        shapely = _shapely()
        from shapely.geometry.polygon import orient
        key = lambda x, y: (round(float(x) / GRID_M), round(float(y) / GRID_M))
        cells = [(c, orient(c.polygon, 1.0)) for c in self.cells if c.polygon.area > 1e-8]

        def rings_of(poly):
            return [np.asarray(r.coords)[:-1] for r in [poly.exterior, *poly.interiors]]

        rings = [[r for r in rings_of(p)] for _, p in cells]

        def insert(extra: np.ndarray):
            """Corners of other cells (and `extra` points) that lie on an edge become its vertices."""
            pts = np.vstack([r for rs in rings for r in rs] + ([extra] if len(extra) else []))
            pts = np.unique(np.round(pts / GRID_M) * GRID_M, axis=0)
            tree = shapely.STRtree(shapely.points(pts))
            for rs in rings:
                for i, ring in enumerate(rs):
                    out = []
                    for k in range(len(ring)):
                        a, b = ring[k], ring[(k + 1) % len(ring)]
                        out.append(a)
                        seg = shapely.LineString([a, b])
                        near = tree.query(seg, predicate="dwithin", distance=NODE_M)
                        length = float(np.linalg.norm(b - a))
                        if length < 1e-9 or not len(near):
                            continue
                        t = ((pts[near] - a) @ (b - a)) / length ** 2
                        order = np.argsort(t)
                        for j in order:
                            if NODE_M / length < t[j] < 1 - NODE_M / length:
                                p = pts[near[j]]
                                if key(*p) != key(*out[-1]):
                                    out.append(p)
                    rs[i] = np.asarray(out)

        def edges():
            """Directed edge (key p, key q) -> index of the cell on its left."""
            left = {}
            for ci, rs in enumerate(rings):
                for ring in rs:
                    if len(ring) < 3:
                        continue
                    for k in range(len(ring)):
                        left[(key(*ring[k]), key(*ring[(k + 1) % len(ring)]))] = ci
            return left

        def despike(ring: np.ndarray) -> np.ndarray:
            """A ring without repeated corners and without a run out and back along one edge."""
            pts = [p for p in ring]
            changed = True
            while changed and len(pts) >= 3:
                changed = False
                for k in range(len(pts)):
                    a, b, c = pts[k - 1], pts[k], pts[(k + 1) % len(pts)]
                    if key(*a) == key(*b):
                        del pts[k]
                        changed = True
                        break
                    if key(*a) == key(*c):
                        for j in sorted({k, (k + 1) % len(pts)}, reverse=True):
                            del pts[j]
                        changed = True
                        break
            return np.asarray(pts).reshape(-1, 2)

        def despike_all():
            for rs in rings:
                for i, ring in enumerate(rs):
                    rs[i] = despike(ring)

        def weld_nodes():
            """Corners closer than WELD_M are one corner, in every ring: a notch or a step of a
            millimetre that a cut leaves would be a sliver face, or two corners that never pair."""
            grid = np.unique(np.round(np.vstack([r for rs in rings for r in rs]) / GRID_M).astype(np.int64), axis=0)
            where = shapely.points(grid * GRID_M)
            a, b = shapely.STRtree(where).query(where, predicate="dwithin", distance=WELD_M)
            parent = list(range(len(grid)))

            def find(i):
                while parent[i] != i:
                    parent[i] = parent[parent[i]]
                    i = parent[i]
                return i
            for i, j in zip(a.tolist(), b.tolist()):
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[max(ri, rj)] = min(ri, rj)
            node = {tuple(g): grid[find(i)] * GRID_M for i, g in enumerate(grid.tolist())}
            for rs in rings:
                for i, ring in enumerate(rs):
                    rs[i] = despike(np.asarray([node[key(*p)] for p in ring]))

        weld_nodes()
        insert(np.zeros((0, 2)))
        despike_all()
        # where the planes of two neighbours cross along their common edge, the wall between
        # them changes side: a vertex goes there
        left, cross = edges(), []
        for (p, q), a in left.items():
            b = left.get((q, p))
            if b is None or b <= a:
                continue
            P, Q = np.asarray(p) * GRID_M, np.asarray(q) * GRID_M
            dp = cells[a][0].z(*P) - cells[b][0].z(*P)
            dq = cells[a][0].z(*Q) - cells[b][0].z(*Q)
            if dp * dq < 0 and min(abs(dp), abs(dq)) > MIN_WALL_M:
                cross.append(P + (Q - P) * dp / (dp - dq))
        if cross:
            insert(np.asarray(cross))
            despike_all()
            left = edges()

        V: list[tuple[float, float, float]] = []
        index: dict[tuple[int, int, int], int] = {}
        heights: dict[tuple[int, int], set[int]] = {}
        zkey = lambda z: round(float(z) / Z_M)
        span = max(1, round(MIN_WALL_M / Z_M))

        def hkey(k, z) -> int:
            """Height key at node `k`; a height within MIN_WALL_M of one that is there is that one."""
            zk = zkey(z)
            near = [h for h in heights.get(k, ()) if abs(h - zk) <= span]
            return min(near, key=lambda h: (abs(h - zk), h)) if near else zk

        def vertex(k, z) -> int:
            full = (k[0], k[1], hkey(k, z))
            if full not in index:
                index[full] = len(V)
                V.append((k[0] * GRID_M, k[1] * GRID_M, full[2] * Z_M))
                heights.setdefault(k, set()).add(full[2])
            return index[full]

        F: list[tuple[int, int, int]] = []
        ground = self.ground_z

        def one_bottom():
            """The bottom as one area under the whole outline: triangles as node keys, and the
            outline's nodes. None when the outline does not chain into simple rings (it touches
            itself at a node); every cell then gets its own bottom."""
            nxt: dict = {}
            for (p, q) in left:
                if (q, p) not in left:
                    if p in nxt:
                        return None
                    nxt[p] = q
            loops, seen = [], set()
            for start in nxt:
                if start in seen:
                    continue
                loop, at = [], start
                while at not in seen:
                    seen.add(at)
                    loop.append(at)
                    at = nxt.get(at)
                    if at is None:
                        return None
                if at != start or len(loop) < 3:
                    return None
                loops.append(loop)
            xy = lambda loop: np.asarray(loop, dtype=float) * GRID_M
            area = lambda c: 0.5 * float(np.sum(c[:, 0] * np.roll(c[:, 1], -1) - np.roll(c[:, 0], -1) * c[:, 1]))
            outer = [shapely.Polygon(xy(lp)) for lp in loops if area(xy(lp)) > 0]
            holes = [shapely.Polygon(xy(lp)) for lp in loops if area(xy(lp)) < 0]
            tris = []
            for o in outer:
                if not o.is_valid:
                    return None
                poly = shapely.Polygon(o.exterior, [h.exterior for h in holes if o.contains(h.representative_point())])
                if not poly.is_valid:
                    return None
                for tri in shapely.get_parts(shapely.constrained_delaunay_triangles(poly)):
                    c = np.asarray(tri.exterior.coords)[:3]
                    if area(c) < 0:
                        c = c[::-1]
                    ks = tuple(key(x, y) for x, y in c)
                    if len(set(ks)) < 3 or any(k not in nxt for k in ks):
                        return None
                    tris.append(ks)
            return tris, set(nxt)

        whole = one_bottom()
        # top and bottom faces; every ring vertex is registered before the walls are made
        for ci, (cell, _) in enumerate(cells):
            rs = rings[ci] = [r for k, r in enumerate(rings[ci]) if k == 0 or len(r) >= 3]
            if len(rs[0]) < 3:
                continue                                    # a cell that ran out to nothing when corners were joined
            if any(len(r) < 3 for r in rs):
                raise RoofMapError(f"cell {cell.id} lost a ring while its edges were matched")
            poly = shapely.Polygon(rs[0], rs[1:])
            if not poly.is_valid or poly.area <= 1e-8:
                raise RoofMapError(f"cell {cell.id} is not a simple area after its edges were matched")
            for ring in rs:
                for x, y in ring:
                    k = key(x, y)
                    vertex(k, cell.z(k[0] * GRID_M, k[1] * GRID_M))
                    if whole is None or k in whole[1]:
                        vertex(k, ground)
            for tri in shapely.get_parts(shapely.constrained_delaunay_triangles(poly)):
                c = np.asarray(tri.exterior.coords)[:3]
                if 0.5 * ((c[1, 0] - c[0, 0]) * (c[2, 1] - c[0, 1]) - (c[2, 0] - c[0, 0]) * (c[1, 1] - c[0, 1])) < 0:
                    c = c[::-1]
                ks = [key(x, y) for x, y in c]
                if len(set(ks)) < 3:
                    continue
                top = tuple(vertex(k, cell.z(k[0] * GRID_M, k[1] * GRID_M)) for k in ks)
                if len(set(top)) == 3:
                    F.append(top)
                if whole is None:
                    F.append(tuple(vertex(k, ground) for k in reversed(ks)))
        if whole is not None:
            F.extend(tuple(vertex(k, ground) for k in reversed(ks)) for ks in whole[0])

        def chain(k, lo, hi) -> list[int]:
            """Vertices on the vertical line at `k` from height lo to hi, every one that exists."""
            lo, hi = hkey(k, lo), hkey(k, hi)
            return [index[(k[0], k[1], z)] for z in sorted(heights[k]) if lo <= z <= hi]

        def wall(p, q, lo_p, hi_p, lo_q, hi_q) -> None:
            """Wall on the right of p -> q (the higher cell is on the left)."""
            L, R = chain(p, lo_p, hi_p), chain(q, lo_q, hi_q)
            i = j = 0
            while i < len(L) - 1 or j < len(R) - 1:
                if j < len(R) - 1 and (i == len(L) - 1 or V[R[j + 1]][2] <= V[L[i + 1]][2]):
                    F.append((L[i], R[j], R[j + 1]))
                    j += 1
                else:
                    F.append((L[i], R[j], L[i + 1]))
                    i += 1

        for (p, q), a in left.items():
            P, Q = (p[0] * GRID_M, p[1] * GRID_M), (q[0] * GRID_M, q[1] * GRID_M)
            za_p, za_q = cells[a][0].z(*P), cells[a][0].z(*Q)
            b = left.get((q, p))
            if b is None:                                   # outline: down to the ground
                if max(za_p, za_q) - ground > MIN_WALL_M:
                    wall(p, q, ground, max(za_p, ground), ground, max(za_q, ground))
                continue
            zb_p, zb_q = cells[b][0].z(*P), cells[b][0].z(*Q)
            # heights compared as the vertices hold them (hkey joins heights one step apart): two planes
            # that meet at one end of the edge within a step still get their wall triangle
            dp, dq = hkey(p, za_p) - hkey(p, zb_p), hkey(q, za_q) - hkey(q, zb_q)
            if dp == 0 and dq == 0:
                continue                                    # same height along the edge: no wall
            if dp >= 0 and dq >= 0:                         # this cell is the higher one
                wall(p, q, zb_p, max(za_p, zb_p), zb_q, max(za_q, zb_q))
        F = [f for f in F if len(set(f)) == 3]
        return Mesh(V, F)
