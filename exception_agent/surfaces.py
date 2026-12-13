"""Surface model of a triangle mesh: named planar surfaces, the edges between them, holes.

Any mesh, the pipeline's or the agent's, becomes parts the LLM can name and the local-fix
actions can address:

  surfaces    R1.. roof planes, W1.. walls, G1.. ground faces, U1.. undersides (faces that
              look down above the ground). Faces join one surface when they are connected
              through an edge and lie in one plane within SurfaceParams. Largest area first.
  features    E1.. chains of edges between two surfaces: ridge, hip, valley (roof + roof),
              eave, step_base (roof + wall), corner (wall + wall), base (wall + ground).
  holes       H1.. chains of edges that only one face uses (open boundary).
  components  C1.. sets of faces connected through edges; a building is one.

The model works on a welded copy of the mesh: vertices equal at the OBJ precision (0.1 mm)
become one vertex. That is index clean-up, no vertex moves. Face i of the model is face i of
the mesh it was built from. Nothing here changes a shape.
"""
import math
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .mesh import Mesh


@dataclass(frozen=True)
class SurfaceParams:
    weld_m: float = 1e-4      # vertices equal at this precision are one vertex (no vertex moves)
    angle_deg: float = 8.0    # a face joins a surface when its normal is within this angle of it
    offset_m: float = 0.15    # ...and its corners are within this distance of the surface plane
    wall_nz: float = 0.2      # |normal z| below this: wall
    level_m: float = 0.15     # a ridge whose ends differ by less than this is level (else hip)
    ground_m: float = 0.5     # down-facing surfaces within this of the lowest vertex are ground


@dataclass
class Surface:
    id: str
    kind: str                      # roof | wall | ground | under
    faces: list[int]
    vertices: list[int]            # welded vertex ids
    normal: tuple[float, float, float]   # unit, outward by the majority winding of its faces
    d: float                       # plane: normal . x = d
    area: float
    plan_area: float               # area seen from above
    centroid: tuple[float, float, float]
    z_min: float                   # metres above ground_z
    z_max: float
    pitch_deg: float               # angle of the plane to the horizontal (0 flat, 90 wall)
    azimuth_deg: float | None      # roof: direction it rises toward; wall: direction it faces
    #                                (degrees clockwise from +y north; None when flat)
    inverted_faces: list[int] = field(default_factory=list)   # wound against the majority
    neighbors: list[str] = field(default_factory=list)
    component: str = ""
    step: bool = False             # wall whose foot is above the ground (a roof step)


@dataclass
class Feature:
    id: str
    kind: str                      # ridge | hip | valley | eave | step_base | corner | base | crease
    surfaces: tuple[str, str]
    vertices: list[int]            # ordered chain of welded vertex ids
    closed: bool
    length: float
    z_min: float                   # metres above ground_z
    z_max: float


@dataclass
class Hole:
    id: str
    vertices: list[int]            # ordered chain of welded vertex ids
    closed: bool                   # a loop (False: an open run the model could not close)
    perimeter: float
    area: float                    # smallest area of a triangulation of the loop on its own corners
    width: float                   # 2 * area / perimeter: small for a crack
    centroid: tuple[float, float, float]
    surfaces: list[str]            # surfaces that border it
    faces: list[int]               # faces that border it


@dataclass
class Component:
    id: str
    faces: list[int]
    area: float
    closed: bool                   # no open edge and no edge used by more than two faces
    volume: float                  # signed; negative when it is wound inside out
    bbox: tuple[float, float, float, float, float, float]


@dataclass
class SurfaceModel:
    mesh: Mesh                     # the welded copy the ids below refer to
    ground_z: float
    V: np.ndarray                  # (n, 3) welded vertices
    F: np.ndarray                  # (m, 3) faces in welded vertex ids, same order as the source mesh
    face_normal: np.ndarray        # (m, 3) unit normals (zero for degenerate faces)
    face_area: np.ndarray          # (m,)
    face_surface: list[str | None]  # surface id per face (None for degenerate faces)
    surfaces: dict[str, Surface]
    features: dict[str, Feature]
    holes: dict[str, Hole]
    components: dict[str, Component]
    nonmanifold_edges: list[tuple[int, int, list[int]]]   # (u, v, faces) used by more than two faces
    degenerate_faces: list[int]
    params: SurfaceParams

    def roofs(self) -> list[Surface]:
        return [s for s in self.surfaces.values() if s.kind == "roof"]

    def walls(self) -> list[Surface]:
        return [s for s in self.surfaces.values() if s.kind == "wall"]

    def plane_z(self, sid: str, x: float, y: float) -> float | None:
        """Height of the plane of surface `sid` at (x, y); None for a vertical plane."""
        s = self.surfaces[sid]
        if abs(s.normal[2]) < 1e-9:
            return None
        return (s.d - s.normal[0] * x - s.normal[1] * y) / s.normal[2]

    def describe_surface(self, sid: str) -> str:
        s = self.surfaces[sid]
        bits = [f"{sid} {s.kind}", f"area {s.area:.1f} m2", f"z {s.z_min:.1f}-{s.z_max:.1f} m"]
        if s.kind == "roof":
            bits.append("flat" if s.azimuth_deg is None else
                        f"pitch {s.pitch_deg:.0f} deg rising toward {s.azimuth_deg:.0f} deg")
        elif s.kind == "wall":
            lean = 90.0 - s.pitch_deg
            bits.append(f"faces {s.azimuth_deg:.0f} deg" + (f", leans {lean:.1f} deg" if lean > 0.5 else ""))
            if s.step:
                bits.append("step wall")
        if s.inverted_faces:
            bits.append(f"{len(s.inverted_faces)} of {len(s.faces)} faces wound inward")
        if s.neighbors:
            bits.append("borders " + ", ".join(s.neighbors[:8]))
        return "; ".join(bits)

    def describe_feature(self, fid: str) -> str:
        f = self.features[fid]
        a, b = self.V[f.vertices[0]], self.V[f.vertices[-1]]
        g = self.ground_z
        return (f"{fid} {f.kind} between {f.surfaces[0]} and {f.surfaces[1]}; {f.length:.1f} m; "
                f"from ({a[0]:.1f}, {a[1]:.1f}, z {a[2] - g:.1f}) to ({b[0]:.1f}, {b[1]:.1f}, z {b[2] - g:.1f}); "
                f"z {f.z_min:.1f}-{f.z_max:.1f} m")

    def describe_hole(self, hid: str) -> str:
        h = self.holes[hid]
        c = h.centroid
        return (f"{hid} {'hole' if h.closed else 'open run'}: {len(h.vertices)} edges, perimeter {h.perimeter:.1f} m, "
                f"area {h.area:.2f} m2, mean width {h.width:.2f} m, centre ({c[0]:.1f}, {c[1]:.1f}, "
                f"z {c[2] - self.ground_z:.1f}); bordered by {', '.join(h.surfaces) or 'no surface'}")


# --- construction ------------------------------------------------------------------------

def weld(mesh: Mesh, tol: float = 1e-4) -> Mesh:
    """Copy with vertices that are equal at `tol` merged. Faces keep their order; no vertex moves
    by more than the rounding of the OBJ writer."""
    if not mesh.vertices:
        return Mesh()
    v = np.asarray(mesh.vertices, dtype=float)
    keys = np.round(v / tol).astype(np.int64)
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    order = np.argsort(first)                      # keep the original vertex order
    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.arange(len(order))
    verts = [tuple(float(c) for c in v[first[i]]) for i in order]
    faces = [tuple(int(rank[inverse[i]]) for i in f) for f in mesh.faces]
    return Mesh(verts, faces)


def _edge_key(u: int, v: int) -> tuple[int, int]:
    return (u, v) if u < v else (v, u)


def _azimuth(dx: float, dy: float) -> float:
    return math.degrees(math.atan2(dx, dy)) % 360.0


def _chains(edges: list[tuple[int, int]]) -> list[tuple[list[int], bool]]:
    """Group undirected edges into vertex chains: (ordered vertex ids, closed). Chains break at
    vertices where more than two of the edges meet."""
    adj = defaultdict(list)
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    left = {_edge_key(u, v) for u, v in edges}
    chains = []

    def walk(start: int, nxt: int) -> list[int]:
        chain = [start, nxt]
        left.discard(_edge_key(start, nxt))
        while len(adj[chain[-1]]) == 2 and chain[-1] != start:
            a, b = adj[chain[-1]]
            step = a if a != chain[-2] else b
            if _edge_key(chain[-1], step) not in left:
                break
            left.discard(_edge_key(chain[-1], step))
            chain.append(step)
        return chain

    for v in sorted(adj):                          # open chains first, from their end points
        if len(adj[v]) != 2:
            for w in sorted(adj[v]):
                if _edge_key(v, w) in left:
                    chains.append((walk(v, w), False))
    for u, v in sorted(left.copy()):               # what is left are closed loops
        if _edge_key(u, v) in left:
            chain = walk(u, v)
            closed = chain[0] == chain[-1]
            chains.append((chain[:-1] if closed else chain, closed))
    return chains


def build_model(mesh: Mesh, ground_z: float = 0.0, params: SurfaceParams = SurfaceParams()) -> SurfaceModel:
    welded = weld(mesh, params.weld_m)
    V = np.asarray(welded.vertices, dtype=float).reshape(-1, 3)
    F = np.asarray(welded.faces, dtype=np.int64).reshape(-1, 3)
    m = len(F)
    tri = V[F] if m else np.zeros((0, 3, 3))
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    norm = np.linalg.norm(cross, axis=1)
    area = 0.5 * norm
    longest = np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2).max(axis=1) if m else np.zeros(0)
    degenerate = (F[:, 0] == F[:, 1]) | (F[:, 1] == F[:, 2]) | (F[:, 2] == F[:, 0]) | (norm <= 1e-9 * np.maximum(longest, 1e-9) ** 2 + 1e-12)
    normal = np.zeros((m, 3))
    ok = ~degenerate
    normal[ok] = cross[ok] / norm[ok][:, None]

    edge_faces = defaultdict(list)
    for fi in range(m):
        if degenerate[fi]:
            continue
        a, b, c = (int(x) for x in F[fi])
        for u, v in ((a, b), (b, c), (c, a)):
            edge_faces[_edge_key(u, v)].append(fi)

    # --- planar surfaces: grow from the largest face across shared edges ---
    cos_tol = math.cos(math.radians(params.angle_deg))
    label = np.full(m, -1)
    groups: list[list[int]] = []
    neighbors_of = defaultdict(set)
    for (u, v), fs in edge_faces.items():
        for f in fs:
            neighbors_of[f].update(x for x in fs if x != f)
    for seed in np.argsort(-area):
        seed = int(seed)
        if degenerate[seed] or label[seed] >= 0:
            continue
        gid = len(groups)
        n0, p0 = normal[seed], tri[seed].mean(axis=0)
        label[seed] = gid
        group, stack = [seed], [seed]
        while stack:
            f = stack.pop()
            for g in neighbors_of[f]:
                if label[g] >= 0:
                    continue
                if abs(float(normal[g] @ n0)) < cos_tol:
                    continue
                if np.abs((tri[g] - p0) @ n0).max() > params.offset_m:
                    continue
                label[g] = gid
                group.append(g)
                stack.append(g)
        groups.append(group)

    directed = defaultdict(list)                   # directed edge -> faces that run along it
    for fi in range(m):
        if not degenerate[fi]:
            a, b, c = (int(x) for x in F[fi])
            for e in ((a, b), (b, c), (c, a)):
                directed[e].append(fi)

    # --- components (through edges) ---
    comp = np.full(m, -1)
    comp_faces: list[list[int]] = []
    for start in range(m):
        if degenerate[start] or comp[start] >= 0:
            continue
        cid = len(comp_faces)
        comp[start] = cid
        members, stack = [start], [start]
        while stack:
            f = stack.pop()
            for g in neighbors_of[f]:
                if comp[g] < 0:
                    comp[g] = cid
                    members.append(g)
                    stack.append(g)
        comp_faces.append(members)
    comp_order = sorted(range(len(comp_faces)), key=lambda c: -float(area[comp_faces[c]].sum()))
    comp_name = {c: f"C{i + 1}" for i, c in enumerate(comp_order)}
    components = {}
    for c in comp_order:
        fs = sorted(comp_faces[c])
        edges = defaultdict(int)
        for f in fs:
            a, b, cc = (int(x) for x in F[f])
            for u, v in ((a, b), (b, cc), (cc, a)):
                edges[_edge_key(u, v)] += 1
        closed = all(n == 2 for n in edges.values())
        pts = tri[fs]
        centre = pts.reshape(-1, 3).mean(axis=0)
        vol = float(np.einsum("ij,ij->i", pts[:, 0] - centre, np.cross(pts[:, 1] - centre, pts[:, 2] - centre)).sum() / 6.0)
        lo, hi = pts.reshape(-1, 3).min(axis=0), pts.reshape(-1, 3).max(axis=0)
        components[comp_name[c]] = Component(comp_name[c], fs, float(area[fs].sum()), closed, vol,
                                             tuple(float(x) for x in (*lo, *hi)))

    # --- surface records ---
    z_low = float(V[:, 2].min()) if len(V) else ground_z
    raw = []
    for group in groups:
        fs = np.asarray(sorted(group))
        a = area[fs]
        ref = normal[fs[np.argmax(a)]]
        sign = np.where(normal[fs] @ ref >= 0, 1.0, -1.0)
        n = (normal[fs] * (a * sign)[:, None]).sum(axis=0)
        # majority winding: the side that carries more area; on a tie, the side wound like the
        # faces of other surfaces across the shared edges
        up, down = float(a[sign > 0].sum()), float(a[sign < 0].sum())
        if down > up * (1 + 1e-9) or (abs(up - down) <= 1e-9 * max(up, down) and
                                      _agreement(F, fs[sign < 0], label, directed) > _agreement(F, fs[sign > 0], label, directed)):
            n, sign = -n, -sign
        n = n / max(np.linalg.norm(n), 1e-12)
        verts = np.unique(F[fs])
        centroid = (tri[fs].mean(axis=1) * a[:, None]).sum(axis=0) / max(float(a.sum()), 1e-12)
        d = float(n @ centroid)
        zs = V[verts, 2]
        if abs(n[2]) < params.wall_nz:
            kind = "wall"
        elif n[2] > 0:
            kind = "roof"
        else:
            kind = "ground" if float(zs.max()) - z_low <= params.ground_m else "under"
        pitch = math.degrees(math.acos(min(1.0, abs(float(n[2])))))
        horiz = math.hypot(n[0], n[1])
        if kind == "wall":
            az = _azimuth(n[0], n[1]) if horiz > 1e-9 else None
        else:
            az = _azimuth(-n[0], -n[1]) if pitch > 1.0 else None
        raw.append(dict(kind=kind, faces=[int(f) for f in fs], vertices=[int(v) for v in verts],
                        normal=tuple(float(x) for x in n), d=d, area=float(a.sum()),
                        plan_area=float((a * np.abs(normal[fs, 2])).sum()),
                        centroid=tuple(float(x) for x in centroid),
                        z_min=float(zs.min()) - ground_z, z_max=float(zs.max()) - ground_z,
                        pitch_deg=pitch, azimuth_deg=az,
                        inverted_faces=[int(f) for f in fs[sign < 0]],
                        component=comp_name[int(comp[fs[0]])]))
    prefix = {"roof": "R", "wall": "W", "ground": "G", "under": "U"}
    surfaces: dict[str, Surface] = {}
    name_of_group = {}
    counters = defaultdict(int)
    for gi in sorted(range(len(raw)), key=lambda i: -raw[i]["area"]):
        r = raw[gi]
        counters[r["kind"]] += 1
        sid = f"{prefix[r['kind']]}{counters[r['kind']]}"
        name_of_group[gi] = sid
        surfaces[sid] = Surface(id=sid, **r)
    face_surface: list[str | None] = [name_of_group[int(g)] if g >= 0 else None for g in label]

    # --- edges: features between surfaces, holes, non-manifold edges ---
    between = defaultdict(list)
    open_edges, nonmanifold = [], []
    for (u, v), fs in edge_faces.items():
        if len(fs) == 1:
            open_edges.append((u, v))
        elif len(fs) > 2:
            nonmanifold.append((u, v, sorted(fs)))
        else:
            a, b = face_surface[fs[0]], face_surface[fs[1]]
            if a != b:
                between[tuple(sorted((a, b), key=_sid_key))].append((u, v, fs[0], fs[1]))
    for (a, b) in between:
        if b not in surfaces[a].neighbors:
            surfaces[a].neighbors.append(b)
        if a not in surfaces[b].neighbors:
            surfaces[b].neighbors.append(a)
    for s in surfaces.values():
        s.neighbors.sort(key=_sid_key)
        if s.kind == "wall" and s.z_min > params.ground_m:
            s.step = True

    feats = []
    for (a, b), items in between.items():
        face_pair = {_edge_key(u, v): (f1, f2) for u, v, f1, f2 in items}
        for chain, closed in _chains([(u, v) for u, v, _, _ in items]):
            pts = V[chain + ([chain[0]] if closed else [])]
            length = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
            f1, f2 = face_pair[_edge_key(chain[0], chain[1])]
            kind = _feature_kind(surfaces[a], surfaces[b], V, F, normal, f1, f2, pts, params)
            feats.append(dict(kind=kind, surfaces=(a, b), vertices=[int(x) for x in chain], closed=closed,
                              length=length, z_min=float(pts[:, 2].min()) - ground_z,
                              z_max=float(pts[:, 2].max()) - ground_z))
    feats.sort(key=lambda f: -f["length"])
    features = {f"E{i + 1}": Feature(id=f"E{i + 1}", **f) for i, f in enumerate(feats)}

    holes_raw = []
    open_face = {_edge_key(u, v): edge_faces[_edge_key(u, v)][0] for u, v in open_edges}
    for chain, closed in _boundary_loops(F, edge_faces, open_edges):
        ring = chain + ([chain[0]] if closed else [])
        pts = V[ring]
        perimeter = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
        centre = V[chain].mean(axis=0)
        fan = _fill_area(V[chain]) if closed else 0.0
        faces = sorted({open_face[_edge_key(ring[i], ring[i + 1])] for i in range(len(ring) - 1)})
        holes_raw.append(dict(vertices=[int(x) for x in chain], closed=closed, perimeter=perimeter,
                              area=float(fan), width=float(2.0 * fan / perimeter) if perimeter > 0 else 0.0,
                              centroid=tuple(float(x) for x in centre),
                              surfaces=sorted({face_surface[f] for f in faces if face_surface[f]}, key=_sid_key),
                              faces=faces))
    holes_raw.sort(key=lambda h: (-h["area"], -h["perimeter"]))
    holes = {f"H{i + 1}": Hole(id=f"H{i + 1}", **h) for i, h in enumerate(holes_raw)}

    return SurfaceModel(mesh=welded, ground_z=ground_z, V=V, F=F, face_normal=normal, face_area=area,
                        face_surface=face_surface, surfaces=surfaces, features=features, holes=holes,
                        components=components, nonmanifold_edges=sorted(nonmanifold),
                        degenerate_faces=[int(i) for i in np.flatnonzero(degenerate)], params=params)


def _fill_area(p: np.ndarray, limit: int = 120) -> float:
    """Smallest area of a triangulation of the closed polygon `p` (n, 3) on its own corners
    (the measure BMQI's q_topo uses for a hole): exact for a planar loop, and small for a
    crack whose two sides run along each other, where a fan about the centroid is not."""
    n = len(p)
    if n < 3:
        return 0.0
    if n > limit:                                  # very long loops: a fan is close enough
        c = p.mean(axis=0)
        return float(0.5 * np.linalg.norm(np.cross(p - c, np.roll(p, -1, axis=0) - c), axis=1).sum())
    best = np.zeros((n, n))
    for span in range(2, n):
        i = np.arange(n - span)[:, None]
        k = i + np.arange(1, span)[None, :]
        j = i + span
        triangle = 0.5 * np.linalg.norm(np.cross(p[k] - p[i], p[j] - p[i]), axis=2)
        best[i[:, 0], j[:, 0]] = (best[i, k] + best[k, j] + triangle).min(axis=1)
    return float(best[0, n - 1])


def _boundary_loops(F, edge_faces, open_edges) -> list[tuple[list[int], bool]]:
    """Open edges as loops, each followed around the faces at its corners, so two holes that
    touch in one vertex stay two loops. A run that meets an edge used by more than two faces
    ends there and is reported as not closed."""
    left = {_edge_key(u, v) for u, v in open_edges}

    def step(prev: int, at: int) -> int | None:
        """Next vertex after the open edge prev-at: turn about `at` through the faces."""
        face = edge_faces[_edge_key(prev, at)][0]
        edge = _edge_key(prev, at)
        for _ in range(len(F) + 1):
            other = next(int(x) for x in F[face] if int(x) not in (edge[0], edge[1]))
            nxt = _edge_key(at, other)
            fs = edge_faces[nxt]
            if len(fs) == 1:
                return other
            if len(fs) != 2:
                return None
            face, edge = (fs[0] if fs[1] == face else fs[1]), nxt
        return None

    loops = []
    for u, v in sorted(left.copy()):
        if _edge_key(u, v) not in left:
            continue
        left.discard(_edge_key(u, v))
        chain, closed = [u, v], False
        for end in (0, 1):                     # forward, then backward from the start if still open
            while True:
                nxt = step(chain[-2], chain[-1])
                if nxt is None or _edge_key(chain[-1], nxt) not in left:
                    break
                left.discard(_edge_key(chain[-1], nxt))
                if nxt == chain[0]:
                    closed = True
                    break
                chain.append(nxt)
            if closed:
                break
            chain.reverse()
        loops += [(part, True) for part in _split_at_repeats(chain)] if closed else [(chain, False)]
    return loops


def _split_at_repeats(loop: list[int]) -> list[list[int]]:
    """A closed loop that passes one vertex twice is two holes touching there: cut it apart."""
    seen: dict[int, int] = {}
    for i, v in enumerate(loop):
        if v in seen:
            j = seen[v]
            return _split_at_repeats(loop[j:i]) + _split_at_repeats(loop[:j] + loop[i:])
        seen[v] = i
    return [loop] if len(loop) >= 3 else []


def _agreement(F, faces, label, directed) -> int:
    """Edges on which `faces` are wound consistently with a face of another surface (the two
    run along the shared edge in opposite directions)."""
    n = 0
    for f in faces:
        a, b, c = (int(x) for x in F[f])
        for u, v in ((a, b), (b, c), (c, a)):
            n += sum(1 for g in directed.get((v, u), ()) if label[g] != label[f])
    return n


def _sid_key(sid: str) -> tuple[str, int]:
    return sid[0], int(sid[1:])


def _feature_kind(sa: Surface, sb: Surface, V, F, normal, f1: int, f2: int, pts, params: SurfaceParams) -> str:
    kinds = {sa.kind, sb.kind}
    if kinds == {"roof"}:
        # convex when the far corner of one face lies behind the plane of the other
        shared = set(int(x) for x in F[f1]) & set(int(x) for x in F[f2])
        far = [int(x) for x in F[f2] if int(x) not in shared]
        p_edge = V[next(iter(shared))]
        n1 = normal[f1] if normal[f1][2] >= 0 else -normal[f1]
        side = float(n1 @ (V[far[0]] - p_edge)) if far else 0.0
        if abs(side) < 1e-6:
            return "crease"
        if side > 0:
            return "valley"
        return "ridge" if float(np.ptp(pts[:, 2])) <= params.level_m else "hip"
    if kinds == {"roof", "wall"}:
        roof, wall = (sa, sb) if sa.kind == "roof" else (sb, sa)
        return "eave" if wall.centroid[2] <= float(pts[:, 2].mean()) else "step_base"
    if kinds == {"wall"}:
        return "corner"
    if "ground" in kinds and "wall" in kinds:
        return "base"
    return "crease"


def touched_surfaces(model: SurfaceModel, faces) -> list[str]:
    return sorted({model.face_surface[f] for f in faces if model.face_surface[f]}, key=_sid_key)
