"""Local fixes: one named edit on the current mesh, carried out exactly as asked.

The LLM picks an action, its target (an id of the surface model) and its numbers. This
module validates them, edits the mesh and reports what changed. It decides nothing itself:
whatever cannot be done as asked is a FixError, and its message goes back to the LLM.

Most actions change the plane of one or more surfaces and then re-solve vertex positions
(`resolve`): every vertex of an edited surface goes where the planes of all surfaces around
it meet. Faces and indices stay as they are, so neighbouring surfaces stay attached. A wall
plane is vertical, hence an eave corner (two walls and a roof) keeps x, y and only changes z.

Surface, feature, hole and component ids, face indices and vertex ids are those of the
SurfaceModel (its welded mesh). The result is a new Mesh; the model is not modified.
Heights from the LLM (height_m, z_m) are metres above ground_z. numpy + stdlib only.
"""
import math
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from .mesh import Mesh
from .surfaces import Surface, SurfaceModel

LOCAL_ACTIONS = ("close_hole", "refit_plane", "set_plane", "set_edge_height", "snap_wall",
                 "straighten_wall", "merge_surfaces", "remove_part", "remove_faces", "flip_faces", "clean")

LAM = 1e-8                 # pull toward the old position; it only decides what the planes leave free
MOVED_M = 1e-6             # a vertex that moves less than this did not move
MAX_PITCH_DEG = 80.0
MAX_HEIGHT_M = 500.0
MAX_STITCH_M = 1.0
MAX_SNAP_TURN_DEG = 45.0   # snap_wall: a wall and a footprint edge further apart than this do not match
MIN_SAMPLES = 6
THIN_M = 0.05              # samples spread less than this across their long axis lie on one line
PINNED_WEIGHT = 10.0
COLLINEAR_M = 1e-4         # the weld precision of the surface model
EDGE_KINDS = ("ridge", "hip", "valley", "eave", "step_base")


class FixError(ValueError):
    """The edit cannot be carried out as asked. The message is shown to the LLM: state the
    constraint neutrally, never recommend an option."""


@dataclass
class FixResult:
    mesh: Mesh          # the edited mesh (new object; the model and its mesh are not modified)
    notes: list[str]    # short LLM-readable lines on what changed, with numbers
    touched: list[str]  # ids of surfaces whose faces or vertices changed


def apply_local_fix(model: SurfaceModel, action: dict, building: dict) -> FixResult:
    name = action.get("action")
    if name not in LOCAL_ACTIONS:
        raise FixError(f"unknown action {name!r}; the local actions are {', '.join(LOCAL_ACTIONS)}")
    if not len(model.F):
        raise FixError("the mesh has no faces")
    edit = _Edit(model)
    _HANDLERS[name](edit, action.get("target"), action.get("params") or {}, building)
    return edit.result()


def resolve(model: SurfaceModel, new_planes: dict, pinned: dict | None = None,
            attach: dict | None = None) -> np.ndarray:
    """Vertex positions after the surfaces in `new_planes` {sid: (unit normal, d)} change plane.

    Each vertex of an edited surface minimises sum_s (n_s . x - d_s)^2 + LAM |x - x_old|^2 over
    the planes of all surfaces that use it. Three independent planes: their meeting point. Two:
    the point of their line closest to the old position. One: the orthogonal projection.
    `pinned` {vid: xyz} vertices take the given position. `attach` {vid: sid} vertices are
    solved too, with the plane of `sid` added to their own (close_hole by extend)."""
    pinned, attach = pinned or {}, attach or {}
    planes = {sid: (np.asarray(s.normal, dtype=float), float(s.d)) for sid, s in model.surfaces.items()}
    planes.update({sid: (np.asarray(n, dtype=float), float(d)) for sid, (n, d) in new_planes.items()})
    incident = _incident(model)
    V = model.V.copy()
    todo = {v for sid in new_planes for v in model.surfaces[sid].vertices} | set(attach)
    for v in sorted(todo - set(pinned)):
        sids = sorted(incident[v] | ({attach[v]} if v in attach else set()))
        N = np.array([planes[s][0] for s in sids]).reshape(-1, 3)
        gap = np.array([planes[s][1] for s in sids]) - N @ V[v]
        # solved for the step, not the position: what the planes leave free stays exactly put
        V[v] += np.linalg.solve(N.T @ N + LAM * np.eye(3), N.T @ gap)
    for v, xyz in pinned.items():
        V[v] = xyz
    step = np.linalg.norm(V - model.V, axis=1)
    limit = max(5.0, 0.5 * float(np.linalg.norm(np.ptp(model.V, axis=0))))
    if len(step) and step.max() > limit:
        x, y, z = model.V[int(step.argmax())]
        raise FixError(f"the requested planes do not meet near the current surface: the vertex at ({x:.1f}, {y:.1f}, "
                       f"z {z - model.ground_z:.1f}) would move {step.max():.1f} m (limit {limit:.1f} m)")
    return V


# --- working state -------------------------------------------------------------------------

class _Edit:
    """Vertices and faces being edited (welded ids of the model), with the notes so far."""

    def __init__(self, model: SurfaceModel):
        self.model = model
        self.V = model.V.copy()
        self.F = [tuple(int(v) for v in f) for f in model.F]
        self.notes: list[str] = []
        self.touched: set[str] = set()

    def move(self, planes: dict, pinned: dict | None = None, attach: dict | None = None,
             must_move: bool = True) -> np.ndarray:
        """Re-solve for new planes; notes how many vertices moved. Returns the move per vertex."""
        m, pinned = self.model, pinned or {}
        self.V = resolve(m, planes, pinned, attach)
        step = np.linalg.norm(self.V - m.V, axis=1)
        moved = np.flatnonzero(step > MOVED_M)
        if must_move and not len(moved):
            raise FixError("nothing to do: no vertex moves, the mesh already is as requested")
        self.notes.append(f"{len(moved)} vertices moved, largest move {step.max():.3f} m" if len(moved)
                          else "no vertex moved")
        for sid, (n, d) in planes.items():     # more planes at a vertex than can meet in one point
            free = [v for v in m.surfaces[sid].vertices if v not in pinned]
            off = np.abs(self.V[free] @ np.asarray(n) - d) if free else np.zeros(0)
            if (off > 1e-3).any():
                self.notes.append(f"{sid}: {int((off > 1e-3).sum())} of its vertices stay up to {off.max():.2f} m "
                                  "off the new plane, held by their other surfaces")
        incident = _incident(m)
        self.touched |= set(planes) | {sid for v in moved for sid in incident[int(v)]}
        return step

    def drop(self, faces) -> None:
        gone = set(faces)
        self.touched |= {self.model.face_surface[f] for f in gone if self.model.face_surface[f]}
        self.F = [f for i, f in enumerate(self.F) if i not in gone]

    def result(self) -> FixResult:
        if not self.F:
            raise FixError("the edit would leave the mesh without faces")
        used = sorted({v for f in self.F for v in f})      # drop vertices no face uses
        index = {v: i for i, v in enumerate(used)}
        mesh = Mesh([tuple(float(c) for c in self.V[v]) for v in used],
                    [tuple(index[v] for v in f) for f in self.F])
        return FixResult(mesh, self.notes, sorted(self.touched, key=lambda s: (s[0], int(s[1:]))))


# --- parameters and targets ----------------------------------------------------------------

def _need(params: dict, key: str):
    if params.get(key) is None:
        raise FixError(f"params.{key} is required for this action")
    return params[key]


def _number(params: dict, key: str, lo: float = -math.inf, hi: float = math.inf, above_lo: bool = False) -> float:
    v = _need(params, key)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise FixError(f"params.{key} must be a number, got {v!r}")
    if not lo <= v <= hi or (above_lo and v == lo):
        raise FixError(f"params.{key} = {v:g} is outside {'(' if above_lo else '['}{lo:g}, {hi:g}]")
    return float(v)


def _optional(params: dict, key: str, lo: float = -math.inf, hi: float = math.inf) -> float | None:
    return None if params.get(key) is None else _number(params, key, lo, hi)


def _target(table: dict, tid, what: str):
    if not isinstance(tid, str) or tid not in table:
        ids = list(table)
        known = ", ".join(ids[:12]) + (", ..." if len(ids) > 12 else "") if ids else "none"
        raise FixError(f"{tid!r} is not a {what} of this mesh ({what} ids: {known})")
    return table[tid]


def _surface(model: SurfaceModel, tid, kind: str) -> Surface:
    s = _target(model.surfaces, tid, "surface")
    if s.kind != kind:
        raise FixError(f"{s.id} is a {s.kind} surface; this action takes a {kind} surface")
    return s


# --- geometry helpers ----------------------------------------------------------------------

def _key(u: int, v: int) -> tuple[int, int]:
    return (u, v) if u < v else (v, u)


def _edges(face) -> tuple:
    a, b, c = face
    return (a, b), (b, c), (c, a)


def _incident(model: SurfaceModel) -> dict:
    """Welded vertex id -> ids of the surfaces whose faces use it."""
    out = defaultdict(set)
    for fi, sid in enumerate(model.face_surface):
        if sid is not None:
            for v in model.F[fi]:
                out[int(v)].add(sid)
    return out


def _fit_roof(P: np.ndarray, w=None) -> tuple[np.ndarray, float]:
    """Weighted least-squares plane z = a x + b y + c, as (unit normal pointing up, d)."""
    w = np.ones(len(P)) if w is None else np.asarray(w, dtype=float)
    centre = (P * w[:, None]).sum(axis=0) / w.sum()
    Q = (P - centre) * np.sqrt(w)[:, None]
    (a, b), *_ = np.linalg.lstsq(Q[:, :2], Q[:, 2], rcond=None)
    n = np.array([-a, -b, 1.0]) / math.sqrt(a * a + b * b + 1.0)
    return n, float(n @ centre)


def _fit_wall(P: np.ndarray, w, like: np.ndarray) -> tuple[np.ndarray, float]:
    """Weighted least-squares vertical plane, its normal on the side of `like`."""
    w = np.asarray(w, dtype=float)
    centre = (P * w[:, None]).sum(axis=0) / w.sum()
    across = np.linalg.svd((P - centre)[:, :2] * np.sqrt(w)[:, None], full_matrices=False)[2][-1]
    n = np.array([across[0], across[1], 0.0])
    n = -n if n @ like < 0 else n
    return n, float(n @ centre)


def _roof_text(n, d: float, x: float, y: float, ground_z: float) -> str:
    pitch = math.degrees(math.acos(min(1.0, abs(float(n[2])))))
    rises = f" rising toward {math.degrees(math.atan2(-n[0], -n[1])) % 360.0:.0f} deg" if pitch > 0.05 else ""
    return f"pitch {pitch:.1f} deg{rises}, {(d - n[0] * x - n[1] * y) / n[2] - ground_z:.2f} m above ground at its centroid"


def _thin(xy: np.ndarray) -> bool:
    return float(np.linalg.svd(xy - xy.mean(axis=0), compute_uv=False)[-1]) / math.sqrt(len(xy)) < THIN_M


def _in_plan(xy: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """Which points (k, 2) lie in the plan projection of a triangle (3, 3)."""
    (ax, ay), (bx, by), (cx, cy) = tri[:, :2]
    if abs((bx - ax) * (cy - ay) - (by - ay) * (cx - ax)) < 1e-9:
        return np.zeros(len(xy), dtype=bool)               # vertical face: no plan area
    side = np.stack([(qx - px) * (xy[:, 1] - py) - (qy - py) * (xy[:, 0] - px)
                     for (px, py), (qx, qy) in (((ax, ay), (bx, by)), ((bx, by), (cx, cy)), ((cx, cy), (ax, ay)))])
    return (side >= -1e-9).all(axis=0) | (side <= 1e-9).all(axis=0)


def _simple_loops(loop: list) -> list:
    """A loop that passes a vertex twice (two openings that meet in a point), as loops that do not."""
    at = {}
    for j, v in enumerate(loop):
        if v in at:
            return _simple_loops(loop[at[v]:j]) + _simple_loops(loop[:at[v]] + loop[j:])
        at[v] = j
    return [loop]


def _triangulate(V: np.ndarray, loop: list, existing=frozenset(), flank=None) -> tuple[list, bool]:
    """Ear clipping of a closed vertex loop in its best-fit plane; triangles are wound like the
    loop. The first pass takes only ears that hold no other loop vertex, border included, and
    whose diagonal is not in `existing` (edge keys the mesh already has). Returns (triangles,
    clean); clean is False when that pass could not finish (a loop that is not a simple polygon
    in the plane) and the rest was closed with looser ears, then a fan.
    `flank` {edge key: unit normal of the face across that loop edge}: of the possible ears the
    one most nearly in the plane of a neighbour goes first, so a loop over a ridge or an eave is
    filled along that edge and not across it. On a flat loop that is the first ear found."""
    P = V[loop] - V[loop].mean(axis=0)
    n = np.cross(P, np.roll(P, -1, axis=0)).sum(axis=0)      # twice the area vector of the loop
    size = float(np.ptp(P, axis=0).max()) or 1.0
    eps = 1e-9 * size * size
    idx, tris, clean, flank = list(range(len(loop))), [], False, dict(flank or {})
    if np.linalg.norm(n) > eps:
        n = n / np.linalg.norm(n)
        u = np.cross(n, np.eye(3)[int(np.argmin(np.abs(n)))])
        u /= np.linalg.norm(u)
        Q = P @ np.array([u, np.cross(n, u)]).T

        def turn(a, b, q):                                   # q: one index or an array of them
            return (Q[b, 0] - Q[a, 0]) * (Q[q, 1] - Q[a, 1]) - (Q[b, 1] - Q[a, 1]) * (Q[q, 0] - Q[a, 0])

        def corner(k):
            return idx[k - 1], idx[k], idx[(k + 1) % len(idx)]

        def ear(k, strict):
            a, b, c = corner(k)
            if turn(a, b, c) <= eps or (strict and _key(loop[a], loop[c]) in existing):
                return False                                 # reflex or flat corner, or an edge twice
            q = np.array([i for i in idx if i not in (a, b, c)])
            inside = np.minimum(np.minimum(turn(a, b, q), turn(b, c, q)), turn(c, a, q))
            return not (inside > (-eps if strict else eps)).any()

        def normal(a, b, c):
            m = np.cross(P[b] - P[a], P[c] - P[a])
            return m / max(float(np.linalg.norm(m)), 1e-12)

        def fit(k):
            a, b, c = corner(k)
            m = normal(a, b, c)
            along = sorted(round(float(m @ flank.get(_key(loop[u], loop[v]), m)), 6) for u, v in ((a, b), (b, c)))
            return along[1], along[0]                        # in the plane of one neighbour first

        for strict in (True, False):
            while len(idx) > 3:
                ears = [k for k in range(len(idx)) if ear(k, strict)]
                if not ears:
                    break
                a, b, c = corner(max(ears, key=fit))
                flank[_key(loop[a], loop[c])] = normal(a, b, c)
                tris.append((a, b, c))
                idx.remove(b)
            if strict:
                clean = len(idx) == 3 and bool(turn(*idx) > eps)
    while len(idx) > 3:
        tris.append((idx[0], idx[1], idx[2]))
        del idx[1]
    tris.append(tuple(idx))
    return [tuple(loop[i] for i in t) for t in tris], clean


# --- actions -------------------------------------------------------------------------------

def _close_hole(e: _Edit, target, p: dict, building: dict) -> None:
    hole = _target(e.model.holes, target, "hole")
    if not hole.closed:
        raise FixError(f"{hole.id} is an open run, not a closed loop; close_hole takes a closed loop")
    by = p.get("by")
    if by not in ("patch", "extend", "stitch"):
        raise FixError(f"params.by must be patch, extend or stitch for close_hole, got {by!r}")
    if by == "stitch":
        return _stitch(e, hole, _number(p, "tolerance_m", 0.0, MAX_STITCH_M, above_lo=True))
    if by == "extend":
        sid = _need(p, "surface")
        if sid not in hole.surfaces:
            raise FixError(f"params.surface {sid!r} does not border {hole.id}; it is bordered by "
                           f"{', '.join(hole.surfaces) or 'no surface'}")
        s = e.model.surfaces[sid]
        step = e.move({}, attach={v: sid for v in hole.vertices}, must_move=False)[hole.vertices]
        off = np.abs(e.V[hole.vertices] @ np.asarray(s.normal) - s.d)
        e.notes[-1] = (f"{hole.id}: {int((step > MOVED_M).sum())} of {len(step)} loop vertices moved toward the plane "
                       f"of {sid}, largest move {step.max():.3f} m; "
                       + (f"{int((off > 1e-3).sum())} stay up to {off.max():.2f} m off it, held by their other surfaces"
                          if (off > 1e-3).any() else "all lie on it"))
    loop = list(hole.vertices)
    # the patch runs against the faces that border it: where one uses u->v, the patch uses v->u
    directed = {uv for f in e.F for uv in _edges(f)}
    if 2 * sum((loop[i - 1], loop[i]) in directed for i in range(len(loop))) > len(loop):
        loop.reverse()
    existing = {_key(*uv) for uv in directed}
    flank = {}                                             # outward normal of the face across each loop edge
    for f in hole.faces:
        a, b, c = e.F[f]
        nf = np.cross(e.V[b] - e.V[a], e.V[c] - e.V[a])
        nf /= max(float(np.linalg.norm(nf)), 1e-12)
        for i in range(len(loop)):
            if (loop[i], loop[i - 1]) in _edges(e.F[f]):
                flank[_key(loop[i - 1], loop[i])] = nf
            elif (loop[i - 1], loop[i]) in _edges(e.F[f]):   # a face wound against the others
                flank[_key(loop[i - 1], loop[i])] = -nf
    tris = [t for part in _simple_loops(loop) if len(part) >= 3
            for t in _triangulate(e.V, part, existing, flank)[0]]
    if not tris:
        raise FixError(f"{hole.id} has {len(loop)} vertices; a patch needs a loop of at least 3")
    T = e.V[np.asarray(tris)]
    area = 0.5 * float(np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1).sum())
    e.F += tris
    e.touched |= set(hole.surfaces)
    e.notes.append(f"{hole.id} patched with {len(tris)} new faces, {area:.2f} m2")


def _stitch(e: _Edit, hole, tol: float) -> None:
    loop = sorted(set(hole.vertices))
    D = np.linalg.norm(e.V[loop][:, None] - e.V[loop][None], axis=2)
    np.fill_diagonal(D, np.inf)
    if D.min() > tol:
        raise FixError(f"no two vertices of {hole.id} are within {tol:g} m of each other; "
                       f"the closest pair is {D.min():.3f} m apart")
    parent = list(range(len(loop)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in zip(*np.nonzero(D <= tol)):
        parent[find(int(i))] = find(int(j))
    groups = defaultdict(list)
    for i, v in enumerate(loop):
        groups[find(i)].append(v)
    groups = [g for g in groups.values() if len(g) > 1]
    remap = {}
    for g in groups:
        e.V[g[0]] = e.V[g].mean(axis=0)
        remap.update({v: g[0] for v in g[1:]})

    merged = {v for g in groups for v in g}
    seen = {frozenset(f) for f in e.F if not merged & set(f)}
    keep, dropped = [], 0
    for fi, f in enumerate(e.F):
        g = tuple(remap.get(v, v) for v in f)
        if merged & set(f):
            e.touched |= {e.model.face_surface[fi]} - {None}
            if len(set(g)) < 3 or frozenset(g) in seen:    # became degenerate or a duplicate
                dropped += 1
                continue
            seen.add(frozenset(g))
        keep.append(g)
    e.F = keep
    uses = Counter(_key(*uv) for f in keep for uv in _edges(f))
    ring = [remap.get(v, v) for v in hole.vertices]
    still = sum(1 for uv in {_key(ring[i - 1], ring[i]) for i in range(len(ring))} if uses[uv] == 1)
    e.notes.append(f"{hole.id}: {len(merged)} loop vertices within {tol:g} m merged into {len(groups)}, "
                   f"{dropped} faces dropped; {still} open edges of this loop remain")


def _refit_plane(e: _Edit, target, p: dict, building: dict) -> None:
    m = e.model
    s = _surface(m, target, "roof")
    try:
        S = np.asarray(building.get("dsm_samples") or [], dtype=float).reshape(-1, 3)
    except (TypeError, ValueError):
        raise FixError("dsm_samples of this building are not [x, y, z] rows") from None
    if not len(S):
        raise FixError("this building has no dsm_samples; refit_plane fits a plane to them")
    inside = np.zeros(len(S), dtype=bool)
    for f in s.faces:
        inside |= _in_plan(S[:, :2], m.V[m.F[f]])
    where = f"inside {s.id}"
    bounds = p.get("bounds")
    if bounds is not None:
        ok = (isinstance(bounds, (list, tuple)) and len(bounds) == 4
              and all(isinstance(b, (int, float)) and not isinstance(b, bool) and math.isfinite(b) for b in bounds))
        if not ok or bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
            raise FixError(f"params.bounds must be [xmin, ymin, xmax, ymax] with xmin < xmax and ymin < ymax, got {bounds!r}")
        inside &= ((S[:, 0] >= bounds[0]) & (S[:, 0] <= bounds[2]) & (S[:, 1] >= bounds[1]) & (S[:, 1] <= bounds[3]))
        where += " and params.bounds"
    S = S[inside & np.isfinite(S).all(axis=1)]
    if len(S) < MIN_SAMPLES or _thin(S[:, :2]):
        raise FixError(f"refit_plane needs at least {MIN_SAMPLES} dsm_samples that span an area {where}; "
                       f"found {len(S)}" + (" on one line" if len(S) >= MIN_SAMPLES else ""))
    n, d = _fit_roof(S)
    # one robust pass: a chimney or a neighbour's wall in the samples must not tilt the plane
    r = (d - S[:, :2] @ n[:2]) / n[2] - S[:, 2]
    dev = np.abs(r - np.median(r))
    keep = dev <= max(2.5 * 1.4826 * float(np.median(dev)), 1e-6)
    found = len(S)
    if not keep.all() and keep.sum() >= MIN_SAMPLES and not _thin(S[keep, :2]):
        S = S[keep]
        n, d = _fit_roof(S)

    def rms(normal, dd):
        return float(np.sqrt(np.mean(((dd - S[:, :2] @ normal[:2]) / normal[2] - S[:, 2]) ** 2)))

    level = math.hypot(s.normal[0], s.normal[1]) <= 0.01 * abs(s.normal[2])
    mode = building.get("roof_type")
    if level and mode in ("keep", "evidence"):
        # A level surface turns pitched only on strong evidence: the tilted plane must leave at most
        # `roof_type_evidence` (half) of the height error the best level plane leaves. Roof equipment and
        # DSM noise tilt a least-squares plane without that.
        middle = float(np.median(S[:, 2]))
        flat_err = float(np.abs(S[:, 2] - middle).mean())
        tilt_err = float(np.abs((d - S[:, :2] @ n[:2]) / n[2] - S[:, 2]).mean())
        share = float(building.get("roof_type_evidence", 0.5))
        if mode == "keep" or tilt_err > share * flat_err:
            n, d = np.array([0.0, 0.0, 1.0]), middle
            e.notes.append(f"{s.id} is level and stays level, only its height was fitted (the middle of the samples): "
                           + ("the roof type is kept" if mode == "keep" else
                              f"the DSM does not show a slope clearly, a tilted plane leaves {tilt_err:.2f} m of mean "
                              f"height error against {flat_err:.2f} m for a level one (it would need {share * flat_err:.2f} m or less)"))
    old = (np.asarray(s.normal), s.d)
    e.notes.append(f"{s.id}: plane fitted to {len(S)} dsm_samples ({found} {where}, {found - len(S)} left out as "
                   f"outliers); RMS of plane - samples {rms(*old):.2f} m before, {rms(n, d):.2f} m after")
    _note_roof_change(e, s, n, d)
    e.move({s.id: (n, d)})


def _note_roof_change(e: _Edit, s: Surface, n, d: float) -> None:
    x, y, g = s.centroid[0], s.centroid[1], e.model.ground_z
    e.notes.append(f"{s.id} was: {_roof_text(s.normal, s.d, x, y, g)}; now: {_roof_text(n, d, x, y, g)}")


def _set_plane(e: _Edit, target, p: dict, building: dict) -> None:
    m = e.model
    s = _surface(m, target, "roof")
    pitch = _optional(p, "pitch_deg", 0.0, MAX_PITCH_DEG)
    azimuth = _optional(p, "azimuth_deg")
    height = _optional(p, "height_m", 0.0, MAX_HEIGHT_M)
    if pitch is None and azimuth is None and height is None:
        raise FixError("set_plane needs at least one of params.pitch_deg, params.azimuth_deg, params.height_m")
    n = np.asarray(s.normal, dtype=float)
    if pitch is not None or azimuth is not None:
        pitch = s.pitch_deg if pitch is None else pitch
        azimuth = s.azimuth_deg if azimuth is None else azimuth % 360.0
        if azimuth is None and pitch > 0:
            raise FixError(f"{s.id} is flat and has no azimuth; a pitch above 0 needs params.azimuth_deg")
        P, A = math.radians(pitch), math.radians(azimuth or 0.0)
        n = np.array([-math.sin(P) * math.sin(A), -math.sin(P) * math.cos(A), math.cos(P)])
    x, y, z = s.centroid                                   # the stored plane passes through the centroid
    d = float(n @ (x, y, z if height is None else m.ground_z + height))
    _note_roof_change(e, s, n, d)
    e.move({s.id: (n, d)})


def _set_edge_height(e: _Edit, target, p: dict, building: dict) -> None:
    m = e.model
    f = _target(m.features, target, "feature")
    if f.kind not in EDGE_KINDS:
        raise FixError(f"{f.id} is a {f.kind}; set_edge_height takes a feature of kind {', '.join(EDGE_KINDS)}")
    z_m = _number(p, "z_m", 0.0, MAX_HEIGHT_M)
    pinned = {v: (float(m.V[v][0]), float(m.V[v][1]), m.ground_z + z_m) for v in f.vertices}
    planes = {}
    for sid in f.surfaces:
        s = m.surfaces[sid]
        if s.kind == "roof":           # the roof turns about its other vertices to meet the edge
            P = np.array([pinned.get(v, m.V[v]) for v in s.vertices], dtype=float)
            planes[sid] = _fit_roof(P, [PINNED_WEIGHT if v in pinned else 1.0 for v in s.vertices])
    e.notes.append(f"{f.id} {f.kind}: z {f.z_min:.2f}-{f.z_max:.2f} m set to {z_m:.2f} m; "
                   f"re-solved {', '.join(planes)}")
    e.move(planes, pinned=pinned)


def _snap_wall(e: _Edit, target, p: dict, building: dict) -> None:
    m = e.model
    s = _surface(m, target, "wall")
    footprint = building.get("footprint") or []
    k = _need(p, "footprint_edge")
    if isinstance(k, bool) or not isinstance(k, int) or not 0 <= k < len(footprint):
        raise FixError(f"params.footprint_edge must be an integer from 0 to {len(footprint) - 1} "
                       f"(the footprint has {len(footprint)} edges), got {k!r}")
    a = np.asarray(footprint[k], dtype=float)[:2]
    b = np.asarray(footprint[(k + 1) % len(footprint)], dtype=float)[:2]
    length = float(np.linalg.norm(b - a))
    if length < 1e-6:
        raise FixError(f"footprint edge {k} has zero length")
    n = np.array([b[1] - a[1], a[0] - b[0], 0.0]) / length
    n = -n if n @ s.normal < 0 else n
    turn = math.degrees(math.acos(min(1.0, float(n @ s.normal))))
    if turn > MAX_SNAP_TURN_DEG:
        raise FixError(f"{s.id} and footprint edge {k} differ in direction by {turn:.0f} deg; "
                       f"snap_wall takes an edge within {MAX_SNAP_TURN_DEG:.0f} deg of the wall")
    e.move({s.id: (n, float(n[:2] @ a))})
    flat = np.linalg.norm((e.V - m.V)[s.vertices][:, :2], axis=1)
    e.notes.append(f"{s.id} put on footprint edge {k} from ({a[0]:.1f}, {a[1]:.1f}) to ({b[0]:.1f}, {b[1]:.1f}): "
                   f"mean horizontal move {flat.mean():.2f} m, turned {turn:.1f} deg")


def _straighten_wall(e: _Edit, target, p: dict, building: dict) -> None:
    s = _surface(e.model, target, "wall")
    n = np.asarray(s.normal, dtype=float)
    if abs(n[2]) < 1e-6:
        raise FixError(f"{s.id} is already vertical")
    lean = math.degrees(math.asin(min(1.0, abs(float(n[2])))))
    n = np.array([n[0], n[1], 0.0]) / math.hypot(n[0], n[1])
    e.notes.append(f"{s.id}: lean {lean:.2f} deg set to 0, plane kept through its centroid")
    e.move({s.id: (n, float(n @ s.centroid))})


def _merge_surfaces(e: _Edit, target, p: dict, building: dict) -> None:
    m = e.model
    ids = _need(p, "surfaces")
    if not isinstance(ids, (list, tuple)) or not all(isinstance(i, str) for i in ids) or len(set(ids)) < 2:
        raise FixError("params.surfaces must list at least 2 different surface ids")
    group = [_target(m.surfaces, sid, "surface") for sid in dict.fromkeys(ids)]
    kinds = {s.kind for s in group}
    if len(kinds) > 1 or not kinds <= {"roof", "wall"}:
        raise FixError("merge_surfaces takes surfaces of one kind, roof or wall; got "
                       + ", ".join(f"{s.id} {s.kind}" for s in group))
    names, reached, stack = {s.id for s in group}, {group[0].id}, [group[0]]
    while stack:
        for sid in stack.pop().neighbors:
            if sid in names and sid not in reached:
                reached.add(sid)
                stack.append(m.surfaces[sid])
    if reached != names:
        raise FixError(f"{', '.join(s.id for s in group)} are not one connected set: no shared edge leads from "
                       f"{group[0].id} to {', '.join(s.id for s in group if s.id not in reached)}")

    faces = sorted(f for s in group for f in s.faces)
    weight = defaultdict(float)                            # a vertex counts for the area around it
    for f in faces:
        for v in m.F[f]:
            weight[int(v)] += float(m.face_area[f]) / 3.0
    vids = sorted(weight)
    w = [weight[v] for v in vids]
    if kinds == {"roof"}:
        n, d = _fit_roof(m.V[vids], w)
    else:
        n, d = _fit_wall(m.V[vids], w, sum(np.asarray(s.normal) * s.area for s in group))
    e.move({s.id: (n, d) for s in group}, must_move=False)
    tris = _reduce(e, faces, n)
    if tris is not None:
        e.F = [f for i, f in enumerate(e.F) if i not in set(faces)] + tris
    after = len(faces) if tris is None else len(tris)
    e.notes.append(f"{', '.join(s.id for s in group)} merged into one plane; faces {len(faces)} -> {after}"
                   + ("" if tris is not None else " (triangles kept)"))


def _reduce(e: _Edit, faces: list, normal: np.ndarray) -> list | None:
    """Fewer triangles for a merged planar region, or None when that is not safe or saves nothing.
    Safe: the region is a disk and its inner vertices belong to it alone, so only the boundary
    loop has to survive. Loop vertices on a straight run that nothing else uses carry no shape."""
    region = set(faces)
    uses = Counter(_key(*uv) for f in faces for uv in _edges(e.F[f]))
    verts = {v for f in faces for v in e.F[f]}
    border = [uv for uv, k in uses.items() if k == 1]
    nxt = defaultdict(list)
    for u, v in border:
        nxt[u].append(v)
        nxt[v].append(u)
    disk = len(verts) - len(uses) + len(faces) == 1         # Euler characteristic of a disk
    if not border or not disk or max(uses.values()) > 2 or any(len(x) != 2 for x in nxt.values()):
        return None
    loop = list(border[0])
    while True:
        a, b = nxt[loop[-1]]
        step = a if a != loop[-2] else b
        if step == loop[0]:
            break
        loop.append(step)
    outside = {v for i, f in enumerate(e.F) if i not in region for v in f}
    if len(loop) != len(border) or (verts - set(loop)) & outside:
        return None
    P = e.V[loop] - e.V[loop].mean(axis=0)
    if np.cross(P, np.roll(P, -1, axis=0)).sum(axis=0) @ normal < 0:
        loop.reverse()                                      # counter-clockwise about the outward normal
    i = 0
    while len(loop) > 3 and i < len(loop):
        a, b, c = (e.V[loop[j % len(loop)]] for j in (i - 1, i, i + 1))
        straight = (np.linalg.norm(np.cross(b - a, c - a)) <= COLLINEAR_M * np.linalg.norm(c - a)
                    and (b - a) @ (c - b) > 0)
        if straight and loop[i] not in outside:
            del loop[i]
            i = 0                                           # its neighbours may now be on a straight run
        else:
            i += 1
    if len(loop) - 2 >= len(faces):
        return None
    existing = {_key(*uv) for i, f in enumerate(e.F) if i not in region for uv in _edges(f)}
    tris, clean = _triangulate(e.V, loop, existing)
    return tris if clean else None


def _remove_part(e: _Edit, target, p: dict, building: dict) -> None:
    c = _target(e.model.components, target, "component")
    if c.id == "C1":
        raise FixError("C1 is the largest component of the mesh; remove_part does not remove it")
    e.drop(c.faces)
    e.notes.append(f"removed {c.id}: {len(c.faces)} faces, {c.area:.1f} m2")


def _remove_faces(e: _Edit, target, p: dict, building: dict) -> None:
    faces, count = _need(p, "faces"), len(e.F)
    if not isinstance(faces, (list, tuple)) or not faces:
        raise FixError("params.faces must be a non-empty list of face indices")
    bad = [f for f in faces if isinstance(f, bool) or not isinstance(f, int) or not 0 <= f < count]
    if bad:
        raise FixError(f"params.faces: {', '.join(repr(f) for f in bad[:5])} are not face indices of this mesh "
                       f"(0 to {count - 1})")
    e.drop(faces)
    e.notes.append(f"removed {len(set(faces))} faces; {len(e.F)} left")


def _flip_faces(e: _Edit, target, p: dict, building: dict) -> None:
    m = e.model
    if isinstance(target, str) and target in m.surfaces:
        s = m.surfaces[target]
        faces = s.inverted_faces or s.faces
        what = f"its {len(faces)} faces wound against the rest" if s.inverted_faces else f"all its {len(faces)} faces"
    elif isinstance(target, str) and target in m.components:
        faces = m.components[target].faces
        what = f"all its {len(faces)} faces"
    else:
        raise FixError(f"{target!r} is not a surface or component of this mesh")
    for f in faces:
        a, b, c = e.F[f]
        e.F[f] = (a, c, b)
    e.touched |= {m.face_surface[f] for f in faces} - {None}
    e.notes.append(f"{target}: reversed the winding of {what}")


def collapse_degenerate(V: np.ndarray, F: list[tuple], weld_m: float = 1e-4) -> tuple[list[tuple], int]:
    """Take out faces with no area without opening the surface: (faces, how many went).
    A face whose corners coincide is dropped (its edge has collapsed). A face whose three
    corners lie on one line has a middle corner m on its long edge (u, w): every other face on
    (u, w) is split at m, then the flat face goes. Vertices are not moved or renumbered."""
    key = {}
    canon = np.arange(len(V))
    for i, p in enumerate(np.round(np.asarray(V, dtype=float) / weld_m).astype(np.int64)):
        canon[i] = key.setdefault(tuple(p), i)
    faces = [tuple(int(canon[v]) for v in f) for f in F]
    removed = 0
    for _ in range(10 * max(len(faces), 1)):
        kept = [f for f in faces if len(set(f)) == 3]
        removed += len(faces) - len(kept)
        faces = kept
        flat = None
        for i, (a, b, c) in enumerate(faces):
            pa, pb, pc = V[a], V[b], V[c]
            longest = max(np.linalg.norm(pb - pa), np.linalg.norm(pc - pb), np.linalg.norm(pa - pc))
            if np.linalg.norm(np.cross(pb - pa, pc - pa)) <= 1e-9 * max(longest, 1e-9) ** 2 + 1e-12:
                flat = i
                break
        if flat is None:
            break
        a, b, c = faces[flat]
        u, w, m = max(((a, b, c), (b, c, a), (c, a, b)), key=lambda t: float(np.linalg.norm(V[t[1]] - V[t[0]])))
        out = []
        for j, g in enumerate(faces):
            if j == flat:
                continue
            if u in g and w in g and m not in g:
                out.append(tuple(m if v == w else v for v in g))
                out.append(tuple(m if v == u else v for v in g))
            else:
                out.append(g)
        faces = out
        removed += 1
    return faces, removed


def _clean(e: _Edit, target, p: dict, building: dict) -> None:
    before = len(e.F)
    faces, degenerate = collapse_degenerate(e.V, e.F)
    seen, kept, duplicate = set(), [], 0
    for f in faces:
        if frozenset(f) in seen:                           # same vertex set as an earlier face
            duplicate += 1
            continue
        seen.add(frozenset(f))
        kept.append(f)
    if not degenerate and not duplicate:
        raise FixError("nothing to do: the mesh has no degenerate and no duplicate faces")
    e.touched |= {sid for sid in e.model.surfaces}
    e.F = kept
    e.notes.append(f"took out {degenerate} faces with no area (their neighbours re-stitched, so no edge opens) and "
                   f"{duplicate} duplicate faces; {before} faces before, {len(e.F)} now")


_HANDLERS = {"close_hole": _close_hole, "refit_plane": _refit_plane, "set_plane": _set_plane,
             "set_edge_height": _set_edge_height, "snap_wall": _snap_wall, "straighten_wall": _straighten_wall,
             "merge_surfaces": _merge_surfaces, "remove_part": _remove_part, "remove_faces": _remove_faces,
             "flip_faces": _flip_faces, "clean": _clean}
