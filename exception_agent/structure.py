"""Refining the rough model: underfit faces and shape consistency (LIAO, 2026-12-15).

The plane-fitting pipeline gives a rough model; the loop fixes three kinds of defect, in order:

  1 topology    holes, non-manifold edges, inward faces: the intrinsic BMQI sub-scores and their
                regimes (intrinsic.py, localize.py), as before
  2 underfit    one mesh face where the DSM has two surfaces (two roof planes smoothed into one,
                a ridge or a step rounded into one face): found here by the distance between the
                mesh roof and the DSM (`find_underfit`)
  3 shape       a complex building is made of prisms (gable, hip, shed, box) that DSM fitting
                may break: the LLM compares the roof image with a nadir view of the mesh and
                names the prism a group of faces should be; the harness fits that prism to the
                DSM over their area (`fit_prism`)

DSM         the 0.25 m block medians of valid.Frame, denoised by a median over DENOISE_M (inside
            the building only), so roof equipment and single trees do not count as surfaces.
distance    mean |DSM - mesh roof| over the tested cells: inside the footprint, not within
            valid.EDGE_M of its outline, and at least one cell inside their surface's border.
split       a face is underfit when two planes along one straight line (the fold where they
            meet, or a step along one of the building's two directions) bring its distance down
            by SPLIT_GAIN_M and to SPLIT_RATIO of what it was, each side at least MIN_PART_M2
            and MIN_WIDTH_M wide, and the second plane stands PART_OFF_M off the face's plane.
rounded     a face at most ROUND_WIDTH_M wide whose neighbours, extended until they meet over
            it, fit its DSM cells by the same margins: its area goes to those neighbours.
prism       gable: two faces of one pitch meeting at one straight ridge; hip: four faces of one
            pitch over the aligned rectangle around the area; shed: one sloped face; box: one
            level face. Axes are the building's directions (Frame.theta); the ridge axis, the
            ridge line and the pitch are fitted to the DSM. The faces are the lower envelope of
            the prism's planes, cut to the area the named faces covered.

The harness measures and proposes; nothing is built unless the LLM asks for it.
"""
from __future__ import annotations

import math
import zlib
from dataclasses import dataclass, field

import numpy as np

from .roofmap import Cell, RoofMap, RoofMapError, _polygons, _snap
from . import valid as V

DENOISE_M = 1.25        # median window over the 0.25 m DSM cells
MIN_PART_M2 = 4.0       # each side of a split
MIN_WIDTH_M = 1.0
TOL_M = 0.15            # a DSM cell within this of a plane is an inlier of it
SPLIT_GAIN_M = 0.15     # a split or a rounded edge lowers the face's mean distance by this ...
SPLIT_RATIO = 0.6       # ... and to at most this share of what it was
PART_OFF_M = 0.3        # the new side's plane stands this far off the face's plane (median over that side)
SIDE_SHARE = 0.85       # the line puts this share of the DSM cells on the side of the plane they follow
ROUND_WIDTH_M = 3.0     # a rounded edge is a face at most this wide
MAX_PITCH_DEG = 50.0
KEEP_GAIN = 0.5         # the built split must reach this share of the gain offered
SHAPE_SLACK_M = 0.05    # a prism may raise the mean distance over its area by this much (0.15 m kept prisms that
                        # lost on the 12 Taito cases: case07 shed / gable, case09 gables, case03 shed)
LEVEL_PRISM_DEG = 5.0   # a gable, hip or shed fitted flatter than this is a box: refused as that kind
MAX_PLANES = 4          # a face is offered a split into at most this many DSM planes in one step
MULTI_BETTER_M = 0.05   # ... more than two only when that leaves this much less distance than two
ONE_PLANE_SHARE = 0.85  # the DSM under faces is "one plane" when one plane holds this share of its cells
LINE_OFF_M = 0.3        # a ridge or step this far (plan) from where the DSM has it is offered a move
LINE_GAIN_M = 0.03      # ... when moving it lowers the mean distance over the two faces by this
MIN_LINE_M = 2.0        # ridges and steps shorter than this are not checked
LINE_FACE_M2 = 2.0      # a face needs this much DSM under it for its line to be checked
LEVEL_RISE_M = 1.0      # a level face moved at a line stays level unless its DSM plane rises this much across it
NOISE_M2 = 2.0          # a roof face smaller than this is noise ...
NOISE_W = 0.5           # ... and so is a part of a face narrower than this (a sliver, a spike at a junction)
NOISE_MIN_M2 = 0.02     # ... when it covers at least this much
SPIKE_W = 1.0           # a pointed arm of a face (a corner under SPIKE_DEG) narrower than this is a spike ...
SPIKE_DEG = 35.0
SPIKE_M2 = 1.5          # ... up to this size
DIR_MIN_DEG = 1.0       # a step or other edge between prisms this far off the nearest outline edge's direction ...
DIR_MAX_DEG = 25.0      # ... and at most this far (beyond, it is meant to run so) is offered a turn onto it
DIR_LONG_M = 2.0        # ... when its straight run is at least this long (LIAO 2026-12-17: only long edges; on
                        # the 12 GT meshes, 97-99 % of level lines of 2 m or more lie within 1 deg of an outline edge)
DIR_EDGE_M = 2.0        # outline edges at least this long give the directions ...
DIR_SAME_DEG = 1.0      # ... and one within this of the building's directions counts as that direction
DIR_SLACK_M = 0.03      # ... kept while the distance near it gets at most this much worse
LINE_MAX_M = 3.0        # a line this far (plan) from the DSM's is not the same line: left alone
STEP_RISE_M = 0.5       # a border where the two faces stand this far apart in height is a step
JOIN_STEP_M = 0.4       # two faces whose DSM planes stand this far apart along their border are separate prisms
JOIN_FLAT_M = 0.15      # ... and faces whose planes differ less than this beside the border are one plane
RANSAC_TRIES = 300
SETTINGS = {"split_gain": "SPLIT_GAIN_M", "split_ratio": "SPLIT_RATIO", "part_off": "PART_OFF_M",
            "round_width": "ROUND_WIDTH_M", "shape_slack": "SHAPE_SLACK_M", "denoise": "DENOISE_M"}


def configure(**settings) -> dict:
    g = globals()
    for k, v in settings.items():
        if v is not None:
            g[SETTINGS[k]] = type(g[SETTINGS[k]])(v)
    _LAST.clear()
    return {k: g[name] for k, name in SETTINGS.items()}


# Evidence mode (LIAO 2026-12-17, "too many thresholds, not a true agent loop"): the candidate nets are
# widened, the keep rules on the DSM distance become one cap, and the LLM chooses among what is measured.
AGENT = "off"           # "off" = the thresholds above decide what is offered; "evidence" = wide nets, the LLM picks
GUIDANCE = "none"       # evidence mode only: "loose" puts the old thresholds in the prompt as rough guidance
FIT_CAP_M = 0.05        # evidence mode: an edit is undone when the mean DSM distance over its area rises more than this
EVIDENCE = {"NOISE_M2": 4.0, "NOISE_W": 0.75, "SPIKE_W": 1.5, "SPIKE_M2": 3.0, "SPIKE_DEG": 45.0,
            "DIR_MIN_DEG": 0.5, "DIR_LONG_M": 1.0, "DIR_MAX_DEG": 30.0, "LINE_OFF_M": 0.15, "LINE_GAIN_M": 0.01,
            "KEEP_GAIN": 0.0, "SHOW_KINDS": 4}
EVIDENCE_KINDS = {"COMPLEX_RATIO": 1.0, "COMPLEX_GAIN_M": 0.0}
_THRESHOLDS: dict = {}
# How a prism's roof kind is chosen (LIAO 2026-12-18, "pick only the optimal one without hard threshold"):
# "list" = the closest kinds after the tier rules, the LLM picks; "best" = the candidates (by the outline's
# corners and the prism's face count) all fitted, the one with the lowest BIC offered when it beats the mesh.
PRISM_PICK = "list"


def listed_kinds(ranked: list) -> list:
    """The kinds the LLM is shown and may pick: all candidates in the "rule" mode, else the first SHOW_KINDS."""
    return list(ranked) if PRISM_PICK == "rule" else list(ranked)[:SHOW_KINDS]


def set_prism_pick(mode: str = "list") -> str:
    global PRISM_PICK
    if mode not in ("list", "best", "rule"):
        raise ValueError(f"prism pick {mode!r}")
    PRISM_PICK = mode
    _LAST.clear()
    return mode


def set_agent(mode: str = "off", guidance: str = "none") -> dict:
    """Evidence mode on or off (and back to the thresholds when off)."""
    global AGENT, GUIDANCE
    from . import roofkinds as K
    if mode not in ("off", "evidence") or guidance not in ("none", "loose"):
        raise ValueError(f"refine agent {mode!r} / guidance {guidance!r}")
    g = globals()
    if not _THRESHOLDS:
        _THRESHOLDS.update({k: g[k] for k in (*EVIDENCE, "DIR_SLACK_M", "SHAPE_SLACK_M")},
                           **{"K." + k: getattr(K, k) for k in EVIDENCE_KINDS})
    for k, v in _THRESHOLDS.items():
        if k.startswith("K."):
            setattr(K, k[2:], v)
        else:
            g[k] = v
    AGENT, GUIDANCE = mode, guidance if mode == "evidence" else "none"
    if mode == "evidence":
        g.update(EVIDENCE, DIR_SLACK_M=FIT_CAP_M, SHAPE_SLACK_M=FIT_CAP_M)
        for k, v in EVIDENCE_KINDS.items():
            setattr(K, k, v)
    _LAST.clear()
    return {"agent": AGENT, "guidance": GUIDANCE, **({"fit_cap_m": FIT_CAP_M, **EVIDENCE, **EVIDENCE_KINDS}
                                                    if mode == "evidence" else {})}


def _shapely():
    import shapely
    return shapely


def denoised(frame: V.Frame) -> np.ndarray:
    k = max(1, int(round(DENOISE_M / frame.C)))
    k += 1 - k % 2
    key = ("_zd", k)
    if getattr(frame, "_zd_key", None) != key:
        frame._zd = V.median_of(frame.Z, k) if k > 1 else frame.Z
        frame._zd_key = key
    return frame._zd


def _halfplane(p0, n, big: float = 1e4):
    """The plan half-plane {p : (p - p0) . n >= 0} as a large polygon."""
    shapely = _shapely()
    n = np.asarray(n, float) / np.linalg.norm(n)
    t = np.array([-n[1], n[0]])
    p0 = np.asarray(p0, float)
    q = [p0 + big * t, p0 + big * t + big * n, p0 - big * t + big * n, p0 - big * t]
    return shapely.Polygon(q)


def _pieces(geom) -> list:
    return [g for g in _polygons(_snap(geom)) if g.area > 1e-6]


def _wide(poly, width: float) -> bool:
    return not poly.buffer(-width / 2.0 + 1e-6).is_empty


def plane_from(a: float, b: float, c: float) -> tuple[float, float, float]:
    return (float(a), float(b), float(c))


# --- the mesh roof against the denoised DSM ---------------------------------------------------

class Grid:
    """One roof map on the 0.25 m DSM grid: cell index per DSM cell, the surface (name) it
    belongs to, the roof height there, and the denoised DSM."""

    def __init__(self, frame: V.Frame, rm: RoofMap):
        shapely = _shapely()
        f = self.f = frame
        self.rm = rm
        self.Zd = denoised(frame)
        self.names = sorted({c.source or c.id for c in rm.cells})
        self.code = {s: k for k, s in enumerate(self.names)}
        self.cell_of = np.full((f.ny, f.nx), -1)
        self.G = np.full((f.ny, f.nx), -1)
        self.H = np.full((f.ny, f.nx), np.nan)
        for i, c in enumerate(rm.cells):
            r, k = f._window(c.polygon.bounds)
            m = shapely.contains_xy(c.polygon, f.X[r, k], f.Y[r, k]) & f.inside[r, k]
            self.cell_of[r, k][m] = i
            self.G[r, k][m] = self.code[c.source or c.id]
            a, b, cc = c.plane
            self.H[r, k][m] = (a * f.X[r, k] + b * f.Y[r, k] + cc)[m]
        G = self.G
        border = np.zeros(G.shape, bool)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di or dj:
                    nb = np.full(G.shape, -2)
                    nb[max(0, di):G.shape[0] - max(0, -di), max(0, dj):G.shape[1] - max(0, -dj)] = \
                        G[max(0, -di):G.shape[0] - max(0, di), max(0, -dj):G.shape[1] - max(0, dj)]
                    border |= nb != G
        self.tested = (G >= 0) & f.inside & ~f.edge & ~border & np.isfinite(self.Zd)
        with np.errstate(invalid="ignore"):
            self.err = np.abs(self.Zd - self.H)

    def mask(self, name: str) -> np.ndarray:
        return self.G == self.code[name]

    def distance(self, mask: np.ndarray | None = None) -> float | None:
        m = self.tested if mask is None else (mask & np.isfinite(self.err) & np.isfinite(self.Zd))
        return float(self.err[m].mean()) if m.any() else None

    def polygon(self, name: str):
        return _shapely().union_all([c.polygon for c in self.rm.cells if (c.source or c.id) == name])

    def plane(self, name: str):
        cells = [c for c in self.rm.cells if (c.source or c.id) == name]
        return max(cells, key=lambda c: c.polygon.area).plane if cells else None

    def neighbours(self, name: str, min_len: float = 1.0) -> list[str]:
        poly = self.polygon(name)
        out = []
        for other in self.names:
            if other == name:
                continue
            shared = poly.boundary.intersection(self.polygon(other).buffer(V.COARSE_M / 4)).length
            if shared >= min_len:
                out.append(other)
        return out

    def stats(self, name: str) -> dict:
        m = self.mask(name)
        t = m & self.tested
        poly = self.polygon(name)
        pl = self.plane(name)
        cx, cy = poly.representative_point().x, poly.representative_point().y
        z = self.f.Z[t]
        return {"sid": name, "area": round(float(poly.area), 2), "pitch": round(V.pitch_of(pl), 1),
                "azimuth": V.azimuth_of(pl), "centre": (cx, cy), "plane": pl,
                "z_centre": float(pl[0] * cx + pl[1] * cy + pl[2]),
                "dsm_lo": float(np.nanpercentile(z, 5)) if len(z) else None,
                "dsm_hi": float(np.nanpercentile(z, 95)) if len(z) else None,
                "distance": self.distance(t), "n": int(t.sum())}


_LAST: dict = {}


def _mesh_key(model) -> str:
    import hashlib
    return hashlib.sha1(np.ascontiguousarray(model.V).tobytes() + np.ascontiguousarray(model.F).tobytes()).hexdigest()


def state_of(model, building: dict) -> tuple[V.Frame, RoofMap, Grid] | None:
    """Frame, roof map and grid of a surface model; None without a DSM grid. The last one is
    remembered: the localizers and the keep rule of one step ask for the same mesh."""
    frame = V.frame_of(building)
    if frame is None:
        return None
    key = (_mesh_key(model), id(frame))
    if _LAST.get("key") != key:
        rm = RoofMap.from_model(model)
        _LAST.clear()
        _LAST.update(key=key, value=(frame, rm, Grid(frame, rm)), underfit=None, lines=None, kinds={}, noise=None)
    return _LAST["value"]


def terraces_of(model, building: dict) -> list:
    """The terraced reading's offers for this mesh (terraces.py), found once per mesh."""
    st = state_of(model, building)
    if st is None:
        return []
    if _LAST.get("terraces") is None:
        from .terraces import find_terraces
        _LAST["terraces"] = find_terraces(st[1], st[0])
    return _LAST["terraces"]


def underfit_of(model, building: dict) -> list:
    st = state_of(model, building)
    if st is None:
        return []
    if _LAST.get("underfit") is None:
        _LAST["underfit"] = find_underfit(st[1], st[0])
    return _LAST["underfit"]


# --- planes ---------------------------------------------------------------------------------

def _fit(x, y, z):
    return V.robust_plane(x, y, z)


def _ransac(x, y, z, rng) -> tuple[np.ndarray, np.ndarray] | None:
    n = len(z)
    if n < 3:
        return None
    best, best_n = None, -1
    tan_max = math.tan(math.radians(MAX_PITCH_DEG))
    for _ in range(RANSAC_TRIES):
        i = rng.choice(n, 3, replace=False)
        A = np.c_[x[i], y[i], np.ones(3)]
        if abs(np.linalg.det(A)) < 1e-6:
            continue
        p = np.linalg.solve(A, z[i])
        if math.hypot(p[0], p[1]) > tan_max:
            continue
        inl = np.abs(z - (p[0] * x + p[1] * y + p[2])) <= TOL_M
        k = int(inl.sum())
        if k > best_n:
            best, best_n = p, k
    if best is None:
        return None
    inl = np.abs(z - (best[0] * x + best[1] * y + best[2])) <= TOL_M
    p = _fit(x[inl], y[inl], z[inl]) if inl.sum() >= 3 else best
    return p, np.abs(z - (p[0] * x + p[1] * y + p[2])) <= TOL_M


def two_planes(x, y, z, seed: int = 0):
    """The DSM cells as two planes: (A, B, cell follows B), or None."""
    rng = np.random.default_rng(seed)
    got = _ransac(x, y, z, rng)
    if got is None:
        return None
    A, inA = got
    rest = ~inA
    if rest.sum() < 3:
        return None
    got = _ransac(x[rest], y[rest], z[rest], rng)
    if got is None:
        return None
    B, _ = got
    for _ in range(2):          # each cell to the plane it follows better, both planes fitted again
        onB = np.abs(z - (B[0] * x + B[1] * y + B[2])) < np.abs(z - (A[0] * x + A[1] * y + A[2]))
        if onB.sum() < 3 or (~onB).sum() < 3:
            return None
        A, B = _fit(x[~onB], y[~onB], z[~onB]), _fit(x[onB], y[onB], z[onB])
    onB = np.abs(z - (B[0] * x + B[1] * y + B[2])) < np.abs(z - (A[0] * x + A[1] * y + A[2]))
    return A, B, onB


def k_planes(x, y, z, kmax: int = MAX_PLANES, min_n: int = 3, seed: int = 0):
    """The DSM cells as up to `kmax` planes, each followed by at least `min_n` cells: (planes, label per cell)."""
    rng = np.random.default_rng(seed)
    planes, rest = [], np.ones(len(z), bool)
    while len(planes) < kmax and rest.sum() >= max(min_n, 3):
        got = _ransac(x[rest], y[rest], z[rest], rng)
        if got is None:
            break
        p, inl = got
        if inl.sum() < min_n:
            break
        planes.append(p)
        idx = np.flatnonzero(rest)
        rest[idx[inl]] = False
    if not planes:
        return [], np.zeros(len(z), int)
    for _ in range(2):
        R = np.abs(z[:, None] - (np.asarray(planes)[:, 0][None] * x[:, None] + np.asarray(planes)[:, 1][None] * y[:, None]
                                 + np.asarray(planes)[:, 2][None]))
        lab = np.argmin(R, axis=1)
        keep = [k for k in range(len(planes)) if (lab == k).sum() >= min_n]
        planes = [_fit(x[lab == k], y[lab == k], z[lab == k]) for k in keep]
        if not planes:
            return [], np.zeros(len(z), int)
    R = np.abs(z[:, None] - (np.asarray(planes)[:, 0][None] * x[:, None] + np.asarray(planes)[:, 1][None] * y[:, None]
                             + np.asarray(planes)[:, 2][None]))
    return planes, np.argmin(R, axis=1)


def dsm_planes_text(planes, lab, x, y) -> str:
    """'N planes: share pitch / direction, ...' for the planes of k_planes, largest first."""
    n = len(lab)
    order = sorted(range(len(planes)), key=lambda k: -(lab == k).sum())
    bits = []
    for k in order:
        p, sh = planes[k], (lab == k).sum() / max(n, 1)
        if sh < 0.05:
            continue
        az = V.azimuth_of(p)
        bits.append(f"{100 * sh:.0f} % {V.pitch_of(p):.0f} deg" + (f" rising toward {az % 360:.0f} deg" if az is not None and
                                                                 V.pitch_of(p) >= 2 else " (level)"))
    return f"{len(bits)} plane(s): " + ", ".join(bits)


def _multi_split(g: Grid, name: str, t, x, y, z, h0, e0) -> Offer | None:
    """A face cut where three or four DSM planes meet (a hip end, a cross ridge): the lower or the
    upper envelope of the planes, whichever matches the cells' own planes better."""
    f = g.f
    min_n = int(math.ceil(MIN_PART_M2 / f.C ** 2))
    planes, lab = k_planes(x, y, z, MAX_PLANES, min_n, seed=zlib.crc32(name.encode()) + 7)
    if len(planes) < 3:
        return None
    if max(V.pitch_of(p) for p in planes) > MAX_PITCH_DEG:
        return None
    P = np.asarray(planes)
    Zs = P[:, 0][None] * x[:, None] + P[:, 1][None] * y[:, None] + P[:, 2][None]
    best = None
    for sign in (1, -1):        # lower envelope (ridges, hips), upper (valleys)
        env = np.argmin(sign * Zs, axis=1)
        ag = float((env == lab).mean())
        if best is None or ag > best[0]:
            best = (ag, sign)
    ag, sign = best
    if ag < SIDE_SHARE:
        return None
    poly = g.polygon(name)
    pieces = [(q, tuple(sign * v for v in pl)) for q, pl in _envelope(poly, [tuple(sign * v for v in p) for p in planes])]
    pieces = [(q, tuple(float(v) for v in pl)) for q, pl in pieces]
    if len(pieces) < 3:
        return None
    for q, _ in pieces:
        if q.area < MIN_PART_M2 or not _wide(q, MIN_WIDTH_M):
            return None
    rm = V.copy_map(g.rm)
    rm.cells = [c for c in rm.cells if (c.source or c.id) != name]
    out = []
    for k, (q, pl) in enumerate(sorted(pieces, key=lambda r: -r[0].area)):
        nm = name if k == 0 else f"{name}s{k}"
        rm.cells.append(Cell(f"{nm}.m", q, pl, nm))
        out.append({"polygon": q, "plane": pl, "to": name if k == 0 else "new"})
    after = Grid(f, rm)
    e1 = after.distance(t)
    if e1 is None or e0 - e1 < SPLIT_GAIN_M or e1 > SPLIT_RATIO * e0:
        return None
    shapely = _shapely()
    borders = []
    for i in range(len(out)):
        for j in range(i + 1, len(out)):
            common = out[i]["polygon"].boundary.intersection(out[j]["polygon"].buffer(1e-3))
            for gg in shapely.get_parts(common):
                if gg.geom_type == "LineString" and gg.length > 0.2:
                    borders.append([tuple(c) for c in gg.coords])
    return Offer("split", name, rm, t, e0, e1, float(poly.area), [], out, "folds", (e0 - e1) * float(poly.area),
                 notes=[f"{100 * ag:.0f} % of its DSM cells lie in the piece of the plane they follow"], lines=borders)


def _best_cut(t: np.ndarray, onB: np.ndarray) -> tuple[float, float, bool]:
    """Threshold on the projections t that best separates the cells (agreement, threshold, B on the high side)."""
    order = np.argsort(t)
    ts, lab = t[order], onB[order].astype(int)
    n, nB = len(ts), int(lab.sum())
    cumB = np.concatenate([[0], np.cumsum(lab)])           # B cells among the first k
    k = np.arange(n + 1)
    hi = (k - cumB) + (nB - cumB)                           # first k are A, the rest B: correct cells
    lo = cumB + ((n - k) - (nB - cumB))                     # first k are B
    j_hi, j_lo = int(np.argmax(hi)), int(np.argmax(lo))
    def thr(j):
        if j <= 0:
            return float(ts[0]) - 1.0
        if j >= n:
            return float(ts[-1]) + 1.0
        return float((ts[j - 1] + ts[j]) / 2)
    if hi[j_hi] >= lo[j_lo]:
        return hi[j_hi] / n, thr(j_hi), True
    return lo[j_lo] / n, thr(j_lo), False


@dataclass
class Offer:
    kind: str                       # "split" | "rounded" | "line" | "noise" | "terrace"
    sid: str
    roofmap: RoofMap                # the map with the change made
    mask: np.ndarray                # DSM cells the distance is measured on
    before_m: float
    after_m: float
    area: float
    line: list                      # [(x, y), (x, y)]: the dividing line, clipped to the face
    pieces: list[dict]              # {"polygon", "plane", "to"}: "to" = the surface it joins, or "new"
    how: str                        # "fold" | "step" | "neighbours" | "folds" | "ridge" | "step line"
    severity: float
    notes: list[str] = field(default_factory=list)
    lines: list = field(default_factory=list)    # polylines [(x, y), ...] to draw: dividing lines, a moved ridge / step
    names: list = field(default_factory=list)    # line offers: the two faces


def _clip_line(poly, p0, d) -> list:
    shapely = _shapely()
    d = np.asarray(d, float) / np.linalg.norm(d)
    seg = shapely.LineString([np.asarray(p0) - 1e4 * d, np.asarray(p0) + 1e4 * d]).intersection(poly)
    pts = [np.asarray(g.coords) for g in shapely.get_parts(seg) if g.geom_type == "LineString"]
    if not pts:
        return []
    q = np.vstack(pts)
    tt = (q - p0) @ d
    return [tuple(q[int(np.argmin(tt))]), tuple(q[int(np.argmax(tt))])]


def _split_offer(g: Grid, name: str) -> Offer | None:
    """The better of a split into two planes along one line and a split into three or four planes."""
    two = _two_split(g, name)
    f = g.f
    t = g.mask(name) & g.tested
    if t.sum() * f.C ** 2 < 3 * MIN_PART_M2:
        return two
    x, y, z, h0 = f.X[t], f.Y[t], g.Zd[t], g.H[t]
    e0 = float(np.abs(z - h0).mean())
    if e0 < SPLIT_GAIN_M:
        return two
    try:
        multi = _multi_split(g, name, t, x, y, z, h0, e0)
    except (RoofMapError, ValueError):
        multi = None
    if multi is not None and (two is None or multi.after_m < two.after_m - MULTI_BETTER_M):
        return multi
    return two


def _two_split(g: Grid, name: str) -> Offer | None:
    f = g.f
    m = g.mask(name)
    t = m & g.tested
    n = int(t.sum())
    if n * f.C ** 2 < 2 * MIN_PART_M2:
        return None
    x, y, z, h0 = f.X[t], f.Y[t], g.Zd[t], g.H[t]
    e0 = float(np.abs(z - h0).mean())
    if e0 < SPLIT_GAIN_M:
        return None
    tp = two_planes(x, y, z, seed=zlib.crc32(name.encode()))
    if tp is None:
        return None
    A, B, onB = tp
    if min(onB.sum(), (~onB).sum()) * f.C ** 2 < MIN_PART_M2:
        return None
    poly = g.polygon(name)
    cands = []        # (agreement, kind, p0, normal, B side positive)
    dA = np.array([A[0] - B[0], A[1] - B[1]])
    if np.hypot(*dA) > math.tan(math.radians(3.0)):          # a fold: the line where A and B meet
        val = dA[0] * x + dA[1] * y + (A[2] - B[2])          # A - B: a convex ridge has B lower on B's side
        ag_pos = float(((val > 0) == onB).mean())            # B where A > B
        p0 = -(A[2] - B[2]) * dA / (dA @ dA)
        cands.append((max(ag_pos, 1 - ag_pos), "fold", p0, dA, ag_pos >= 0.5))
    for ang in (f.theta, f.theta + math.pi / 2):              # a step along one of the building's directions
        nrm = np.array([math.cos(ang), math.sin(ang)])
        tt = x * nrm[0] + y * nrm[1]
        ag, thr, high = _best_cut(tt, onB)
        cands.append((ag, "step", thr * nrm, nrm, high))
    best = max(cands, key=lambda c: c[0] + (0.02 if c[1] == "fold" else 0.0))
    ag, how, p0, nrm, b_high = best
    if ag < SIDE_SHARE:
        return None
    nB = np.asarray(nrm, float) if b_high else -np.asarray(nrm, float)
    shapely = _shapely()
    PB = _pieces(shapely.intersection(poly, _halfplane(p0, nB)))
    PA = _pieces(shapely.difference(poly, _halfplane(p0, nB)))
    if not PA or not PB:
        return None
    PA, PB = shapely.union_all(PA), shapely.union_all(PB)
    for piece in (PA, PB):
        big = max(_pieces(piece), key=lambda q: q.area)
        if big.area < MIN_PART_M2 or not _wide(big, MIN_WIDTH_M):
            return None
    side = ((x - p0[0]) * nB[0] + (y - p0[1]) * nB[1]) >= 0
    if how == "step":       # each side on the plane of its own cells
        if side.sum() < 3 or (~side).sum() < 3:
            return None
        A, B = _fit(x[~side], y[~side], z[~side]), _fit(x[side], y[side], z[side])
    if max(V.pitch_of(A), V.pitch_of(B)) > MAX_PITCH_DEG:
        return None
    off = float(np.median(np.abs((B[0] * x + B[1] * y + B[2]) - h0)[side])) if side.any() else 0.0
    if off < PART_OFF_M:
        return None
    rm = V.copy_map(g.rm)
    new_id = f"{name}s"
    while any((c.source or c.id) == new_id for c in rm.cells):
        new_id += "s"
    try:
        rm.cut(PB, plane_from(*B), new_id, scrap_w=V.SCRAP_W)
        rm.replane(name, plane_from(*A))
    except RoofMapError:
        return None
    after = Grid(f, rm)
    e1 = after.distance(t)
    if e1 is None or e0 - e1 < SPLIT_GAIN_M or e1 > SPLIT_RATIO * e0:
        return None
    line = _clip_line(poly, p0, (-nrm[1], nrm[0]))
    return Offer("split", name, rm, t, e0, e1, float(poly.area), line,
                 [{"polygon": PA, "plane": plane_from(*A), "to": name},
                  {"polygon": PB, "plane": plane_from(*B), "to": "new"}], how,
                 (e0 - e1) * float(poly.area),
                 notes=[f"{100 * ag:.0f} % of its DSM cells lie on the side of the line whose plane they follow"])


def _rounded_offer(g: Grid, name: str) -> Offer | None:
    f = g.f
    poly = g.polygon(name)
    big = max(_pieces(poly), key=lambda q: q.area, default=None)
    if big is None or _wide(big, ROUND_WIDTH_M + 1e-3):
        return None
    t = g.mask(name) & g.tested
    if t.sum() < 6:
        # a narrow face has few cells away from its border: measure on all of its cells
        t = g.mask(name) & f.inside & ~f.edge & np.isfinite(g.Zd)
    if t.sum() < 6:
        return None
    x, y, z, h0 = f.X[t], f.Y[t], g.Zd[t], g.H[t]
    e0 = float(np.abs(z - h0).mean())
    if e0 < SPLIT_GAIN_M:
        return None
    nbs = g.neighbours(name)
    best = None
    for i, n1 in enumerate(nbs):
        P1 = np.asarray(g.plane(n1))
        z1 = P1[0] * x + P1[1] * y + P1[2]
        options = [((n1,), z1, None)]
        for n2 in nbs[i + 1:]:
            P2 = np.asarray(g.plane(n2))
            z2 = P2[0] * x + P2[1] * y + P2[2]
            options += [((n1, n2), np.minimum(z1, z2), "min"), ((n1, n2), np.maximum(z1, z2), "max")]
        for who, zz, env in options:
            e = float(np.abs(z - zz).mean())
            if best is None or e < best[0]:
                best = (e, who, env)
    if best is None:
        return None
    e1, who, env = best
    if e0 - e1 < SPLIT_GAIN_M or e1 > SPLIT_RATIO * e0:
        return None
    shapely = _shapely()
    rm = V.copy_map(g.rm)
    pieces, line = [], []
    if len(who) == 1:
        pieces = [(poly, who[0])]
    else:
        P1, P2 = (np.asarray(g.plane(w)) for w in who)
        d = np.array([P1[0] - P2[0], P1[1] - P2[1]])
        if np.hypot(*d) < 1e-6:
            return None
        p0 = -(P1[2] - P2[2]) * d / (d @ d)
        # where P1 - P2 > 0, the envelope "min" takes P2 and "max" takes P1
        hp = _halfplane(p0, d)
        first_pos = who[0] if env == "max" else who[1]
        other = who[1] if first_pos == who[0] else who[0]
        pieces = [(shapely.intersection(poly, hp), first_pos), (shapely.difference(poly, hp), other)]
        line = _clip_line(poly, p0, (-d[1], d[0]))
    rm.cells = [c for c in rm.cells if (c.source or c.id) != name]
    out = []
    for geom, to in pieces:
        for k, q in enumerate(_pieces(geom)):
            rm.cells.append(Cell(f"{to}.r{name}{k}", q, tuple(g.plane(to)), to))
            out.append({"polygon": q, "plane": tuple(g.plane(to)), "to": to})
    if not out:
        return None
    after = Grid(f, rm)
    e_after = after.distance(t)
    if e_after is None or e0 - e_after < SPLIT_GAIN_M:
        return None
    return Offer("rounded", name, rm, t, e0, e_after, float(poly.area), line, out, "neighbours",
                 (e0 - e_after) * float(poly.area))


def find_underfit(rm: RoofMap, frame: V.Frame) -> list[Offer]:
    g = Grid(frame, rm)
    out = []
    for name in g.names:
        try:
            o = _rounded_offer(g, name) or _split_offer(g, name)
        except (RoofMapError, ValueError):
            o = None
        if o is not None:
            out.append(o)
    return sorted(out, key=lambda o: -o.severity)


# --- noise: tiny faces, slivers and spikes ----------------------------------------------------

def _sharp_corners(poly, deg: float) -> list:
    """Corners of the outline whose inside angle is under `deg` (the tips of spikes)."""
    out = []
    for ring in [poly.exterior] if poly.geom_type == "Polygon" else [p.exterior for p in poly.geoms]:
        q = np.asarray(ring.coords)[:-1, :2]
        n = len(q)
        if n < 3:
            continue
        for k in range(n):
            u, w = q[k - 1] - q[k], q[(k + 1) % n] - q[k]
            nu, nw = np.hypot(*u), np.hypot(*w)
            if nu < 1e-6 or nw < 1e-6:
                continue
            if math.degrees(math.acos(max(-1.0, min(1.0, float(u @ w) / (nu * nw))))) < deg:
                out.append(tuple(q[k]))
    return out


def _noise_offer(g: Grid, name: str) -> Offer | None:
    """A face under NOISE_M2, or the parts of a face narrower than NOISE_W (a sliver along a border, a
    spike where three faces meet): each goes to the neighbour it shares most border with, on that
    neighbour's plane."""
    shapely = _shapely()
    f = g.f
    poly = g.polygon(name)
    if poly.is_empty:
        return None
    whole = poly.area < NOISE_M2
    spikes = set()
    if whole:
        bits = _pieces(poly)
    else:
        opened = shapely.intersection(poly.buffer(-NOISE_W / 2, join_style="mitre").buffer(NOISE_W / 2, join_style="mitre"), poly)
        bits = [q for q in _pieces(shapely.difference(poly, opened)) if q.area >= NOISE_MIN_M2]
        # spikes: pointed arms up to SPIKE_W wide, where lines meet at a junction
        sharp = [pt for pt in _sharp_corners(poly, SPIKE_DEG)]
        if sharp:
            wide = shapely.intersection(poly.buffer(-SPIKE_W / 2, join_style="mitre").buffer(SPIKE_W / 2, join_style="mitre"), poly)
            taken = shapely.union_all(bits) if bits else shapely.Polygon()
            for q in _pieces(shapely.difference(shapely.difference(poly, wide), taken)):
                if NOISE_MIN_M2 <= q.area <= SPIKE_M2 and any(q.buffer(1e-3).contains(shapely.Point(pt)) for pt in sharp):
                    spikes.add(len(bits))
                    bits.append(q)
    if not bits:
        return None
    rm = V.copy_map(g.rm)
    pieces, gone, to, n_thin, n_spike = [], 0.0, [], 0, 0
    for k, q in enumerate(bits):
        spike = k in spikes
        cells = (shapely.contains_xy(q, f.X, f.Y) if not whole else g.mask(name)) & f.inside & np.isfinite(g.Zd)
        best, best_len, touching = None, 0.05, []
        for other in g.names:
            if other == name:
                continue
            L = float(q.boundary.intersection(g.polygon(other).buffer(1e-3)).length)
            if L > 0.05:
                touching.append(other)
            if L > best_len:
                best, best_len = other, L
        if (whole or spike) and len(touching) > 1 and cells.sum() >= 4:
            # a small face or a spike at a junction: to the neighbour whose plane fits its DSM best
            err = lambda o: float(np.median(np.abs(g.Zd[cells] - (g.plane(o)[0] * f.X[cells] + g.plane(o)[1] * f.Y[cells]
                                                                   + g.plane(o)[2]))))
            best = min(touching, key=err)
        if best is None:
            continue                    # on the outline only: left alone
        try:
            rm.cut(q, tuple(g.plane(best)), f"{best}.n", scrap_w=V.SCRAP_W)
        except RoofMapError:
            continue
        for cl in rm.last_cut:
            cl.source = best
        pieces.append({"polygon": q, "plane": tuple(g.plane(best)), "to": best, "spike": spike,
                       "from_plane": tuple(g.plane(name)), "from": name, "whole": whole})
        gone += q.area
        to.append(best)
        n_spike += spike
        n_thin += not spike
    if not pieces:
        return None
    area = shapely.union_all([p["polygon"] for p in pieces])
    inn = shapely.contains_xy(area.buffer(0.75), f.X, f.Y)
    mask = inn & f.inside & ~f.edge & np.isfinite(f.Z)
    after = Grid(f, rm)
    e0, e1 = (g.distance(mask), after.distance(mask)) if mask.sum() >= 3 else (0.0, 0.0)
    if e0 is None or e1 is None or (AGENT != "evidence" and e1 > e0 + DIR_SLACK_M):
        return None
    what = (f"{name} is {poly.area:.2f} m2, under {NOISE_M2:g} m2" if whole else
            f"{n_thin} part(s) of {name} narrower than {NOISE_W:g} m, {gone:.2f} m2" if not n_spike else
            f"{n_spike} pointed arm(s) of {name} under {SPIKE_W:g} m wide, {gone:.2f} m2" if not n_thin else
            f"{n_thin} part(s) of {name} narrower than {NOISE_W:g} m and {n_spike} pointed arm(s) under "
            f"{SPIKE_W:g} m wide, {gone:.2f} m2")
    return Offer("noise", name, rm, mask, e0, e1, gone, None, pieces, "noise", 1.0 + gone,
                 notes=[what, "given to " + ", ".join(sorted(set(to)))],
                 lines=[[tuple(map(float, c)) for c in np.asarray(p["polygon"].exterior.coords)] for p in pieces],
                 names=[name, *sorted(set(to))])


def find_noise(rm: RoofMap, frame: V.Frame) -> list[Offer]:
    g = Grid(frame, rm)
    out = []
    for name in g.names:
        try:
            o = _noise_offer(g, name)
        except (RoofMapError, ValueError):
            o = None
        if o is not None:
            out.append(o)
    return sorted(out, key=lambda o: -o.severity)


def all_noise(rm: RoofMap, frame: V.Frame, moved: list | None = None) -> Offer | None:
    """Every noise offer of the roof at once, as one offer: one step cleans them all. A piece is not
    given to a face that is itself going whole, nor back to a face that gives a piece to its own face,
    nor back onto the plane it had before an earlier step moved it (half or more of it lying where that
    step moved noise): no back and forth. `moved` holds the earlier steps' pieces."""
    offers = find_noise(rm, frame)
    if not offers:
        return None
    g = Grid(frame, rm)
    shapely = _shapely()
    moved = list(moved or [])
    same = lambda a, b: a is not None and b is not None and all(abs(u - v) < 1e-3 for u, v in zip(a, b))

    def back(p) -> bool:
        q = p["polygon"]
        return any(same(p["plane"], m.get("from_plane")) and shapely.intersection(q, m["polygon"]).area >= 0.5 * q.area
                   for m in moved)
    gone_whole = {o.sid for o in offers if o.notes[0].startswith(f"{o.sid} is ")}
    work = V.copy_map(rm)
    pieces, notes, names, gives = [], [], [], set()
    for o in offers:
        took = len(pieces)
        for p in o.pieces:
            to = p["to"]
            if to in gone_whole or (to, o.sid) in gives:
                continue
            if back(p):
                continue                # back to where an earlier step took it from: not back and forth
            try:
                work.cut(p["polygon"], p["plane"], f"{to}.n", scrap_w=V.SCRAP_W)
            except RoofMapError:
                continue
            for cl in work.last_cut:
                cl.source = to
            gives.add((o.sid, to))
            pieces.append(p)
        if len(pieces) == took:
            continue
        mine = pieces[took:]
        thin, sp = sum(not q.get("spike") for q in mine), sum(bool(q.get("spike")) for q in mine)
        m2 = sum(q["polygon"].area for q in mine)
        what = (o.notes[0] if o.notes[0].startswith(f"{o.sid} is ") else
                f"{thin} part(s) of {o.sid} narrower than {NOISE_W:g} m, {m2:.2f} m2" if not sp else
                f"{sp} pointed arm(s) of {o.sid} under {SPIKE_W:g} m wide, {m2:.2f} m2" if not thin else
                f"{thin} part(s) of {o.sid} narrower than {NOISE_W:g} m and {sp} pointed arm(s) under {SPIKE_W:g} m "
                f"wide, {m2:.2f} m2")
        notes.append(f"{what}, given to " + ", ".join(sorted({q['to'] for q in mine})))
        names += [n for n in o.names if n not in names]
    if not pieces:
        return None
    o = _noise_measured(g, work, pieces, notes, names, offers[0].sid)
    if o is None or (AGENT != "evidence" and o.after_m > o.before_m + DIR_SLACK_M):
        return None                     # evidence mode: each piece shows its own cost and the LLM picks
    return o


def _noise_measured(g: "Grid", work: RoofMap, pieces: list, notes: list, names: list, sid: str) -> Offer | None:
    """The noise offer for these pieces, cut into `work`: the DSM distance around all of them and around
    each one (each piece gets "width", "before_m", "after_m")."""
    shapely = _shapely()
    f = g.f
    after = Grid(f, work)
    near = lambda q: shapely.contains_xy(q.buffer(0.75), f.X, f.Y) & f.inside & ~f.edge & np.isfinite(f.Z)
    for p in pieces:
        q = p["polygon"]
        p["width"] = float(2 * q.area / q.length) if q.length > 0 else 0.0
        m = near(q)
        p["before_m"], p["after_m"] = (g.distance(m), after.distance(m)) if m.sum() >= 3 else (None, None)
    area = shapely.union_all([p["polygon"] for p in pieces])
    mask = near(area)
    e0, e1 = (g.distance(mask), after.distance(mask)) if mask.sum() >= 3 else (0.0, 0.0)
    if e0 is None or e1 is None:
        return None
    return Offer("noise", sid, work, mask, e0, e1, float(area.area), None, pieces, "noise",
                 1.0 + float(area.area), notes=notes,
                 lines=[[tuple(map(float, c)) for c in np.asarray(q.exterior.coords)] for p in pieces
                        for q in _pieces(p["polygon"])], names=names)


def noise_subset(rm: RoofMap, frame: V.Frame, offer: Offer, numbers) -> Offer:
    """The noise offer with only the pieces numbered (from 1, as listed) cleaned."""
    picked = sorted({int(k) for k in numbers})
    bad = [k for k in picked if not 1 <= k <= len(offer.pieces)]
    if bad or not picked:
        raise ValueError(f"pieces {bad or picked} are not among the {len(offer.pieces)} listed")
    g = Grid(frame, rm)
    work = V.copy_map(rm)
    pieces = []
    for k in picked:
        p = dict(offer.pieces[k - 1])
        work.cut(p["polygon"], p["plane"], f"{p['to']}.n", scrap_w=V.SCRAP_W)
        for cl in work.last_cut:
            cl.source = p["to"]
        pieces.append(p)
    notes = [f"piece {k}: {_piece_text(offer.pieces[k - 1])}" for k in picked]
    names = [n for n in offer.names if any(n in (p.get("from"), p["to"]) for p in pieces)] or list(offer.names)
    o = _noise_measured(g, work, pieces, notes, names, offer.sid)
    if o is None:
        raise ValueError("the DSM distance around the pieces could not be measured")
    return o


def _piece_text(p: dict) -> str:
    what = "a whole face" if p.get("whole") else "a pointed arm" if p.get("spike") else "a thin part"
    cost = (f"; DSM distance around it {p['before_m']:.2f} -> {p['after_m']:.2f} m"
            if p.get("before_m") is not None and p.get("after_m") is not None else "")
    return (f"{what} of {p.get('from', '?')}, {p['polygon'].area:.2f} m2, about {p.get('width', 0):.2f} m wide, "
            f"to {p['to']}{cost}")


def noise_of(model, building: dict) -> list:
    st = state_of(model, building)
    if st is None:
        return []
    if _LAST.get("noise") is None:
        o = all_noise(st[1], st[0], building.get("noise_moved"))
        _LAST["noise"] = [o] if o is not None else []
    return _LAST["noise"]


# --- ridge and step positions -----------------------------------------------------------------

def _border(g: Grid, a: str, b: str):
    """The longest straight run of the border two faces share: (p0, d, t0, t1, length), or None."""
    old = _shared(g, a, b)
    if old is None:
        return None
    best = None
    for q in _coords(old):
        q = np.asarray(q)
        run = [q[0]]
        for k in range(1, len(q)):
            if len(run) >= 2:
                u, w = run[-1] - run[0], q[k] - run[-1]
                if np.hypot(*u) > 1e-6 and np.hypot(*w) > 1e-6 and \
                        abs(u[0] * w[1] - u[1] * w[0]) / (np.hypot(*u) * np.hypot(*w)) > math.sin(math.radians(20)):
                    if best is None or np.hypot(*(run[-1] - run[0])) > np.hypot(*(best[-1] - best[0])):
                        best = list(run)
                    run = [run[-1]]
            run.append(q[k])
        if best is None or np.hypot(*(run[-1] - run[0])) > np.hypot(*(best[-1] - best[0])):
            best = list(run)
    pts = np.asarray(best)
    length = float(np.hypot(*(pts[-1] - pts[0])))
    if length < MIN_LINE_M:
        return None
    c = pts.mean(axis=0)
    d = (pts[-1] - pts[0]) / length
    tt = (pts - c) @ d
    if float(np.abs((pts - c) @ np.array([-d[1], d[0]])).max()) > 0.5:
        return None
    return c, d, float(tt.min()), float(tt.max()), length


def _dsm_plane(g: Grid, nm: str, extra=None):
    """The plane of a face's own DSM cells (with `extra` cells), or None under LINE_FACE_M2. A level face
    stays level (at its DSM median) unless the DSM plane rises 1 m or more across it."""
    f = g.f
    m = g.mask(nm) & g.tested
    if extra is not None:
        m = m | (extra & f.inside & ~f.edge & np.isfinite(g.Zd))
    if m.sum() * f.C ** 2 < LINE_FACE_M2:
        return None
    pl = _fit(f.X[m], f.Y[m], g.Zd[m])
    if V.pitch_of(g.plane(nm)) < 3.0:
        zz = pl[0] * f.X[m] + pl[1] * f.Y[m]
        if float(np.ptp(zz)) < LEVEL_RISE_M:
            return np.array([0.0, 0.0, float(np.median(g.Zd[m]))])
    return pl


def _band_mask(g: Grid, names, c, d, t0, t1, half: float) -> np.ndarray:
    """DSM cells of the faces within `half` of the border segment (no border-cell exclusion)."""
    f = g.f
    m = np.zeros(g.G.shape, bool)
    for nm in names:
        m |= g.mask(nm)
    rel = np.stack([f.X - c[0], f.Y - c[1]], axis=-1)
    along, across = rel @ d, rel @ np.array([-d[1], d[0]])
    return m & (along >= t0) & (along <= t1) & (np.abs(across) <= half) & f.inside & ~f.edge & np.isfinite(f.Z)


def _shared(g: Grid, a: str, b: str):
    """The border faces a and b share, as one geometry (lines), or None."""
    shapely = _shapely()
    common = g.polygon(a).boundary.intersection(g.polygon(b).buffer(1e-3))
    parts = [q for q in shapely.get_parts(common) if q.geom_type == "LineString"]
    if not parts:
        return None
    return shapely.line_merge(shapely.multilinestrings(parts)) if len(parts) > 1 else parts[0]


def _coords(geom) -> list:
    shapely = _shapely()
    return [[tuple(map(float, p[:2])) for p in np.asarray(q.coords)] for q in shapely.get_parts(geom)
            if q.geom_type == "LineString" and len(q.coords) >= 2]


def _ridge_offer(g: Grid, a: str, b: str, why: dict | None = None) -> Offer | None:
    """Two faces meeting at a ridge, hip or valley: their border moves to where their DSM planes meet.
    Any direction: a hip line turned about one end is caught as well as a ridge shifted sideways. Only
    the parts of a and b next to their border change hands; the outline of a and b together stays."""
    why = {} if why is None else why
    f = g.f
    shapely = _shapely()
    P = {}
    for nm in (a, b):
        pl = _dsm_plane(g, nm)
        if pl is None:
            why["dropped"] = f"under {LINE_FACE_M2:g} m2 of DSM under {nm}"
            return None
        P[nm] = (g.mask(nm) & g.tested, pl)
    (ma, Da), (mb, Db) = P[a], P[b]
    dd = np.array([Da[0] - Db[0], Da[1] - Db[1]])
    if np.hypot(*dd) < math.tan(math.radians(5.0)) or max(V.pitch_of(Da), V.pitch_of(Db)) < 3.0:
        why["dropped"] = "the two DSM planes are nearly parallel or both level"
        return None
    z = lambda pl, m: pl[0] * f.X[m] + pl[1] * f.Y[m] + pl[2]
    sa = float(np.median(z(Db, ma) - z(Da, ma)))                     # b's DSM plane over a's cells
    sb = float(np.median(z(Da, mb) - z(Db, mb)))
    if sa > 0 and sb > 0:
        low = True                                                    # a ridge or hip: the lower plane wins
    elif sa < 0 and sb < 0:
        low = False                                                   # a valley: the higher plane wins
    else:
        why["dropped"] = "the DSM planes neither meet in a ridge nor in a valley here"
        return None
    p0 = -(Da[2] - Db[2]) * dd / (dd @ dd)                            # Da = Db on the line through p0, across dd
    side_a = _halfplane(p0, -dd if low else dd)                       # where a's plane wins
    old = _shared(g, a, b)
    if old is None or old.length < MIN_LINE_M:
        why["dropped"] = "shared border too short"
        return None
    A, B = g.polygon(a), g.polygon(b)
    near = old.buffer(1e-2)
    to_a = [q for q in _pieces(shapely.intersection(B, side_a)) if q.intersects(near)]
    to_b = [q for q in _pieces(shapely.difference(A, side_a)) if q.intersects(near)]
    moved = shapely.union_all(to_a + to_b) if (to_a or to_b) else None
    if moved is None or moved.area < 0.2:
        why["dropped"] = "the border already lies on the DSM planes' line"
        return None
    new_a = _snap(shapely.difference(shapely.union_all([A] + to_a), shapely.union_all(to_b) if to_b else shapely.Polygon()))
    new_b = _snap(shapely.difference(shapely.union_all([B] + to_b), shapely.union_all(to_a) if to_a else shapely.Polygon()))
    if new_a.is_empty or new_b.is_empty or new_a.area < 0.5 or new_b.area < 0.5:
        why["dropped"] = "one face would vanish"
        return None
    common = new_a.boundary.intersection(new_b.buffer(1e-3))
    if common.is_empty or common.length < 0.5:
        why["dropped"] = "the faces would no longer meet"
        return None
    nd = dd / np.hypot(*dd)
    off = float(max(abs((np.asarray(q)[:, :2] - p0) @ nd).max() for q in _coords(old)))   # old border to the DSM line
    why.update(off_m=round(off, 3), length_m=round(float(old.length), 2), moved_m2=round(float(moved.area), 2))
    if off < LINE_OFF_M:
        why["dropped"] = f"{off:.2f} m off, under {LINE_OFF_M:g} m"
        return None
    if off > LINE_MAX_M:
        why["dropped"] = f"{off:.2f} m off, over {LINE_MAX_M:g} m: not the same line"
        return None
    inn = shapely.contains_xy(moved.buffer(0.75), f.X, f.Y)
    mask = (g.mask(a) | g.mask(b)) & inn & f.inside & ~f.edge & np.isfinite(f.Z)
    if mask.sum() < 6:
        why["dropped"] = "too few DSM cells near the line"
        return None
    rm = V.copy_map(g.rm)
    rm.cells = [cl for cl in rm.cells if (cl.source or cl.id) not in (a, b)]
    pieces = []
    for nm, geom, pl in ((a, new_a, Da), (b, new_b, Db)):
        for k, q in enumerate(_pieces(geom)):
            rm.cells.append(Cell(f"{nm}.l{k}", q, plane_from(*pl), nm))
            pieces.append({"polygon": q, "plane": plane_from(*pl), "to": nm})
    after = Grid(f, rm)
    e0, e1 = g.distance(mask), after.distance(mask)
    why.update(before_m=None if e0 is None else round(e0, 3), after_m=None if e1 is None else round(e1, 3))
    if e0 is None or e1 is None or e0 - e1 < LINE_GAIN_M:
        why["dropped"] = f"the distance near the line falls by under {LINE_GAIN_M:g} m"
        return None
    kind = "ridge or hip" if low else "valley"
    old_l, new_l = _coords(old), _coords(common)
    return Offer("line", a, rm, mask, e0, e1, float(moved.area), new_l[0] if new_l else [], pieces, "ridge",
                 (e0 - e1) * float(old.length),
                 notes=[f"{off:.2f} m in plan, at most, between the mesh's {kind} and the line where the DSM planes of "
                        f"{a} and {b} meet", f"{old.length:.1f} m long"],
                 lines=old_l + new_l, names=[a, b])


def _step_offer(g: Grid, a: str, b: str, seg, Da, Db, why: dict | None = None) -> Offer | None:
    """a stands higher than b along their border: where does the DSM step between their planes lie?
    Across the border, profiles of the DSM out to LINE_MAX_M: each cell goes to the plane it is
    closer to (a's or b's DSM plane), and the step is where the split agrees with most cells."""
    why = {} if why is None else why
    f = g.f
    c, d, t0, t1, length = seg
    nrm = np.array([-d[1], d[0]])
    if (np.asarray(g.polygon(b).representative_point().coords[0]) - c) @ nrm < 0:
        nrm = -nrm                                                    # from a (high) toward b (low)
    ss = np.arange(-LINE_MAX_M - 0.5, LINE_MAX_M + 0.5001, f.C / 2)
    offs = []
    for tt in np.linspace(t0 + 0.5, t1 - 0.5, max(3, int(length * 2))):
        q = c + tt * d
        px, py = q[0] + ss * nrm[0], q[1] + ss * nrm[1]
        j = np.clip(np.round((px - f.xc[0]) / f.C).astype(int), 0, f.nx - 1)
        i = np.clip(np.round((py - f.yc[0]) / f.C).astype(int), 0, f.ny - 1)
        z, ok = f.Z[i, j], f.inside[i, j] & np.isfinite(f.Z[i, j])
        za, zb = Da[0] * px + Da[1] * py + Da[2], Db[0] * px + Db[1] * py + Db[2]
        if float(np.median(za - zb)) < 0.6 * STEP_RISE_M or ok.sum() < len(ss) // 2:
            continue
        on_a = np.abs(z - za) < np.abs(z - zb)
        on_a, s_ok = on_a[ok], ss[ok]
        score = np.cumsum(on_a) + (np.sum(~on_a) - np.cumsum(~on_a))  # a before the split, b after it
        k = int(np.argmax(score))
        if score[k] < 0.8 * len(s_ok) or k + 1 >= len(s_ok):
            continue
        offs.append(float((s_ok[k] + s_ok[k + 1]) / 2))
    if len(offs) < 3:
        why["dropped"] = "the DSM shows no clear step here"
        return None
    off = float(np.median(offs))
    spread = float(np.subtract(*np.percentile(offs, [75, 25])))
    why.update(off_m=round(off, 3), spread_m=round(spread, 3), length_m=round(length, 2), profiles=len(offs))
    if spread > 0.5:
        why["dropped"] = f"the DSM step wanders ({spread:.2f} m)"
        return None
    if abs(off) < LINE_OFF_M:
        why["dropped"] = f"{abs(off):.2f} m off, under {LINE_OFF_M:g} m"
        return None
    if abs(off) > LINE_MAX_M:
        why["dropped"] = f"{abs(off):.2f} m off, over {LINE_MAX_M:g} m: not the same line"
        return None
    shapely = _shapely()
    o = abs(off)
    sgn = 1.0 if off > 0 else -1.0                                    # > 0: the DSM step lies inside b
    A0, A1 = c + t0 * d, c + t1 * d
    strip = shapely.Polygon([A0, A1, A1 + sgn * o * nrm, A0 + sgn * o * nrm])
    gain, lose = (a, b) if off > 0 else (b, a)
    piece = _snap(shapely.intersection(strip, g.polygon(lose)))
    if piece.is_empty or piece.area < 0.2:
        why["dropped"] = "nothing to move"
        return None
    rm = V.copy_map(g.rm)
    plane = tuple(g.plane(gain))
    small = (g.mask(gain) & g.tested).sum() * f.C ** 2 < LINE_FACE_M2
    if small:                                                         # the face gaining has too little DSM of its own:
        extra = shapely.contains_xy(piece, f.X, f.Y)                  # it takes the plane of its DSM with the strip's
        pl = _dsm_plane(g, gain, extra)
        if pl is None:
            why["dropped"] = f"too little DSM under {gain} and the strip"
            return None
        plane = plane_from(*pl)
        for cl in rm.cells:
            if (cl.source or cl.id) == gain:
                cl.plane = plane
    try:
        rm.cut(piece, plane, f"{gain}.mv", scrap_w=V.SCRAP_W)
    except RoofMapError as e:
        why["dropped"] = f"error: {e}"
        return None
    for cl in rm.last_cut:
        cl.source = gain
    mask = _band_mask(g, (a, b), c, d, t0, t1, o + 0.75)
    after = Grid(f, rm)
    e0, e1 = g.distance(mask), after.distance(mask)
    why.update(moved_m2=round(float(piece.area), 2), before_m=None if e0 is None else round(e0, 3),
               after_m=None if e1 is None else round(e1, 3))
    if e0 is None or e1 is None or e0 - e1 < LINE_GAIN_M:
        why["dropped"] = f"the distance near the line falls by under {LINE_GAIN_M:g} m"
        return None
    new_line = [tuple(A0 + off * nrm), tuple(A1 + off * nrm)]
    return Offer("line", a, rm, mask, e0, e1, float(piece.area), new_line,
                 [{"polygon": piece, "plane": plane, "to": gain}], "step line", (e0 - e1) * length,
                 notes=[f"the DSM height drops {o:.2f} m {'past' if off > 0 else 'before'} the mesh step, toward {b} "
                        f"(median of {len(offs)} profiles across it, spread {spread:.2f} m)", f"{length:.1f} m long"]
                 + ([f"{gain} has too little DSM of its own: it takes the plane of its DSM with the strip's"] if small else []),
                 lines=[[tuple(A0), tuple(A1)], new_line], names=[a, b])


def outline_dirs(f) -> list[float]:
    """Directions (radians, modulo pi) of the footprint's edges of DIR_EDGE_M or more; the building's
    two directions when there are none. GT roof lines follow the edge they run along, not one mean."""
    got = getattr(f, "_outline_dirs", None)
    if got is not None:
        return got
    out = []
    fp = getattr(f, "footprint", None)
    for part in (getattr(fp, "geoms", [fp]) if fp is not None else []):
        for ring in (part.exterior, *part.interiors):
            q = np.asarray(ring.coords)[:, :2]
            for e in np.diff(q, axis=0):
                if np.hypot(*e) >= DIR_EDGE_M:
                    out.append(math.atan2(e[1], e[0]) % math.pi)
    fam = [f.theta % math.pi, (f.theta + math.pi / 2) % math.pi]
    # an outline edge within DIR_SAME_DEG of the building's directions is that direction: the prism fits
    # lay their lines along it, and the turns must agree with them (case03: edges 0.5-1 deg off it)
    snapped = []
    for r in out:
        d = [abs((r - t + math.pi / 2) % math.pi - math.pi / 2) for t in fam]
        k = int(np.argmin(d))
        snapped.append(fam[k] if d[k] <= math.radians(DIR_SAME_DEG) else r)
    out = sorted(set(snapped)) or fam
    try:
        f._outline_dirs = out
    except AttributeError:
        pass
    return out


def _off_outline(f, ang: float) -> float:
    """Signed angle from the nearest outline direction to `ang` (radians, in (-pi/2, pi/2])."""
    devs = [(ang - r + math.pi / 2) % math.pi - math.pi / 2 for r in outline_dirs(f)]
    return min(devs, key=abs)


def _direction_offer(g: Grid, a: str, b: str, seg, why: dict | None = None) -> Offer | None:
    """An edge between two faces that are not one ridge, hip or valley (a step, a bend between prisms),
    DIR_LONG_M or longer, running a little off the direction of the nearest outline edge: turned about
    its middle onto it. Each face keeps its plane; only the slivers between the old and the new edge
    change hands."""
    why = {} if why is None else why
    f = g.f
    shapely = _shapely()
    c, d, t0, t1, length = seg
    ang = math.atan2(d[1], d[0])
    dev = _off_outline(f, ang)                     # off the nearest outline edge's direction
    why["direction_off_deg"] = round(math.degrees(dev), 1)
    if length < DIR_LONG_M:
        why["direction_dropped"] = f"straight run {length:.1f} m, under {DIR_LONG_M:g} m"
        return None
    if not (math.radians(DIR_MIN_DEG) <= abs(dev) <= math.radians(DIR_MAX_DEG)):
        return None
    m = c + 0.5 * (t0 + t1) * d
    d2 = np.array([math.cos(ang - dev), math.sin(ang - dev)])
    n2 = np.array([-d2[1], d2[0]])
    A0, A1 = c + t0 * d, c + t1 * d
    B0, B1 = m + (t0 - 0.5 * (t0 + t1)) * d2, m + (t1 - 0.5 * (t0 + t1)) * d2
    hull = shapely.MultiPoint([A0, A1, B0, B1]).convex_hull.buffer(0.05)
    A, B = g.polygon(a), g.polygon(b)
    if (np.asarray(A.representative_point().coords[0]) - m) @ n2 < 0:
        n2 = -n2
    side_a = _halfplane(m, n2)
    old = _shared(g, a, b)
    near = old.buffer(1e-2) if old is not None else hull
    to_a = [q for q in _pieces(shapely.intersection(shapely.intersection(B, side_a), hull)) if q.intersects(near) and q.area >= 0.005]
    to_b = [q for q in _pieces(shapely.intersection(shapely.difference(A, side_a), hull)) if q.intersects(near) and q.area >= 0.005]
    if not to_a and not to_b:
        why["direction_dropped"] = "nothing to move"
        return None
    moved = shapely.union_all(to_a + to_b)
    new_a = _snap(shapely.difference(shapely.union_all([A] + to_a), shapely.union_all(to_b) if to_b else shapely.Polygon()))
    new_b = _snap(shapely.difference(shapely.union_all([B] + to_b), shapely.union_all(to_a) if to_a else shapely.Polygon()))
    if new_a.is_empty or new_b.is_empty or moved.area < 0.005:
        why["direction_dropped"] = "nothing to move"
        return None
    if any(q.area < 0.5 for geom in (new_a, new_b) for q in _pieces(geom)):
        why["direction_dropped"] = "turning it would leave a sliver face"
        return None
    rm = V.copy_map(g.rm)
    rm.cells = [cl for cl in rm.cells if (cl.source or cl.id) not in (a, b)]
    pieces = []
    for nm, geom in ((a, new_a), (b, new_b)):
        pl = tuple(g.plane(nm))
        for k, q in enumerate(_pieces(geom)):
            rm.cells.append(Cell(f"{nm}.d{k}", q, pl, nm))
            pieces.append({"polygon": q, "plane": pl, "to": nm})
    inn = shapely.contains_xy(hull.buffer(0.75), f.X, f.Y)
    mask = (g.mask(a) | g.mask(b)) & inn & f.inside & ~f.edge & np.isfinite(f.Z)
    if mask.sum() < 6:
        return None
    after = Grid(f, rm)
    e0, e1 = g.distance(mask), after.distance(mask)
    why.update(direction_before_m=None if e0 is None else round(e0, 3), direction_after_m=None if e1 is None else round(e1, 3))
    if e0 is None or e1 is None or e1 > e0 + DIR_SLACK_M:
        why["direction_dropped"] = f"turning it would fit the DSM more than {DIR_SLACK_M:g} m worse"
        return None
    why["offered"] = True
    return Offer("line", a, rm, mask, e0, e1, float(moved.area), [tuple(B0), tuple(B1)], pieces, "direction",
                 abs(math.degrees(dev)) * length / 100.0,
                 notes=[f"{abs(math.degrees(dev)):.1f} deg off the outline's direction", f"{length:.1f} m long"],
                 lines=[[tuple(A0), tuple(A1)], [tuple(B0), tuple(B1)]], names=[a, b])


def f_ok(g: Grid) -> np.ndarray:
    return g.f.inside & np.isfinite(g.Zd)


def find_lines(rm: RoofMap, frame: V.Frame, report: list | None = None) -> list[Offer]:
    """Ridges, hips, valleys and steps between two faces whose position in plan is off where the DSM has
    them. With `report`, one entry per border checked: what was measured and why nothing was offered."""
    g = Grid(frame, rm)
    out, seen = [], set()
    for a in g.names:
        for b in g.neighbours(a, MIN_LINE_M):
            key = tuple(sorted((a, b)))
            if key in seen:
                continue
            seen.add(key)
            why = {"faces": list(key)}
            if report is not None:
                report.append(why)
            old = _shared(g, a, b)
            if old is None or old.length < MIN_LINE_M:
                why["dropped"] = "shared border too short"
                continue
            mid = np.asarray(old.interpolate(0.5, normalized=True).coords[0])[:2]
            za = float(np.dot(g.plane(a)[:2], mid) + g.plane(a)[2])
            zb = float(np.dot(g.plane(b)[:2], mid) + g.plane(b)[2])
            Pa, Pb = _dsm_plane(g, a), _dsm_plane(g, b)
            for nm, pl, other in ((a, Pa, b), (b, Pb, a)):            # a face with too little DSM of its own:
                if pl is None and (Pa if nm == b else Pb) is not None:  # its neighbour's plane, shifted to its cells
                    base = Pb if nm == a else Pa
                    m = g.mask(nm) & f_ok(g)
                    if m.sum() >= 3:
                        shift = float(np.median(g.Zd[m] - (base[0] * g.f.X[m] + base[1] * g.f.Y[m] + base[2])))
                        if nm == a:
                            Pa = np.array([base[0], base[1], base[2] + shift])
                        else:
                            Pb = np.array([base[0], base[1], base[2] + shift])
            parallel, sep = False, 0.0
            if Pa is not None and Pb is not None:
                parallel = float(np.hypot(Pa[0] - Pb[0], Pa[1] - Pb[1])) < math.tan(math.radians(5.0))
                sep = float(np.dot(Pa[:2] - Pb[:2], mid) + Pa[2] - Pb[2])
            o = None
            try:
                if abs(za - zb) >= STEP_RISE_M or (parallel and abs(sep) >= 0.6 * STEP_RISE_M):
                    why["kind"] = "step" if abs(za - zb) >= STEP_RISE_M else "step in the DSM (planes parallel)"
                    seg = _border(g, a, b)
                    if seg is None:
                        why["dropped"] = "no straight run of 2 m in the border"
                    elif Pa is None or Pb is None:
                        why["dropped"] = "too little DSM under both faces"
                    else:
                        hi = a if (sep > 0 if parallel else za > zb) else b
                        lo = b if hi == a else a
                        o = _step_offer(g, hi, lo, seg, Pa if hi == a else Pb, Pb if hi == a else Pa, why)
                    if o is None and not parallel:
                        j = _joint(g, a, b, face_plane(g, a), face_plane(g, b))
                        if j is not None and j[0] in ("ridge", "valley"):
                            why.update(kind=f"step in the mesh, {j[0]} in the DSM")
                            for k in ("dropped", "off_m", "spread_m", "profiles", "moved_m2", "before_m", "after_m"):
                                why.pop(k, None)
                            o = _ridge_offer(g, a, b, why)
                else:
                    why["kind"] = "ridge"
                    o = _ridge_offer(g, a, b, why)
            except (RoofMapError, ValueError) as e:
                why["dropped"] = f"error: {e}"
                o = None
            if o is None and (str(why.get("kind", "")).startswith("step")
                              or "neither" in str(why.get("dropped", "")) or "parallel" in str(why.get("dropped", ""))):
                seg = _border(g, a, b)
                if seg is not None:
                    try:
                        o = _direction_offer(g, a, b, seg, why)
                    except (RoofMapError, ValueError):
                        o = None
            if o is not None:
                why["offered"] = True
                out.append(o)
    return sorted(out, key=lambda o: -o.severity)


def lines_of(model, building: dict) -> list:
    st = state_of(model, building)
    if st is None:
        return []
    if _LAST.get("lines") is None:
        _LAST["lines"] = find_lines(st[1], st[0])
    return _LAST["lines"]


# --- prisms ---------------------------------------------------------------------------------

# --- prisms from the DSM: faces joined by ridges and hips, separated by steps and valleys ------

def face_plane(g: "Grid", name: str):
    """The DSM plane under a face (robust fit on its tested cells); the mesh plane if too few cells."""
    t = g.mask(name) & g.tested
    if t.sum() < 8:
        return g.plane(name)
    x, y, z = g.f.X[t], g.f.Y[t], g.Zd[t]
    c = _robust_lstsq(np.c_[x, y, np.ones_like(x)], z)
    return (float(c[0]), float(c[1]), float(c[2]))


def _grow(m: np.ndarray, k: int) -> np.ndarray:
    _, ndimage = V._deps()
    return ndimage.binary_dilation(m, np.ones((3, 3), bool), iterations=k)


def _joint(g: "Grid", a: str, b: str, Pa, Pb) -> tuple[str, float] | None:
    """How faces a and b meet in the DSM: ("ridge" | "plane" | "step" | "valley" | "bend", size), None when
    they share no border of at least 1 m. A step is a jump of the DSM between neighbouring cells
    across the border; otherwise the faces' DSM planes decide: each passing above the other face
    is a ridge or hip, each below a valley, nearly the same a plane, one above and one below a bend
    (the planes cross inside a face: one roof side folding into another of the same rise)."""
    ma, mb = g.mask(a), g.mask(b)
    Z = g.f.Z
    ok = g.f.inside & np.isfinite(Z)
    jumps = []
    ny, nx = ma.shape
    for di, dj in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        A = ma[max(0, -di):ny - max(0, di), max(0, -dj):nx - max(0, dj)]
        B = mb[max(0, di):ny - max(0, -di), max(0, dj):nx - max(0, -dj)]
        za = Z[max(0, -di):ny - max(0, di), max(0, -dj):nx - max(0, dj)]
        zb = Z[max(0, di):ny - max(0, -di), max(0, dj):nx - max(0, -dj)]
        oa = ok[max(0, -di):ny - max(0, di), max(0, -dj):nx - max(0, dj)]
        ob = ok[max(0, di):ny - max(0, -di), max(0, dj):nx - max(0, -dj)]
        m = A & B & oa & ob
        jumps.append(np.abs(za[m] - zb[m]))
    jumps = np.concatenate(jumps)
    if len(jumps) * V.COARSE_M < 2.0:
        return None
    jump = float(np.median(jumps))
    if jump >= JOIN_STEP_M:
        return "step", jump
    X, Y = g.f.X, g.f.Y
    at = lambda P, m: P[0] * X[m] + P[1] * Y[m] + P[2]
    ia, ib = ma & g.tested, mb & g.tested
    if ia.sum() < 3 or ib.sum() < 3:
        ia, ib = ma & ok, mb & ok
    da = float(np.median(at(Pb, ia) - at(Pa, ia)))     # > 0: b's plane passes above face a
    db = float(np.median(at(Pa, ib) - at(Pb, ib)))
    if abs(da) < JOIN_FLAT_M and abs(db) < JOIN_FLAT_M:
        return "plane", max(abs(da), abs(db))
    if da > 0 and db > 0:
        return "ridge", min(da, db)
    if da < 0 and db < 0:
        return "valley", min(-da, -db)
    return "bend", min(abs(da), abs(db))


def prism_groups(g: "Grid", min_area: float = 1.0) -> tuple[list[list[str]], dict]:
    """The roof's faces grouped into prisms as the DSM shows them: faces meeting at a ridge or hip
    (each plane passes above the other face) or lying in one plane are joined; a step or a valley
    between them separates them. Returns the groups (largest first) and how each pair meets."""
    names = [n for n in g.names if g.polygon(n).area >= min_area]
    P = {n: face_plane(g, n) for n in names}
    parent = {n: n for n in names}

    def root(n):
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    how = {}
    joins = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            j = _joint(g, a, b, P[a], P[b])
            if j is None:
                continue
            how[(a, b)] = how[(b, a)] = j
            if j[0] in ("ridge", "plane"):
                joins.append((0 if j[0] == "plane" else 1, -j[1], a, b))
    # join the clearest pairs first; never join two groups that hold a pair the DSM separates
    # (a valley, step or bend between two of their faces), so joins do not chain through faces
    members = {n: {n} for n in names}
    for *_, a, b in sorted(joins):
        ra, rb = root(a), root(b)
        if ra == rb:
            continue
        if any(how.get((x, y), ("",))[0] in ("step", "valley", "bend") for x in members[ra] for y in members[rb]):
            continue
        parent[ra] = rb
        members[rb] |= members.pop(ra)
    out: dict = {}
    for n in names:
        out.setdefault(root(n), []).append(n)
    area = lambda grp: sum(g.polygon(n).area for n in grp)
    groups = sorted((sorted(v, key=lambda n: (len(n), n)) for v in out.values()), key=lambda v: -area(v))
    return groups, how


def _terraced_cost(g: "Grid", prisms: list[list[str]]):
    """Over the DSM cells under `prisms` (lists of faces; together one connected area): (the lowest BIC
    among the terraced kinds of roofkinds.JOINED, the BIC of the faces as they are). The cells are those
    inside each prism, the same whether the prisms are fitted apart or together, so that the two can be
    compared. None where the area is not connected or has too few cells to fit."""
    from . import roofkinds as K
    shapely = _shapely()
    f = g.f
    faces = [n for grp in prisms for n in grp]
    parts = _pieces(_snap(shapely.union_all([g.polygon(n) for n in faces])))
    if len(parts) != 1:
        return None
    _, ndimage = V._deps()
    t = np.zeros(g.G.shape, bool)
    for grp in prisms:
        inside = np.zeros(g.G.shape, bool)
        for n in grp:
            inside |= g.mask(n)
        t |= ndimage.binary_erosion(inside, np.ones((3, 3), bool))
    t &= f.inside & ~f.edge & np.isfinite(g.Zd)
    if t.sum() < 12:
        return None
    x, y, z = f.X[t], f.Y[t], g.Zd[t]
    fits = K.pick(x, y, z, parts[0], f.theta, None, kinds=[K.BY_NAME[n] for n in K.JOINED])
    mesh_m = g.distance(t)
    if not fits or mesh_m is None:
        return None
    return fits[0][2]["bic"], K.bic(mesh_m, 3 * len(faces), len(z))


def joined_groups(g: "Grid") -> list[list[str]]:
    """Neighbouring prisms that fit one terraced roof together: each list is the faces of two or more
    prisms of prism_groups() (largest first). No relation between the prisms decides it and no limit of
    its own: two neighbours are taken together when the best terraced kind (roofkinds.JOINED: one level
    roof, a level roof with a strip, level roofs in a row) fitted over both has a lower BIC than the two
    apart, each apart being the better of its own terraced fit and its faces as they are. The pair that
    gains the most is joined first, and so on until no pair gains. A terrace the plane fit cut into
    tilted faces (each laid through the strip and part of the level roof) is found this way: one level
    and one fold over all of it need fewer numbers than a plane per face."""
    cache = _LAST.setdefault("joined", {})
    if id(g.rm) in cache:
        return cache[id(g.rm)]
    if len(cache) > 8:
        cache.clear()
    groups, how = prism_groups(g)
    # kept across the steps of a building by what was fitted (the DSM, each face's outline and plane): after an
    # edit most prisms are as they were
    memo = _LAST.setdefault("terraced", {})
    if len(memo) > 4000:
        memo.clear()
    dsm = (g.Zd.shape, round(float(np.nansum(g.Zd)), 3))
    face = {n: (g.polygon(n).wkb, tuple(round(float(v), 6) for v in g.plane(n))) for grp in groups for n in grp}

    def cost(ks):                       # ks: indices of prisms
        key = (dsm, tuple(sorted(face[n] for k in ks for n in groups[k])))
        if key not in memo:
            memo[key] = _terraced_cost(g, [groups[k] for k in sorted(ks)])
        return memo[key]

    def apart(ks):
        c = cost(ks)
        return None if c is None else min(c)
    sets = [[k] for k in range(len(groups))]
    while len(sets) > 1:
        best = None
        for i, A in enumerate(sets):
            for j in range(i + 1, len(sets)):
                B = sets[j]
                if not any((a, b) in how for ka in A for kb in B for a in groups[ka] for b in groups[kb]):
                    continue
                both, a, b = cost(A + B), apart(A), apart(B)
                if both is None or a is None or b is None:
                    continue            # a prism with too few cells to fit has nothing to compare (on case02 two
                                        # such prisms of 4 m2 were joined because apart they cost nothing)
                gain = a + b - both[0]
                if gain > 0 and (best is None or gain > best[0]):
                    best = (gain, i, j)
        if best is None:
            break
        _, i, j = best
        sets[i] = sets[i] + sets[j]
        del sets[j]
    count = [len(ks) for ks in sets]
    sets = [[n for k in ks for n in groups[k]] for ks in sets]
    out = [sorted(faces, key=lambda n: (len(n), n)) for faces, c in zip(sets, count) if c >= 2]
    cache[id(g.rm)] = sorted(out, key=lambda v: -sum(g.polygon(n).area for n in v))
    return cache[id(g.rm)]


def ridge_axis(planes_shares, theta: float) -> float | None:
    """The building direction (theta or theta + 90 deg, radians) the ridge runs along, read from the
    DSM planes [(share, plane)]: across the direction the pitched planes rise in (share-weighted)."""
    vx = vy = 0.0
    for sh, p in planes_shares:
        if V.pitch_of(p) < LEVEL_PRISM_DEG:
            continue
        ang = math.atan2(p[1], p[0])            # direction of rise in plan (x east, y north)
        w = sh * math.tan(math.radians(V.pitch_of(p)))
        vx += w * math.cos(2 * ang)
        vy += w * math.sin(2 * ang)             # doubled angles: rising and falling the same axis
    if vx == vy == 0.0:
        return None
    rise = 0.5 * math.atan2(vy, vx)
    across = lambda a: abs(math.cos(rise - a))  # 1 when the ridge axis a is across the rise
    return min((theta, theta + math.pi / 2), key=across)


def _envelope(area, planes) -> list:
    """Pieces of `area` where each plane is the lowest: [(polygon, plane)]."""
    shapely = _shapely()
    out = []
    for i, Pi in enumerate(planes):
        piece = area
        for j, Pj in enumerate(planes):
            if i == j:
                continue
            d = np.array([Pj[0] - Pi[0], Pj[1] - Pi[1]])        # Pi <= Pj  <=>  d.p + (cj - ci) >= 0
            if np.hypot(*d) < 1e-9:
                if Pj[2] < Pi[2] or (Pj[2] == Pi[2] and j < i):
                    piece = shapely.Polygon()
                continue
            p0 = -(Pj[2] - Pi[2]) * d / (d @ d)
            piece = shapely.intersection(piece, _halfplane(p0, d))
            if piece.is_empty:
                break
        for q in _pieces(piece) if not piece.is_empty else []:
            out.append((q, tuple(float(v) for v in Pi)))
    return out


def _robust_lstsq(F: np.ndarray, z: np.ndarray, rounds: int = 3) -> np.ndarray:
    keep = np.ones(len(z), bool)
    coef = np.zeros(F.shape[1])
    for _ in range(rounds):
        if keep.sum() < F.shape[1] + 1:
            break
        coef, *_ = np.linalg.lstsq(F[keep], z[keep], rcond=None)
        r = np.abs(z - F @ coef)
        keep = r <= max(float(np.percentile(r, 80)), 0.05)
    return coef


@dataclass
class PrismFit:
    kind: str
    sids: list[str]
    roofmap: RoofMap
    mask: np.ndarray
    before_m: float
    after_m: float
    fitted: dict
    pieces: list


def _same_planes_joined(pieces: list) -> list:
    """Pieces of one plane that touch become one."""
    shapely = _shapely()
    out: list = []
    for q, pl in pieces:
        key = tuple(round(v, 4) for v in pl)
        for item in out:
            if item[2] == key and item[0].buffer(1e-3).intersects(q):
                item[0] = _snap(shapely.union_all([item[0], q]))
                break
        else:
            out.append([q, pl, key])
    return [(q, pl) for q, pl, _ in out]


SHOW_KINDS = 3          # roof kinds listed for each prism (the closest to the DSM after the tier cost)


def kinds_for(g: "Grid", sids: list[str]) -> list:
    """The roof kinds fitted to the DSM under one prism, best first (cached per mesh state):
    [(kind, info, score)]. For prisms taken together (joined_groups) only the terraced kinds."""
    from . import roofkinds as K
    joined = sorted(sids) in [sorted(j) for j in joined_groups(g)]
    key = (id(g.rm), tuple(sorted(sids)))
    cache = _LAST.setdefault("kinds", {})
    if key in cache:
        return cache[key]
    shapely = _shapely()
    f = g.f
    parts = _pieces(_snap(shapely.union_all([g.polygon(s) for s in sids])))
    out = []
    if len(parts) == 1:
        inside = np.zeros(g.G.shape, bool)
        for s in sids:
            inside |= g.mask(s)
        _, ndimage = V._deps()
        t = ndimage.binary_erosion(inside, np.ones((3, 3), bool)) & f.inside & ~f.edge & np.isfinite(g.Zd)
        if t.sum() >= 12:
            x, y, z = f.X[t], f.Y[t], g.Zd[t]
            dp, lab = k_planes(x, y, z, MAX_PLANES, max(6, int(0.1 * len(z))), seed=zlib.crc32(",".join(sids).encode()))
            shares = [((lab == k).mean(), dp[k]) for k in range(len(dp))] if dp else []
            axis = ridge_axis(shares, f.theta)
            mesh_m = g.distance(t)          # the mesh on the same cells as the kinds' distances
            nm = len(sids)                  # faces of the prism in the mesh, and planes of its DSM
            nd = sum(1 for sh, _ in shares if sh >= 0.1) or 1
            span = (max(1, min(nm, nd) - 1), max(nm, nd) + 1)
            if joined:
                span = (1, span[1])     # how many faces these prisms should be is the question itself
            level = all(V.pitch_of(g.plane(s)) < 3.0 for s in sids)
            out = []
            best = PRISM_PICK in ("best", "rule")
            fits = (K.pick if best else K.rank)(x, y, z, parts[0], f.theta, axis, faces=span,
                                                kinds=[K.BY_NAME[n] for n in K.JOINED] if joined else None)
            mesh_bic = K.bic(mesh_m, 3 * nm, len(z)) if best and mesh_m is not None else None
            for k, shape, info, sc in fits:
                if level and k.name != "flat" and k.name not in K.TERRACED:
                    # a level roof stays level: only a simple kind (shed, gable, hip, pyramid) that rises 1 m
                    # or more over it may replace it, never a complex one (on case03 a lean-to and a sawtooth
                    # over level faces each cost 0.02 of hidden BMQI while fitting the DSM much better)
                    if k.tier > 1:
                        continue
                    zz = shape.eval(x, y)
                    rise = float(np.subtract(*np.percentile(zz, [95, 5])))
                    if rise < LEVEL_RISE_M:
                        continue
                out.append((k, {**info, "mesh_m": mesh_m, "prism_faces": nm, "dsm_planes": nd, "faces_allowed": span,
                                **({"mesh_bic": mesh_bic, "mesh_params": 3 * nm} if best else {})}, sc))
            if best:
                # the one kind with the lowest BIC, and only when it beats the mesh as it is (each face
                # a free plane): otherwise the prism is already its best match and is not offered
                _LAST.setdefault("bic_tables", {})[key] = [
                    (k.name, round(i["distance_m"], 4), i["params"], round(i["bic"], 2)) for k, i, _ in out]
                same = None
                if out:
                    shp = next(sh for k, sh, i, _ in fits if k is out[0][0])
                    same = float(np.nanmean(np.abs(shp.eval(x, y) - g.H[t])))
                if PRISM_PICK == "best":
                    out = [(k, {**i, "mesh_gap_m": same}, sc) for k, i, sc in out[:1]
                           if (mesh_bic is None or i["bic"] < mesh_bic) and not (same is not None and same < K.DSM_SIGMA_M)]
                # "rule": every candidate stays listed, best first; the LLM picks with the rule as guidance
    cache[key] = out
    return out


def fit_prism(rm: RoofMap, frame: V.Frame, sids: list[str], kind: str) -> PrismFit:
    from . import roofkinds as K
    rk = K.kind_of(kind)
    kind = {"flat": "box"}.get(rk.name, rk.name)
    shapely = _shapely()
    g = Grid(frame, rm)
    missing = [s for s in sids if s not in g.code]
    if missing:
        raise ValueError(f"no roof surface {', '.join(missing)} in the roof map")
    area = _snap(shapely.union_all([g.polygon(s) for s in sids]))
    parts = _pieces(area)
    if len(parts) != 1:
        raise ValueError("the surfaces named do not form one connected area")
    area = parts[0]
    inside = np.zeros(g.G.shape, bool)
    for s in sids:
        inside |= g.mask(s)
    _, ndimage = V._deps()
    t = ndimage.binary_erosion(inside, np.ones((3, 3), bool)) & frame.inside & ~frame.edge & np.isfinite(g.Zd)
    if t.sum() < 12:
        raise ValueError("too few DSM cells under these surfaces to fit a prism")
    x, y, z = frame.X[t], frame.Y[t], g.Zd[t]
    groups, how = prism_groups(g)
    mine = [grp for grp in groups if set(grp) & set(sids)]
    if len(mine) > 1 and sorted(sids) in [sorted(j) for j in joined_groups(g)]:
        mine = [sorted(sids)]           # prisms that meet at bends, all named: matched together
    if len(mine) > 1:
        cut = []
        for a in mine[0]:
            for grp in mine[1:]:
                for b in grp:
                    if a in sids and b in sids and (a, b) in how:
                        k, size = how[(a, b)]
                        cut.append(f"{a} / {b}: a {k} of {size:.2f} m" if k == "step" else f"{a} / {b}: a {k}")
        raise ValueError("the faces named are more than one prism in the DSM (" + "; ".join(
            "[" + ", ".join(grp) + "]" for grp in mine) + ")" + (f", separated at {'; '.join(cut[:4])}" if cut else "")
            + ": fit one prism at a time")
    if mine and set(mine[0]) - set(sids) and len(mine[0]) > len(sids):
        rest = sorted(set(mine[0]) - set(sids))
        raise ValueError(f"in the DSM this prism also holds {', '.join(rest)} (joined to the faces named by ridges, "
                         f"hips or one plane): name all of {', '.join(mine[0])}")
    min_n = max(6, int(0.1 * len(z)))
    dp, lab = k_planes(x, y, z, MAX_PLANES, min_n, seed=zlib.crc32(",".join(sids).encode()))
    evidence = dsm_planes_text(dp, lab, x, y) if dp else "no plane"
    shares = sorted((((lab == k).mean(), dp[k]) for k in range(len(dp))), key=lambda r: -r[0]) if dp else []
    axis = ridge_axis(shares, frame.theta) if rk.ridge else None
    got = K.fit_kind(rk, x, y, z, area, frame.theta, axis, refined=rk.tier > 1)   # as ranked and listed
    if got is None:
        raise ValueError(f"no {rk.name} ({rk.jp}) fits the DSM over these surfaces")
    shape, fitted = got
    main = [(sh, p) for sh, p in shares if sh >= 0.25 and V.pitch_of(p) >= LEVEL_PRISM_DEG]
    if PRISM_PICK == "best":
        shares, main = [], []           # the kind was chosen by BIC over the DSM: no plane-count refusals
    if kind == "shed" and len(main) >= 2:
        az = [V.azimuth_of(p) for _, p in main[:2]]
        if None not in az and abs((az[0] - az[1] + 180) % 360 - 180) >= 90:
            raise ValueError(f"the DSM under these faces slopes two ways ({evidence}): not one shed")
    if kind in ("gable", "hip") and shares and shares[0][0] >= ONE_PLANE_SHARE:
        raise ValueError(f"the DSM under these faces is one plane ({evidence}): a shed or a box, not a {kind}")
    if kind == "box" and shares and shares[0][0] >= ONE_PLANE_SHARE and V.pitch_of(shares[0][1]) >= 2 * LEVEL_PRISM_DEG:
        raise ValueError(f"the DSM under these faces is one sloped plane ({evidence}): not a box")
    fitted = {**fitted, "dsm": evidence, "code": rk.code}
    if PRISM_PICK != "best" and kind != "box" and fitted.get("pitch", 90.0) < LEVEL_PRISM_DEG:
        raise ValueError(f"the DSM over these faces is level (a {kind} would have a pitch of {fitted['pitch']:.1f} deg): "
                         "that is a box, not a " + kind)
    pieces = _same_planes_joined(shape.pieces(area))
    # a sliver piece of the envelope (under 0.05 m2) goes to the piece it touches most
    big = [[q, pl] for q, pl in pieces if q.area >= 0.05]
    if not big:
        raise ValueError("the prism left no face")
    for q, _ in [p for p in pieces if p[0].area < 0.05]:
        k = max(range(len(big)), key=lambda i: big[i][0].buffer(1e-3).intersection(q).area)
        big[k][0] = _snap(big[k][0].union(q))
    # a face of the kind under NOISE_M2, or nowhere SPIKE_W wide (a strip), would be noise in the roof:
    # it goes to the face of the kind it shares most border with (a cut artefact, not a roof surface)
    shp = _shapely()
    while len(big) > 1:
        def thin(q):
            return q.area < NOISE_M2 or shp.buffer(shp.buffer(q, -SPIKE_W / 2, join_style="mitre"),
                                                    SPIKE_W / 2, join_style="mitre").area < 0.05
        k = next((i for i, (q, _) in enumerate(big) if thin(q)), None)
        if k is None:
            break
        q = big[k][0]
        border = [(float(q.boundary.intersection(o[0].buffer(1e-3)).length), i) for i, o in enumerate(big) if i != k]
        L, j = max(border)
        if L < 0.05:
            break
        big[j][0] = _snap(big[j][0].union(q))
        del big[k]
    pieces = [(q, pl) for q, pl in big]
    steep = [math.degrees(math.atan(math.hypot(pl[0], pl[1]))) for q, pl in pieces if q.area >= 0.5]
    if steep and max(steep) > K.MAX_ROOF_DEG:
        raise ValueError(f"this {rk.name} would have a face at {max(steep):.0f} deg, steeper than a roof "
                         f"({K.MAX_ROOF_DEG:g} deg): a wall, which leaves a hole in the roof")
    out = V.copy_map(rm)
    out.cells = [c for c in out.cells if (c.source or c.id) not in sids]
    base = f"{kind[0].upper()}{sids[0]}"
    for k, (q, pl) in enumerate(pieces):
        for j, qq in enumerate(_pieces(q)):
            out.cells.append(Cell(f"{base}.{k + 1}" + (f"_{j}" if j else ""), qq, pl, f"{base}.{k + 1}"))
    after = Grid(frame, out)
    before = g.distance(t)
    e_after = after.distance(t)
    return PrismFit(kind, list(sids), out, t, before, e_after, fitted, pieces)


def why_not(before_m: float, after_m: float | None, kind: str, offered_after: float | None = None) -> str | None:
    """The keep rule of the underfit and shape actions on the distance alone (None = keep)."""
    if after_m is None:
        return "the DSM distance could not be measured after the edit"
    if AGENT == "evidence":                      # one cap for every structure action: the LLM chose the edit
        if after_m > before_m + FIT_CAP_M:
            return (f"the mean DSM distance over the area is {after_m:.2f} m after the edit (it was {before_m:.2f} m; "
                    f"at most {FIT_CAP_M:g} m worse is allowed)")
        return None
    if kind in ("move_line_direction", "clean_noise"):           # an edge turned onto the building's directions: regularity,
        if after_m > before_m + DIR_SLACK_M:     # kept while the fit to the DSM does not get much worse
            return (f"the mean DSM distance near the edge is {after_m:.2f} m after turning it (it was {before_m:.2f} m; "
                    f"at most {DIR_SLACK_M:g} m worse is allowed)")
        return None
    if kind in ("split_surface", "move_line"):
        need = before_m - KEEP_GAIN * (before_m - (offered_after if offered_after is not None else before_m))
        if after_m > need + 1e-9:
            return (f"the mean DSM distance over the face is {after_m:.2f} m after the edit (it was {before_m:.2f} m; "
                    f"the offer reached {offered_after:.2f} m)")
        return None
    if after_m > before_m + SHAPE_SLACK_M:
        return (f"the prism fits the DSM {after_m - before_m:.2f} m worse on mean over its area "
                f"({before_m:.2f} -> {after_m:.2f} m; at most {SHAPE_SLACK_M:g} m is allowed)")
    return None
