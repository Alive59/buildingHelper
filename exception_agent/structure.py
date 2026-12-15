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
PRISMS = ("gable", "hip", "shed", "box")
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
        _LAST.update(key=key, value=(frame, rm, Grid(frame, rm)), underfit=None)
    return _LAST["value"]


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
    kind: str                       # "split" | "rounded"
    sid: str
    roofmap: RoofMap                # the map with the change made
    mask: np.ndarray                # DSM cells the distance is measured on
    before_m: float
    after_m: float
    area: float
    line: list                      # [(x, y), (x, y)]: the dividing line, clipped to the face
    pieces: list[dict]              # {"polygon", "plane", "to"}: "to" = the surface it joins, or "new"
    how: str                        # "fold" | "step" | "neighbours"
    severity: float
    notes: list[str] = field(default_factory=list)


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


# --- prisms ---------------------------------------------------------------------------------

def _axes(theta: float):
    v = np.array([math.cos(theta), math.sin(theta)])      # along the ridge
    u = np.array([-math.sin(theta), math.cos(theta)])     # across it
    return u, v


def _lin(coef_u: float, const: float, u: np.ndarray) -> tuple[float, float, float]:
    """The plane z = const + coef_u * (u . p) as (a, b, c)."""
    return (float(coef_u * u[0]), float(coef_u * u[1]), float(const))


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


def prism_planes(kind: str, area, x, y, z, theta: float) -> tuple[list, dict] | None:
    """The planes of a prism fitted to DSM cells (x, y, z) over `area`, and what was fitted."""
    if kind == "box":
        h = float(np.median(z))
        return [(0.0, 0.0, h)], {"height": h}
    best = None
    for ang in (theta, theta + math.pi / 2):
        u, v = _axes(ang)
        pu, pv = x * u[0] + y * u[1], x * v[0] + y * v[1]
        ring = np.asarray(area.exterior.coords)[:, :2]
        ru, rv = ring @ u, ring @ v
        u0, u1, v0, v1 = ru.min(), ru.max(), rv.min(), rv.max()
        if kind == "shed":
            c = _robust_lstsq(np.c_[np.ones_like(pu), pu], z)
            planes = [_lin(c[1], c[0], u)]
            fitted = {"pitch": math.degrees(math.atan(abs(c[1])))}
        elif kind == "gable":
            got = None
            w = u1 - u0
            for ur in np.linspace(u0 + 0.15 * w, u1 - 0.15 * w, 29):
                c = _robust_lstsq(np.c_[np.ones_like(pu), -np.abs(pu - ur)], z)
                e = float(np.abs(z - (c[0] - c[1] * np.abs(pu - ur))).mean())
                if c[1] > 0 and (got is None or e < got[0]):
                    got = (e, ur, c)
            if got is None:
                continue
            _, ur, (h, s) = got
            planes = [_lin(s, h - s * ur, u), _lin(-s, h + s * ur, u)]
            fitted = {"pitch": math.degrees(math.atan(s)), "ridge_height": float(h)}
        elif kind == "hip":
            if (u1 - u0) > (v1 - v0):
                continue            # the ridge runs along the long side: the other axis
            d = np.minimum.reduce([pu - u0, u1 - pu, pv - v0, v1 - pv])
            c = _robust_lstsq(np.c_[np.ones_like(d), d], z)
            e0, s = float(c[0]), float(c[1])
            if s <= 0:
                continue
            planes = [_lin(s, e0 - s * u0, u), _lin(-s, e0 + s * u1, u), _lin(s, e0 - s * v0, v), _lin(-s, e0 + s * v1, v)]
            fitted = {"pitch": math.degrees(math.atan(s)), "eave_height": e0,
                      "ridge_height": float(e0 + s * min(u1 - u0, v1 - v0) / 2)}
        else:
            raise ValueError(f"unknown prism {kind!r}")
        P = np.asarray(planes)
        zz = np.min(P[:, 0][None, :] * x[:, None] + P[:, 1][None, :] * y[:, None] + P[:, 2][None, :], axis=1)
        e = float(np.abs(z - zz).mean())
        if best is None or e < best[0]:
            best = (e, planes, {**fitted, "ridge_deg": (90 - math.degrees(ang)) % 180})
    if best is None:
        return None
    return best[1], best[2]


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


def fit_prism(rm: RoofMap, frame: V.Frame, sids: list[str], kind: str) -> PrismFit:
    if kind not in PRISMS:
        raise ValueError(f"the prisms are {', '.join(PRISMS)}")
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
    got = prism_planes(kind, area, x, y, z, frame.theta)
    if got is None:
        raise ValueError(f"no {kind} fits the DSM over these surfaces (its pitch would not be positive)")
    planes, fitted = got
    if kind != "box" and fitted.get("pitch", 90.0) < LEVEL_PRISM_DEG:
        raise ValueError(f"the DSM over these faces is level (a {kind} would have a pitch of {fitted['pitch']:.1f} deg): "
                         "that is a box, not a " + kind)
    pieces = _envelope(area, planes)
    # a sliver piece of the envelope (under 0.05 m2) goes to the piece it touches most
    big = [[q, pl] for q, pl in pieces if q.area >= 0.05]
    if not big:
        raise ValueError("the prism left no face")
    for q, _ in [p for p in pieces if p[0].area < 0.05]:
        k = max(range(len(big)), key=lambda i: big[i][0].buffer(1e-3).intersection(q).area)
        big[k][0] = _snap(big[k][0].union(q))
    pieces = [(q, pl) for q, pl in big]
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
    if kind == "split_surface":
        need = before_m - KEEP_GAIN * (before_m - (offered_after if offered_after is not None else before_m))
        if after_m > need + 1e-9:
            return (f"the mean DSM distance over the face is {after_m:.2f} m after the edit (it was {before_m:.2f} m; "
                    f"the offer reached {offered_after:.2f} m)")
        return None
    if after_m > before_m + SHAPE_SLACK_M:
        return (f"the prism fits the DSM {after_m - before_m:.2f} m worse on mean over its area "
                f"({before_m:.2f} -> {after_m:.2f} m; at most {SHAPE_SLACK_M:g} m is allowed)")
    return None
