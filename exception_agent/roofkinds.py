"""Roof kinds of the PLATEAU code list (bldg:roofType, Building_roofType.xml), each as a shape
that can be fitted to DSM cells over one prism's plan area and turned into roof-map pieces.

A shape is a small tree: planes, lower / upper envelopes of shapes, and cuts of the plan by a
straight line (one shape on each side, which makes vertical steps possible). Every kind here is
fitted along one of the building's two directions: u runs across the ridge, v along it.

Kinds of the code list left out, because they have no parametric form of planes: 25 shell,
26 catenary, 27 membrane, 28 other, 9020 unknown; 22 corner-clipped (sumikiri) is a clipped plan
outline under gable or hip planes, which the gable and hip fits already follow over any outline.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


def _shapely():
    import shapely
    return shapely


# --- shapes ----------------------------------------------------------------------------------

class Plane:
    def __init__(self, a, b, c, uv=None):
        self.p = (float(a), float(b), float(c))
        self.uv = uv            # (A, B, C, eu, ev) when made as z = A u + B v + C: refined in that form

    def set_uv(self, A, B, C):
        _, _, _, eu, ev = self.uv
        self.uv = (A, B, C, eu, ev)
        self.p = (float(A * eu[0] + B * ev[0]), float(A * eu[1] + B * ev[1]), float(C))

    def eval(self, x, y):
        a, b, c = self.p
        return a * x + b * y + c

    def pieces(self, region):
        return [(region, self.p)] if not region.is_empty else []

    def planes(self):
        return [self.p]


class Env:
    """The lowest (lower=True) or highest of its children at every point."""

    def __init__(self, children, lower=True):
        self.kids, self.lower = list(children), lower

    def eval(self, x, y):
        zs = [k.eval(x, y) for k in self.kids]
        return np.minimum.reduce(zs) if self.lower else np.maximum.reduce(zs)

    def pieces(self, region):
        from .structure import _envelope, _pieces
        cells = [(region, [])]
        for k in self.kids:
            nxt = []
            for poly, pls in cells:
                for q, pl in k.pieces(poly):
                    nxt.append((q, pls + [pl]))
            cells = nxt
        out = []
        for poly, pls in cells:
            if not self.lower:
                pls = [(-a, -b, -c) for a, b, c in pls]
            for q, (a, b, c) in _envelope(poly, pls):
                for qq in _pieces(q):
                    out.append((qq, (a, b, c) if self.lower else (-a, -b, -c)))
        return out

    def planes(self):
        return [p for k in self.kids for p in k.planes()]


class Cut:
    """`left` where n . p <= d, `right` elsewhere."""

    def __init__(self, n, d, left, right):
        self.n, self.d, self.left, self.right = np.asarray(n, float), float(d), left, right

    def eval(self, x, y):
        s = x * self.n[0] + y * self.n[1] <= self.d
        return np.where(s, self.left.eval(x, y), self.right.eval(x, y))

    def pieces(self, region):
        from .structure import _halfplane
        shapely = _shapely()
        p0 = self.n * self.d / (self.n @ self.n)
        a = shapely.intersection(region, _halfplane(p0, -self.n))
        b = shapely.intersection(region, _halfplane(p0, self.n))
        return (self.left.pieces(a) if not a.is_empty else []) + (self.right.pieces(b) if not b.is_empty else [])

    def planes(self):
        return self.left.planes() + self.right.planes()


# --- the fitting frame -------------------------------------------------------------------------

@dataclass
class Ctx:
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    ang: float                  # direction the ridge runs along (radians, from x / east)
    area: object
    u: np.ndarray = field(init=False)
    v: np.ndarray = field(init=False)

    def __post_init__(self):
        self.ev = np.array([math.cos(self.ang), math.sin(self.ang)])     # along the ridge
        self.eu = np.array([-math.sin(self.ang), math.cos(self.ang)])    # across it
        self.u = self.x * self.eu[0] + self.y * self.eu[1]
        self.v = self.x * self.ev[0] + self.y * self.ev[1]
        ring = np.asarray(self.area.exterior.coords)[:, :2]
        ru, rv = ring @ self.eu, ring @ self.ev
        self.u0, self.u1, self.v0, self.v1 = float(ru.min()), float(ru.max()), float(rv.min()), float(rv.max())

    def plane(self, A, B, C) -> Plane:
        """z = A u + B v + C as a plan plane."""
        return Plane(A * self.eu[0] + B * self.ev[0], A * self.eu[1] + B * self.ev[1], C,
                     uv=(float(A), float(B), float(C), self.eu, self.ev))

    def cut_u(self, k, left, right) -> Cut:
        return Cut(self.eu, k, left, right)

    def cut_v(self, k, left, right) -> Cut:
        return Cut(self.ev, k, left, right)

    @property
    def du(self):
        return np.minimum(self.u - self.u0, self.u1 - self.u)

    @property
    def dv(self):
        return np.minimum(self.v - self.v0, self.v1 - self.v)


def lstsq(F, z, rounds=3):
    keep = np.ones(len(z), bool)
    coef = np.zeros(F.shape[1])
    for _ in range(rounds):
        if keep.sum() < F.shape[1] + 1:
            break
        coef, *_ = np.linalg.lstsq(F[keep], z[keep], rcond=None)
        r = np.abs(z - F @ coef)
        keep = r <= max(float(np.percentile(r, 80)), 0.05)
    return coef


def err(shape, c: Ctx) -> float:
    return float(np.abs(c.z - shape.eval(c.x, c.y)).mean())


def _parts(shape, planes, cuts):
    if isinstance(shape, Plane):
        if all(shape is not q for q in planes):
            planes.append(shape)
    elif isinstance(shape, Env):
        for k in shape.kids:
            _parts(k, planes, cuts)
    elif isinstance(shape, Cut):
        if all(shape is not q for q in cuts):
            cuts.append(shape)
        _parts(shape.left, planes, cuts)
        _parts(shape.right, planes, cuts)


def _eave_of(q: Plane, c: Ctx):
    """(coordinate index, eave place) of a plane sloping along u or along v alone: its low side on the
    u/v rectangle; None for any other plane."""
    if q.uv is None:
        return None
    A, B, _, _, _ = q.uv
    if abs(A) > 1e-9 and abs(B) <= 1e-9:
        return 0, (c.u0 if A > 0 else c.u1)
    if abs(B) > 1e-9 and abs(A) <= 1e-9:
        return 1, (c.v0 if B > 0 else c.v1)
    return None


def refine(shape, c: Ctx, maxfev: int = 1500, tie_eave: bool = False) -> float:
    """Every free number of the shape (each plane's slope along its own direction and its height,
    each cut line's place) moved together to lower the mean |DSM - roof|, keeping the kind: planes
    keep their direction, shared planes stay shared. With `tie_eave` the planes sloping along u or v
    alone keep one eave height (hip kinds: so each hip line still runs into the corner of the
    rectangle, LIAO 2026-12-17). Returns the distance after (in place)."""
    from scipy.optimize import minimize
    planes, cuts = [], []
    _parts(shape, planes, cuts)
    tied = [(q, _eave_of(q, c)) for q in planes] if tie_eave else []
    tied = [(q, ea) for q, ea in tied if ea is not None]
    tied_ids = {id(q) for q, _ in tied}
    slots = []                                  # (object, field)
    for q in planes:
        if q.uv is not None:
            A, B, C, _, _ = q.uv
            if abs(A) > 1e-9:
                slots.append((q, 0))
            if abs(B) > 1e-9:
                slots.append((q, 1))
            if id(q) not in tied_ids:
                slots.append((q, 2))
        else:
            slots.append((q, 3))                # a plane made in plan form: its height only
    slots += [(k, 4) for k in cuts]
    if tied:
        slots.append((None, 5))                 # the one eave height of the tied planes

    def eave_z(q, ea):
        A, B, C, _, _ = q.uv
        return (A if ea[0] == 0 else B) * ea[1] + C

    def get():
        out = []
        for o, f in slots:
            out.append(float(np.median([eave_z(q, ea) for q, ea in tied])) if f == 5 else
                       o.uv[f] if f < 3 else (o.p[2] if f == 3 else o.d))
        return np.array(out, float)

    def put(vec):
        e = None
        for (o, f), v in zip(slots, vec):
            if f == 5:
                e = float(v)
            elif f < 3:
                A, B, C, _, _ = o.uv
                o.set_uv(*(v if i == f else w for i, w in enumerate((A, B, C))))
            elif f == 3:
                o.p = (o.p[0], o.p[1], float(v))
            else:
                o.d = float(v)
        if e is not None:
            for q, ea in tied:
                A, B, _, _, _ = q.uv
                q.set_uv(A, B, e - (A if ea[0] == 0 else B) * ea[1])

    x0 = get()
    e0 = err(shape, c)
    if not slots:
        return e0
    # cut places in metres, slopes as they are: scale the first simplex step to each
    step = np.array([0.4 if f == 4 else (0.3 if f in (2, 3, 5) else 0.05) for _, f in slots])
    res = minimize(lambda v: (put(x0 + v * step), err(shape, c))[1], np.zeros(len(x0)), method="Powell",
                   options={"maxfev": maxfev, "xtol": 1e-3, "ftol": 1e-5})
    if res.fun < e0:
        put(x0 + res.x * step)
        return float(res.fun)
    put(x0)
    return e0


def _deg(s):
    return math.degrees(math.atan(abs(s)))


# --- the kinds -------------------------------------------------------------------------------

def _gable_at(c: Ctx, ur, sel=None):
    """Symmetric gable with its ridge at u = ur over the cells `sel`: (h, s) or None."""
    m = np.ones(len(c.z), bool) if sel is None else sel
    if m.sum() < 6:
        return None
    h, s = lstsq(np.c_[np.ones(m.sum()), -np.abs(c.u[m] - ur)], c.z[m])
    return (float(h), float(s)) if s > 0 else None


def _gable_shape(c: Ctx, ur, h, s):
    return Env([c.plane(s, 0, h - s * ur), c.plane(-s, 0, h + s * ur)])


def _best_gable(c: Ctx, sel=None, lo=None, hi=None, n=29):
    lo = c.u0 if lo is None else lo
    hi = c.u1 if hi is None else hi
    w = hi - lo
    best = None
    for ur in np.linspace(lo + 0.15 * w, hi - 0.15 * w, n):
        g = _gable_at(c, ur, sel)
        if g is None:
            continue
        m = np.ones(len(c.z), bool) if sel is None else sel
        e = float(np.abs(c.z[m] - (g[0] - g[1] * np.abs(c.u[m] - ur))).mean())
        if best is None or e < best[0]:
            best = (e, ur, g)
    return best


def fit_flat(c: Ctx):
    h = float(np.median(c.z))
    return Plane(0, 0, h), {"height": h}


def fit_shed(c: Ctx):
    A, C = lstsq(np.c_[c.u, np.ones_like(c.u)], c.z)
    return c.plane(A, 0, C), {"pitch": _deg(A)}


def fit_gable(c: Ctx):
    best = _best_gable(c)
    if best is None:
        return None
    _, ur, (h, s) = best
    return _gable_shape(c, ur, h, s), {"pitch": _deg(s), "ridge_height": h}


def _ring(c: Ctx, _d, s, e):
    """The planes z = e + s * (distance to each side of the u/v rectangle)."""
    return [c.plane(s, 0, e - s * c.u0), c.plane(-s, 0, e + s * c.u1),
            c.plane(0, s, e - s * c.v0), c.plane(0, -s, e + s * c.v1)]


def fit_hip(c: Ctx):
    """Sides and ends meeting at a ridge, each pair with its own pitch, one eave height."""
    du, dv = c.du, c.dv
    e, s, s2 = float(np.percentile(c.z, 10)), 0.4, 0.4
    for _ in range(6):
        side = s * du <= s2 * dv
        e, s, s2 = (float(v) for v in lstsq(np.c_[np.ones_like(du), np.where(side, du, 0), np.where(side, 0, dv)], c.z))
        if s <= 0 or s2 <= 0:
            return None
    shape = Env([c.plane(s, 0, e - s * c.u0), c.plane(-s, 0, e + s * c.u1),
                 c.plane(0, s2, e - s2 * c.v0), c.plane(0, -s2, e + s2 * c.v1)])
    return shape, {"pitch": _deg(s), "end_pitch": _deg(s2), "eave_height": e}


def fit_pyramid(c: Ctx, n: int = 4):
    """One pitch on every side of a regular n-gon around the area (n = 4: the u/v rectangle)."""
    if n == 4:
        d = np.minimum(c.du, c.dv)
        e, s = lstsq(np.c_[np.ones_like(d), d], c.z)
        if s <= 0:
            return None
        return Env(_ring(c, d, s, e)), {"pitch": _deg(s), "eave_height": float(e)}
    cen = np.asarray(c.area.centroid.coords[0])
    ring = np.asarray(c.area.exterior.coords)[:, :2] - cen
    normals = [np.array([math.cos(c.ang + 2 * math.pi * k / n), math.sin(c.ang + 2 * math.pi * k / n)]) for k in range(n)]
    apo = max(float((ring @ nk).max()) for nk in normals)
    P = np.c_[c.x - cen[0], c.y - cen[1]]
    d = np.min([apo - P @ nk for nk in normals], axis=0)
    e, s = lstsq(np.c_[np.ones_like(d), d], c.z)
    if s <= 0:
        return None
    # z = e + s (apo - (p - cen) . n_k)
    planes = [Plane(-s * nk[0], -s * nk[1], e + s * apo + s * (cen @ nk)) for nk in normals]
    return Env(planes), {"pitch": _deg(s), "eave_height": float(e), "sides": n}


def fit_half_hip(c: Ctx):
    """A gable whose ridge ends are hipped above a clip height (袴腰 / 半切妻)."""
    du, dv = c.du, c.dv
    e, s, e2, s2 = float(np.percentile(c.z, 10)), 0.4, float(np.percentile(c.z, 60)), 0.8
    for _ in range(8):
        side = e + s * du <= e2 + s2 * dv
        F = np.c_[side, np.where(side, du, 0), ~side, np.where(side, 0, dv)].astype(float)
        e, s, e2, s2 = (float(v) for v in lstsq(F, c.z))
        if s <= 0 or s2 <= 0:
            return None
    if e2 < e + 0.3:
        return None          # the ends reach down to the eaves: a hip
    shape = Env([c.plane(s, 0, e - s * c.u0), c.plane(-s, 0, e + s * c.u1),
                 c.plane(0, s2, e2 - s2 * c.v0), c.plane(0, -s2, e2 + s2 * c.v1)])
    return shape, {"pitch": _deg(s), "end_pitch": _deg(s2), "eave_height": e, "clip_height": e2}


def fit_irimoya(c: Ctx):
    """Hip below, gable above: the ends are hipped up to a height, above which the gable sides
    stand on a vertical gable wall (入母屋)."""
    g = fit_gable(c)
    if g is None:
        return None
    best = None
    L = c.v1 - c.v0
    for f in np.linspace(0.05, 0.45, 17):
        dk = f * L
        end = c.dv < dk
        du, dv = c.du, c.dv
        e, s, s2 = float(np.percentile(c.z, 10)), 0.4, 0.4
        ok = True
        for _ in range(6):
            hipped = end & (s2 * dv < s * du)
            F = np.c_[np.ones_like(du), np.where(hipped, 0, du), np.where(hipped, dv, 0)]
            e, s, s2 = (float(v) for v in lstsq(F, c.z))
            if s <= 0 or s2 <= 0:
                ok = False
                break
        if not ok:
            continue
        sides = Env([c.plane(s, 0, e - s * c.u0), c.plane(-s, 0, e + s * c.u1)])
        lo_end = Env([sides, c.plane(0, s2, e - s2 * c.v0)])
        hi_end = Env([sides, c.plane(0, -s2, e + s2 * c.v1)])
        shape = c.cut_v(c.v0 + dk, lo_end, c.cut_v(c.v1 - dk, sides, hi_end))
        er = err(shape, c)
        if best is None or er < best[0]:
            best = (er, shape, {"pitch": _deg(s), "end_pitch": _deg(s2), "eave_height": e, "gable_from_end_m": dk})
    return (best[1], best[2]) if best else None


def _two_tier(c: Ctx, d, steep_below: bool, hip: bool):
    """Pitch changing at a distance db from the eaves (d = distance to the eaves): gambrel and
    mansard steep below, shikoro gentle below; the two tiers may meet at a small step."""
    best = None
    dmax = float(d.max())
    for f in np.linspace(0.2, 0.7, 11):
        db = f * dmax
        lo = d < db
        if lo.sum() < 6 or (~lo).sum() < 6:
            continue
        e1, s1 = lstsq(np.c_[np.ones(lo.sum()), d[lo]], c.z[lo])
        e2, s2 = lstsq(np.c_[np.ones((~lo).sum()), d[~lo]], c.z[~lo])
        if s1 <= 0 or s2 < -1e-3 or (steep_below and s1 <= s2 + 0.05) or (not steep_below and s2 <= s1 + 0.05):
            continue
        if hip:
            low = Env(_ring(c, d, s1, e1))
            high = Env(_ring(c, d, s2, e2)) if s2 > 1e-3 else Plane(0, 0, e2 + s2 * dmax)
            inner = c.cut_u(c.u0 + db, low, c.cut_u(c.u1 - db, c.cut_v(c.v0 + db, low, c.cut_v(c.v1 - db, high, low)), low))
            shape = inner
        else:
            low = Env([c.plane(s1, 0, e1 - s1 * c.u0), c.plane(-s1, 0, e1 + s1 * c.u1)])
            high = Env([c.plane(s2, 0, e2 - s2 * c.u0), c.plane(-s2, 0, e2 + s2 * c.u1)])
            shape = c.cut_u(c.u0 + db, low, c.cut_u(c.u1 - db, high, low))
        er = err(shape, c)
        if best is None or er < best[0]:
            best = (er, shape, {"lower_pitch": _deg(s1), "upper_pitch": _deg(s2), "break_from_eave_m": float(db),
                                "step_m": float((e2 + s2 * db) - (e1 + s1 * db))})
    return (best[1], best[2]) if best else None


def fit_gambrel(c: Ctx):
    return _two_tier(c, c.du, True, False)


def fit_shikoro(c: Ctx):
    return _two_tier(c, c.du, False, False)


def fit_mansard(c: Ctx):
    return _two_tier(c, np.minimum(c.du, c.dv), True, True)


def fit_asym_gable(c: Ctx):
    """Two sides of their own pitch and eave height, the ridge where they meet (招き)."""
    g = _best_gable(c)
    if g is None:
        return None
    ur = g[1]
    for _ in range(8):
        left = c.u <= ur
        F = np.c_[left, np.where(left, c.u, 0), ~left, np.where(left, 0, c.u)].astype(float)
        a1, s1, a2, s2 = (float(v) for v in lstsq(F, c.z))
        if s1 <= 0 or s2 >= 0 or abs(s1 - s2) < 1e-6:
            return None
        ur = (a2 - a1) / (s1 - s2)
        if not (c.u0 < ur < c.u1):
            return None
    shape = Env([c.plane(s1, 0, a1), c.plane(s2, 0, a2)])
    return shape, {"pitch_a": _deg(s1), "pitch_b": _deg(s2), "ridge_from_side_m": ur - c.u0}


def fit_butterfly(c: Ctx):
    """Two sides falling to a valley (V)."""
    uv = 0.5 * (c.u0 + c.u1)
    for _ in range(8):
        left = c.u <= uv
        F = np.c_[left, np.where(left, c.u, 0), ~left, np.where(left, 0, c.u)].astype(float)
        a1, s1, a2, s2 = (float(v) for v in lstsq(F, c.z))
        if s1 >= 0 or s2 <= 0:
            return None
        uv = (a2 - a1) / (s1 - s2)
        if not (c.u0 < uv < c.u1):
            return None
    return Env([c.plane(s1, 0, a1), c.plane(s2, 0, a2)], lower=False), {"pitch_a": _deg(s1), "pitch_b": _deg(s2)}


def _split(c: Ctx, along_v: bool, fit_a, fit_b, min_step=0.3, fracs=np.linspace(0.25, 0.75, 11)):
    """Two shapes on either side of a line across u (or v), meeting at a step."""
    t, t0, t1 = (c.v, c.v0, c.v1) if along_v else (c.u, c.u0, c.u1)
    best = None
    fracs = list(fracs)
    step = (fracs[1] - fracs[0]) if len(fracs) > 1 else 0.05
    for f in fracs + [None]:
        if f is None:                       # a finer pass around the best line
            if best is None:
                break
            f0 = (best[2]["split_from_side_m"]) / (t1 - t0)
            extra = [f0 + d for d in np.linspace(-step, step, 9) if d]
            fracs_fine = extra
        else:
            fracs_fine = [f]
        for f in fracs_fine:
            k = t0 + f * (t1 - t0)
            A, B = t <= k, t > k
            if A.sum() < 8 or B.sum() < 8:
                continue
            ra, rb = fit_a(c, A, t0, k), fit_b(c, B, k, t1)
            if ra is None or rb is None:
                continue
            shape = (c.cut_v if along_v else c.cut_u)(k, ra[0], rb[0])
            er = err(shape, c)
            if best is None or er < best[0]:
                best = (er, shape, {**{f"a_{kk}": vv for kk, vv in ra[1].items()}, **{f"b_{kk}": vv for kk, vv in rb[1].items()},
                                    "split_from_side_m": float(k - t0)})
    if best is None:
        return None
    # the two shapes must stand apart at the line (else it is one roof)
    return best[1], best[2]


def _shed_on(c, m, lo, hi):
    if m.sum() < 6:
        return None
    A, C = lstsq(np.c_[c.u[m], np.ones(m.sum())], c.z[m])
    return c.plane(A, 0, C), {"pitch": _deg(A), "slope": float(A)}


def _gable_on(c, m, lo, hi, along_v=False):
    b = _best_gable(c, m, None if along_v else lo, None if along_v else hi, n=13)
    if b is None:
        return None
    _, ur, (h, s) = b
    return _gable_shape(c, ur, h, s), {"pitch": _deg(s), "ridge_height": h}


def _step_at(shape: Cut, c: Ctx) -> float:
    """How far apart the two sides of a cut stand on the cut line itself (median, m)."""
    n, d = shape.n, shape.d
    off = (c.x * n[0] + c.y * n[1] - d) / (n @ n)
    m = np.abs(off) < 0.75
    if m.sum() < 3:
        return 0.0
    px, py = c.x[m] - off[m] * n[0], c.y[m] - off[m] * n[1]
    return float(np.median(np.abs(shape.left.eval(px, py) - shape.right.eval(px, py))))


def fit_lean_to(c: Ctx):
    """Two sheds rising the same way, the lower one under the higher one's eave (差し掛け)."""
    r = _split(c, False, _shed_on, _shed_on)
    if r is None or r[1]["a_slope"] * r[1]["b_slope"] <= 0 or _step_at(r[0], c) < 0.3:
        return None
    return r


def fit_overlap(c: Ctx):
    """Two sides rising toward each other, one riding over the other at the ridge (乗り越し)."""
    r = _split(c, False, _shed_on, _shed_on)
    if r is None or not (r[1]["a_slope"] > 0 > r[1]["b_slope"]) or _step_at(r[0], c) < 0.3:
        return None
    return r


def fit_m(c: Ctx):
    """Two gables side by side with a valley between (M)."""
    r = _split(c, False, _gable_on, _gable_on)
    return r


def fit_split_ridge(c: Ctx):
    """Two gables end to end along the ridge, their ridges not in line (棟違い)."""
    r = _split(c, True, lambda c_, m, lo, hi: _gable_on(c_, m, lo, hi, True),
               lambda c_, m, lo, hi: _gable_on(c_, m, lo, hi, True))
    if r is None or _step_at(r[0], c) < 0.3:
        return None
    return r


def fit_asym_with_lean_to(c: Ctx):
    """An asymmetric gable with a lower shed under one eave (下屋付招き)."""
    best = None
    for flip in (False, True):
        def ga(c_, m, lo, hi):
            return _gable_on(c_, m, lo, hi)
        r = _split(c, False, _shed_on if flip else ga, ga if flip else _shed_on, fracs=np.linspace(0.6, 0.85, 6) if not flip else np.linspace(0.15, 0.4, 6))
        if r is None or _step_at(r[0], c) < 0.3:
            continue
        er = err(r[0], c)
        if best is None or er < best[0]:
            best = (er, r)
    return best[1] if best else None


def fit_monitor(c: Ctx):
    """A gable with a raised small gable along its ridge (越屋根)."""
    g = _best_gable(c)
    if g is None:
        return None
    _, ur, (h, s) = g
    base = _gable_shape(c, ur, h, s)
    best = None
    W = c.u1 - c.u0
    for f in (0.1, 0.15, 0.2, 0.25, 0.3):
        w = f * W / 2
        band = np.abs(c.u - ur) < w
        if band.sum() < 8:
            continue
        gb = _gable_at(c, ur, ~band)
        gt = _gable_at(c, ur, band)
        if gb is None or gt is None or gt[0] < gb[0] + 0.3:
            continue
        base = _gable_shape(c, ur, *gb)
        top = _gable_shape(c, ur, *gt)
        shape = c.cut_u(ur - w, base, c.cut_u(ur + w, top, base))
        er = err(shape, c)
        if best is None or er < best[0]:
            best = (er, shape, {"pitch": _deg(gb[1]), "monitor_width_m": 2 * w, "monitor_rise_m": gt[0] - gb[0]})
    return (best[1], best[2]) if best else None


def fit_sawtooth(c: Ctx):
    """Teeth of one pitch rising the same way, each ending at a vertical face (鋸)."""
    best = None
    for n in range(2, 7):
        p = (c.u1 - c.u0) / n
        for flip in (False, True):
            ph = ((c.u - c.u0) % p) if not flip else ((c.u1 - c.u) % p)
            e, s = lstsq(np.c_[np.ones_like(ph), ph], c.z)
            if s <= 0:
                continue
            shape = None
            for k in range(n - 1, -1, -1):
                lo, hi = c.u0 + k * p, c.u0 + (k + 1) * p
                pl = c.plane(s, 0, e - s * lo) if not flip else c.plane(-s, 0, e + s * hi)
                shape = pl if shape is None else c.cut_u(hi, pl, shape)
            er = err(shape, c)
            if best is None or er < best[0]:
                best = (er, shape, {"pitch": _deg(s), "teeth": n})
    return (best[1], best[2]) if best else None


def _arc_facets(c: Ctx, profile, n=8):
    """A shape of n strips across u whose planes are chords of z = profile(u)."""
    ks = np.linspace(c.u0, c.u1, n + 1)
    shape = None
    for i in range(n - 1, -1, -1):
        a, b = ks[i], ks[i + 1]
        za, zb = profile(a), profile(b)
        A = (zb - za) / (b - a)
        pl = c.plane(A, 0, za - A * a)
        shape = pl if shape is None else c.cut_u(b, pl, shape)
    return shape


def fit_arch(c: Ctx):
    """A barrel vault: a circular arc across the ridge (アーチ), as 8 flat strips."""
    u, z = c.u, c.z
    F = np.c_[u, z, np.ones_like(u)]
    rhs = u ** 2 + z ** 2
    (A, B, C) = lstsq(F, rhs)
    uc, zc = A / 2, B / 2
    R2 = C + uc ** 2 + zc ** 2
    if R2 <= 0:
        return None
    R = math.sqrt(R2)
    half = (c.u1 - c.u0) / 2
    if R < half * 0.9 or not (c.u0 < uc < c.u1):
        return None
    prof = lambda t: zc + math.sqrt(max(R2 - (t - uc) ** 2, 0.0))
    return _arc_facets(c, prof), {"radius_m": R, "crown_height": zc + R}


def fit_dome(c: Ctx):
    """A spherical dome (ドーム) as the lower envelope of tangent planes around its crown."""
    x, y, z = c.x, c.y, c.z
    F = np.c_[x, y, z, np.ones_like(x)]
    A, B, Cz, D = lstsq(F, x ** 2 + y ** 2 + z ** 2)
    cx, cy, cz = A / 2, B / 2, Cz / 2
    R2 = D + cx ** 2 + cy ** 2 + cz ** 2
    if R2 <= 0:
        return None
    R = math.sqrt(R2)
    planes = [Plane(0, 0, cz + R)]
    for elev in (60, 35, 12):
        for k in range(8):
            az = 2 * math.pi * k / 8 + math.radians(22.5 if elev == 35 else 0)
            nz = math.sin(math.radians(elev))
            nx_, ny_ = math.cos(math.radians(elev)) * math.cos(az), math.cos(math.radians(elev)) * math.sin(az)
            px, py, pz = cx + R * nx_, cy + R * ny_, cz + R * nz
            # tangent plane n . (p - P) = 0  ->  z = pz - (nx (x - px) + ny (y - py)) / nz
            planes.append(Plane(-nx_ / nz, -ny_ / nz, pz + (nx_ * px + ny_ * py) / nz))
    return Env(planes), {"radius_m": R, "crown_height": cz + R}


# --- terraces ----------------------------------------------------------------------------------
# Not in the PLATEAU code list (there every terrace is a flat roof of its own): setback floors, each a
# level roof that may end in a short sloped strip above the wall down to the next (LIAO 2026-12-21:
# terraces come through the prism matching, as kinds fitted to the DSM and ranked with the others).

def fit_terrace(c: Ctx):
    """A level roof with a sloped strip along one edge: the level, the fold's place and the strip's
    pitch are fitted (the fold is where the strip's plane meets the level)."""
    best = None
    span = c.u1 - c.u0
    for k in np.linspace(c.u0 + 0.05 * span, c.u1 - 0.05 * span, 37):
        d = c.u - k
        for side in (-1.0, 1.0):                # the strip lies on the low-u or the high-u side of the fold
            strip = side * d > 0
            if strip.sum() < 6 or (~strip).sum() < 6:
                continue
            h = float(np.median(c.z[~strip]))
            A = float(((c.z[strip] - h) * d[strip]).sum() / max(float((d[strip] ** 2).sum()), 1e-9))
            if side * A >= 0:
                continue                        # the strip must fall away from the level
            er = float(np.abs(c.z - np.minimum(h, h + A * d)).mean())
            if best is None or er < best[0]:
                best = (er, h, A, k, side)
    if best is None:
        return None
    _, h, A, k, side = best
    width = (k - c.u0) if side < 0 else (c.u1 - k)
    return Env([Plane(0, 0, h), c.plane(A, 0, h - A * k)], lower=True), {
        "level": h, "pitch": _deg(abs(A)), "strip_width_m": float(width)}


_STEP_BIN_M = 0.25      # the profile across the steps is read in bins of one DSM cell
_STEP_MIN_BINS = 2      # a tread, a strip: at least two bins of the profile each
_STEP_MAX_BINS = 80     # a long roof is read in wider bins, at most this many
_STEP_MEMO: dict = {}


def _step_costs(u, z, w, step):
    """For a profile (bin places u, heights z, weights w): the squared error of every run of bins [i, j)
    as one level, and as one level with a strip on its low-u side (best fold), with the fitted numbers."""
    B = len(u)
    pre = lambda a: np.concatenate([[0.0], np.cumsum(a)])
    W, Sz, Szz, Su, Suu, Suz = pre(w), pre(w * z), pre(w * z * z), pre(w * u), pre(w * u * u), pre(w * u * z)
    run = lambda P: P[None, :] - P[:, None]                 # [a, b] = sum over bins a .. b-1
    Wr, Szr, Szzr, Sur, Suur, Suzr = run(W), run(Sz), run(Szz), run(Su), run(Suu), run(Suz)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.where(Wr > 0, Szr / Wr, np.nan)
        flat = np.where(Wr > 0, Szzr - Szr ** 2 / Wr, np.inf)
        idx = np.arange(B + 1)
        ok = (idx[None, :] - idx[:, None]) >= _STEP_MIN_BINS
        flat = np.where(ok, np.maximum(flat, 0.0), np.inf)
        # [i, f, j]: strip over bins i .. f-1 through (edge f, h), tread over f .. j-1 at h = mean[f, j]
        edge = np.concatenate([u - step / 2, [u[-1] + step / 2]]) if B else np.zeros(1)
        h = mean[None, :, :]
        uf = edge[None, :, None]
        num = Suzr[:, :, None] - uf * Szr[:, :, None] - h * Sur[:, :, None] + h * uf * Wr[:, :, None]
        den = Suur[:, :, None] - 2 * uf * Sur[:, :, None] + uf ** 2 * Wr[:, :, None]
        A = np.where(den > 1e-9, num / den, 0.0)
        A = np.maximum(A, 0.0)                              # the strip falls toward low u
        sse = (Szzr[:, :, None] - 2 * h * Szr[:, :, None] + h ** 2 * Wr[:, :, None]) - 2 * A * num + A ** 2 * den
        total = np.maximum(sse, 0.0) + flat[None, :, :]
        good = ok[:, :, None] & ok[None, :, :] & (A > 0) & np.isfinite(total)
        total = np.where(good, total, np.inf)
    fold = total.argmin(axis=1)                             # [i, j] -> best f
    ii, jj = np.meshgrid(idx, idx, indexing="ij")
    terr = total[ii, fold, jj]
    return flat, mean, terr, fold, A[ii, fold, jj], edge


def _stairs(c: Ctx, flip: bool):
    """Candidates [(levels, risers, strips)] for 2 to 4 steps rising along u (falling when `flip`)."""
    key = (len(c.z), float(c.z.sum()), float(c.u.sum()), flip)
    if key in _STEP_MEMO:
        return _STEP_MEMO[key]
    t = -c.u if flip else c.u
    t0 = float(t.min())
    step = max(_STEP_BIN_M, (float(t.max()) - t0) / _STEP_MAX_BINS)
    b = np.floor((t - t0) / step).astype(int)
    B = int(b.max()) + 1
    out = []
    if B >= 2 * _STEP_MIN_BINS:
        w = np.bincount(b, minlength=B).astype(float)
        order = np.argsort(b, kind="stable")
        zb = np.zeros(B)
        starts = np.concatenate([[0], np.cumsum(w.astype(int))])
        zs = c.z[order]
        for k in range(B):
            if w[k]:
                zb[k] = float(np.median(zs[starts[k]:starts[k + 1]]))
        ub = t0 + (np.arange(B) + 0.5) * step
        flat, mean, terr, fold, slope, edge = _step_costs(ub, zb, w, step)
        for with_strips in (False, True):
            cost = terr if with_strips else flat
            best = [np.full(B + 1, np.inf)]
            best[0][0] = 0.0
            back = [None]
            for n in range(1, 5):
                tot = best[-1][:, None] + cost                  # [i, j]
                best.append(tot.min(axis=0))
                back.append(tot.argmin(axis=0))
                if n < 2 or not np.isfinite(best[n][B]):
                    continue
                cuts, j = [], B
                for m in range(n, 0, -1):
                    i = int(back[m][j])
                    cuts.append((i, j))
                    j = i
                cuts.reverse()
                steps = []
                for i, j in cuts:
                    if with_strips:
                        f = int(fold[i, j])
                        steps.append((float(mean[f, j]), float(edge[i]), float(edge[f]), float(slope[i, j])))
                    else:
                        steps.append((float(mean[i, j]), float(edge[i]), None, 0.0))
                if all(b_[0] > a_[0] for a_, b_ in zip(steps, steps[1:])):     # stairs: each step higher than the last
                    out.append(steps)
    if len(_STEP_MEMO) > 64:
        _STEP_MEMO.clear()
    _STEP_MEMO[key] = out
    return out


def _stairs_shape(c: Ctx, steps, flip: bool):
    """Steps [(level, low edge, fold or None, slope)] along t (= -u when `flip`) as a shape."""
    sg = -1.0 if flip else 1.0
    parts = []
    for h, _, f, A in steps:
        if f is None or A <= 0:
            parts.append(Plane(0, 0, h))
        else:                                   # z = h + A (t - f) on the strip, t = sg u
            parts.append(Env([Plane(0, 0, h), c.plane(sg * A, 0, h - A * f)], lower=True))
    shape = parts[-1]
    for k in range(len(steps) - 2, -1, -1):
        riser = steps[k + 1][1]                 # in t; the cut is at u = sg * riser
        shape = c.cut_u(sg * riser, parts[k], shape) if not flip else c.cut_u(sg * riser, shape, parts[k])
    return shape


def fit_stepped(c: Ctx):
    """Two to four level roofs in a row, each higher than the last, with a wall between them; each may end
    in a sloped strip above the wall down to the next. The count, the levels, the walls' places, the folds
    and the strips' pitches are fitted; the count and the strips are those with the lowest BIC."""
    best = None
    for flip in (False, True):
        for steps in _stairs(c, flip):
            steps = list(steps)
            shape = _stairs_shape(c, steps, flip)
            score = bic(err(shape, c), n_params(shape), len(c.z))
            for k in range(len(steps)):                      # a strip that does not pay for its two numbers goes
                if steps[k][2] is None:
                    continue
                t = (-c.u if flip else c.u)
                hi = steps[k + 1][1] if k + 1 < len(steps) else np.inf
                m = (t >= steps[k][1]) & (t < hi)
                trial = steps[:k] + [(float(np.median(c.z[m])) if m.any() else steps[k][0], steps[k][1], None, 0.0)] + steps[k + 1:]
                sh2 = _stairs_shape(c, trial, flip)
                sc2 = bic(err(sh2, c), n_params(sh2), len(c.z))
                if sc2 < score:
                    steps, shape, score = trial, sh2, sc2
            if best is None or score < best[0]:
                best = (score, shape, steps)
    if best is None:
        return None
    _, shape, steps = best
    pitches = [_deg(A) for _, _, f, A in steps if f is not None and A > 0]
    return shape, {"levels": [round(h, 2) for h, *_ in steps], "strips": len(pitches),
                   **({"pitch": max(pitches)} if pitches else {})}



@dataclass(frozen=True)
class Kind:
    code: int
    name: str
    jp: str
    en: str
    tier: int           # 1 simple, 2 one extra feature, 3 two or more
    fit: object
    ridge: bool         # has a ridge (fitted along the DSM ridge direction when known)


KINDS = [
    Kind(1, "gable", "切妻屋根", "gable", 1, fit_gable, True),
    Kind(2, "hip", "寄棟屋根", "hip", 1, fit_hip, True),
    Kind(3, "pyramid", "方形屋根", "pyramid (square hip)", 1, fit_pyramid, False),
    Kind(4, "flat", "陸屋根", "flat", 1, fit_flat, False),
    Kind(5, "shed", "片流れ屋根", "shed (monopitch)", 1, fit_shed, False),
    Kind(6, "half_hip", "袴腰屋根/半切妻屋根", "half-hipped (jerkinhead)", 2, fit_half_hip, True),
    Kind(7, "irimoya", "入母屋屋根", "hip-and-gable (irimoya)", 2, fit_irimoya, True),
    Kind(8, "shikoro", "錣（しころ）屋根", "shikoro (gentler lower eaves)", 2, fit_shikoro, True),
    Kind(9, "mansard", "マンサード屋根", "mansard", 2, fit_mansard, False),
    Kind(10, "monitor", "越屋根", "monitor (raised ridge section)", 3, fit_monitor, True),
    Kind(11, "asym_gable", "招き屋根", "offset asymmetric gable", 2, fit_asym_gable, True),
    Kind(12, "lean_to", "差し掛け屋根", "lean-to / stepped", 2, fit_lean_to, True),
    Kind(13, "butterfly", "バタフライ屋根", "butterfly (V)", 2, fit_butterfly, True),
    Kind(14, "sawtooth", "鋸屋根", "sawtooth", 3, fit_sawtooth, True),
    Kind(15, "hex_pyramid", "六柱屋根", "hexagonal pyramid", 2, lambda c: fit_pyramid(c, 6), False),
    Kind(16, "oct_pyramid", "八柱屋根", "octagonal pyramid", 2, lambda c: fit_pyramid(c, 8), False),
    Kind(17, "m", "M型屋根", "M-shaped (double gable)", 3, fit_m, True),
    Kind(18, "asym_lean_to", "下屋付招き屋根", "offset gable with a lower lean-to", 3, fit_asym_with_lean_to, True),
    Kind(19, "split_ridge", "棟違い屋根", "split-ridge", 3, fit_split_ridge, True),
    Kind(20, "overlap", "乗り越し屋根", "overlapping-slope", 2, fit_overlap, True),
    Kind(21, "gambrel", "腰折れ屋根", "gambrel (broken pitch)", 2, fit_gambrel, True),
    Kind(23, "arch", "アーチ屋根", "arch (barrel vault)", 2, fit_arch, True),
    Kind(24, "dome", "ドーム屋根", "dome", 2, fit_dome, False),
    Kind(101, "terrace", "段状陸屋根（斜面付）", "terrace: a level roof with a sloped strip along one edge", 2, fit_terrace, False),
    Kind(102, "stepped", "段状陸屋根", "stepped terraces: level roofs in a row, each with or without a strip", 3, fit_stepped, False),
]
LEFT_OUT = {22: "隅切屋根 corner-clipped: a clipped plan outline under gable or hip planes (fitted by those over any outline)",
            25: "シェル屋根 shell: free-form", 26: "カテナリー屋根 catenary: free-form hanging surface",
            27: "膜構造 membrane: free-form", 28: "その他 other", 9020: "不明 unknown"}
BY_NAME = {k.name: k for k in KINDS}
ALIASES = {"box": "flat", "monopitch": "shed", "jerkinhead": "half_hip", "half-hip": "half_hip", "hip_and_gable": "irimoya"}
NGON = {"hex_pyramid": 6, "oct_pyramid": 8}
STEPPED = ("lean_to", "overlap", "split_ridge", "asym_lean_to")
TERRACED = ("terrace", "stepped")           # level roofs with a strip or a wall: codes 101, 102 are ours, not PLATEAU's
JOINED = ("flat", "terrace", "stepped")     # the kinds fitted over prisms taken together (structure.joined_groups)
HIPPED = ("hip", "irimoya", "pyramid")     # hip lines are made to run into the outline's corners (snap_hips)
MAX_ROOF_DEG = 60.0     # a kind whose roof has a face steeper than this over its area is not listed: that face
                        # is a wall (the mesh reads faces past about 78 deg as walls, and leaves a hole in the roof)
LEVEL_DEG = 5.0         # a pitched kind fitted flatter than this is the flat kind
COMPLEX_RATIO = 0.92    # a more complex kind is listed only when its distance is at most this share ...
COMPLEX_GAIN_M = 0.002  # ... and this much below the best simpler kind


def kind_of(name) -> Kind:
    if isinstance(name, int) or (isinstance(name, str) and name.strip().isdigit()):
        code = int(name)
        for k in KINDS:
            if k.code == code:
                return k
        raise ValueError(f"roof type {code} is not fitted here ({LEFT_OUT.get(code, 'not in the PLATEAU code list')})")
    key = str(name).strip().lower().replace("-", "_").replace(" ", "_")
    key = ALIASES.get(key, key)
    if key not in BY_NAME:
        raise ValueError(f"unknown roof kind {name!r}; the kinds are {', '.join(k.name for k in KINDS)}")
    return BY_NAME[key]


def fit_kind(kind: Kind, x, y, z, area, theta: float, axis: float | None = None, refined: bool = True):
    """The best fit of one kind over both building directions (or along `axis` for ridge kinds):
    (shape, info with 'ridge_deg' and 'distance_m') or None."""
    angs = (axis,) if (axis is not None and kind.ridge) else (theta, theta + math.pi / 2)
    best = None
    for ang in angs:
        c = Ctx(x, y, z, ang, area)
        try:
            r = kind.fit(c)
        except (np.linalg.LinAlgError, ValueError, ZeroDivisionError):
            r = None
        if r is None:
            continue
        shape, info = r
        e = err(shape, c)
        if best is None or e < best[0]:
            best = (e, shape, {**info, "ridge_deg": (90 - math.degrees(ang)) % 180, "distance_m": e}, c)
    if best is not None and refined:
        import copy
        e, shape, info, c = best
        tuned = copy.deepcopy(shape)
        e2 = refine(tuned, c)
        # a kind defined by its step keeps it: refined into no step it would be another kind
        if kind.name in STEPPED and isinstance(tuned, Cut) and _step_at(tuned, c) < 0.3:
            tuned, e2 = shape, e
        best = (e2, tuned, {**info, **_described(tuned, c), "distance_m": e2, "first_fit_m": e}, c)
    if best is not None and kind.name in HIPPED:
        e, shape, info, c = best
        moved = snap_hips(shape, c, HIP_SNAP_M)
        if moved:
            best = (err(shape, c), shape, {**info, "hips_to_corners_m": moved, "distance_m": err(shape, c)}, c)
    return (best[1], best[2]) if best else None


HIP_SNAP_M = 1.0        # a hip line ending this close to a corner of the outline is made to run into it


def _plane3(P):
    """The plane z = a x + b y + c through three points (x, y, z)."""
    P = np.asarray(P, float)
    a, b, c0 = np.linalg.solve(np.c_[P[:, :2], np.ones(3)], P[:, 2])
    return float(a), float(b), float(c0)


def snap_hips(shape, c: Ctx, max_m: float = HIP_SNAP_M) -> list:
    """Each end plane of a hip kind (sloping along v alone) is turned so that both its hip lines, where
    it meets the side planes (sloping along u alone), run into the real corner of the area nearest to
    where they reach its outline, when one is within `max_m` (LIAO 2026-12-17: "for a hip line pointing
    close to a vertex corner, make it to the corner"). The point where the end meets both sides (the
    top of the hips) stays. Returns how far each hip end moved (m), [] when none did. In place."""
    shapely = _shapely()
    planes, cuts = [], []
    _parts(shape, planes, cuts)
    sides = [q for q in planes if q.uv is not None and abs(q.uv[0]) > 1e-9 and abs(q.uv[1]) <= 1e-9]
    ends = [q for q in planes if q.uv is not None and abs(q.uv[1]) > 1e-9 and abs(q.uv[0]) <= 1e-9]
    if len(sides) != 2 or not ends:
        return []
    area = c.area.simplify(0.1)
    ring = np.asarray(area.exterior.coords)[:-1, :2]
    bd = area.boundary
    moved = []
    for q in ends:
        if math.degrees(math.atan(math.hypot(q.p[0], q.p[1]))) < 5.0:
            continue                    # a level end is no hip end
        top = None
        try:
            M = np.array([[*s_.p[:2], -1.0] for s_ in (sides[0], sides[1], q)])
            top = np.linalg.solve(M, [-s_.p[2] for s_ in (sides[0], sides[1], q)])     # x, y, z where all three meet
        except np.linalg.LinAlgError:
            continue
        pts, gain = [tuple(top)], []
        for sd in sides:
            # the hip line: where the end plane and this side are level with each other
            a, b = q.p[0] - sd.p[0], q.p[1] - sd.p[1]
            if math.hypot(a, b) < 1e-9:
                break
            d = np.array([-b, a]) / math.hypot(a, b)
            line = shapely.LineString([top[:2] - 200 * d, top[:2] + 200 * d])
            hit = shapely.intersection(line, bd)
            cand = [np.asarray(g.coords[0])[:2] for g in getattr(hit, "geoms", [hit]) if not g.is_empty and g.geom_type == "Point"]
            # the end on the low side of the hip, below the top
            cand = [h for h in cand if sd.eval(*h) < top[2] - 0.05]
            if not cand:
                break
            h = min(cand, key=lambda h: float(np.hypot(*(h - top[:2]))))
            k = int(np.argmin(np.hypot(*(ring - h).T)))
            dist = float(np.hypot(*(ring[k] - h)))
            # only a hip the built roof has: just inside the outline, on the hip, the roof is this end
            # plane and this side (not another face over them, not a cut-away end)
            u = (top[:2] - h) / max(1e-9, float(np.hypot(*(top[:2] - h))))
            nrm = np.array([-u[1], u[0]])

            def roof_is(pl, pt):
                return area.contains(shapely.Point(*pt)) and abs(float(shape.eval(pt[0], pt[1])) - pl.eval(*pt)) < 0.02

            # either side of the hip line, a little in from the outline: the end plane on one side (and
            # not level with the side there), the side on the other
            built = False
            for along in (0.3, 0.6, 1.0):
                for off in (0.2, 0.1, 0.05):
                    a_, b_ = h + along * u + off * nrm, h + along * u - off * nrm
                    if any(roof_is(q, x_) and abs(q.eval(*x_) - sd.eval(*x_)) > 0.01 and roof_is(sd, y_)
                           for x_, y_ in ((a_, b_), (b_, a_))):
                        built = True
                        break
                if built:
                    break
            snap = built and 1e-3 < dist <= max_m
            at = ring[k] if snap else h
            pts.append((float(at[0]), float(at[1]), float(sd.eval(*at))))
            gain.append(dist if snap else 0.0)
        else:
            if any(gain):
                try:
                    q.p = _plane3(pts)
                except np.linalg.LinAlgError:
                    continue
                q.uv = None
                moved += [round(g, 3) for g in gain]
    return moved


def _described(shape, c: Ctx) -> dict:
    """The refined planes' pitches (deg), for the record."""
    planes, cuts = [], []
    _parts(shape, planes, cuts)
    return {"planes_deg": [round(math.degrees(math.atan(math.hypot(q.p[0], q.p[1]))), 1) for q in planes],
            "cuts_m": [round(k.d, 2) for k in cuts]}


def _pitches(info) -> list:
    return [v for k, v in info.items() if "pitch" in k and isinstance(v, float)]


def faces_of(shape) -> int:
    """Roof faces the shape makes: its distinct sloped or level planes (vertical walls not counted)."""
    return len(_planes_of(shape))


def corners_of(area, tol: float = 0.5) -> int:
    return max(len(area.simplify(tol).exterior.coords) - 1, 3)


def n_params(shape) -> int:
    """The free numbers of a fitted shape, as refine() moves them: each plane's slopes along its own
    directions and its height (a plane made in plan form: its height), and each cut line's place."""
    planes, cuts = [], []
    _parts(shape, planes, cuts)
    n = 0
    for q in planes:
        if q.uv is not None:
            A, B = q.uv[0], q.uv[1]
            n += (abs(A) > 1e-9) + (abs(B) > 1e-9) + 1
        else:
            n += 1
    return int(n + len(cuts))


CELLS_PER_SAMPLE = 25   # DSM cells (0.25 m) per independent sample: the 1.25 m median window (5 x 5 cells)
DSM_SIGMA_M = 0.05      # the DSM's own height noise: fits closer than this to it are not told apart
# free numbers of the closed-form kinds (not refined): their constraints tie planes together
CLOSED_DOF = {"flat": 1, "shed": 2, "gable": 3, "hip": 3, "pyramid": 2, "hex_pyramid": 2, "oct_pyramid": 2}


def dof(kind, shape, info) -> int:
    """Free numbers of a fitted kind: the closed-form count for a kind fitted in closed form, else
    every number refine() moves."""
    if kind.name in CLOSED_DOF and "first_fit_m" not in info:
        return CLOSED_DOF[kind.name]
    return n_params(shape)


def bic(distance_m: float, k: int, n_cells: int) -> float:
    """Bayesian information criterion of a roof over n_cells DSM cells, with Laplace residuals of mean
    |DSM - roof| distance_m (taken with the DSM's own noise, DSM_SIGMA_M) and k free numbers: lower is
    better. A kind with more numbers must fit clearly closer to win."""
    n = max(n_cells / CELLS_PER_SAMPLE, 2.0)     # not raised with k: a kind with more numbers than samples pays for them
    return 2.0 * n * math.log(math.hypot(distance_m, DSM_SIGMA_M)) + k * math.log(n)


def pick(x, y, z, area, theta, axis=None, kinds=None, refine_top: int = 8, faces: tuple | None = None):
    """Every candidate kind fitted and ranked by BIC alone (no tier or look-alike thresholds): the
    candidates are the kinds whose plan form the outline allows (n-gon pyramids need that many corners)
    and whose face count lies in `faces`; only a kind with a face steeper than MAX_ROOF_DEG (a wall) is
    left out. [(kind, shape, info, distance)], best first; info holds "params" and "bic"."""
    out = []
    for k, shape, info, d in _fits(x, y, z, area, theta, axis, kinds, refine_top, faces, flat_rule=False):
        p = dof(k, shape, info)
        out.append((k, shape, {**info, "params": p, "bic": bic(d, p, len(z))}, d))
    return sorted(out, key=lambda t: (t[2]["bic"], t[2]["params"]))


def _fits(x, y, z, area, theta, axis, kinds, refine_top, faces, flat_rule: bool = True):
    first = []
    corners = corners_of(area)
    for k in (kinds or KINDS):
        if k.name in NGON and corners < NGON[k.name]:
            continue                        # a hexagonal / octagonal pyramid needs that many outline corners
        r = fit_kind(k, x, y, z, area, theta, axis, refined=False)
        if r is not None:
            first.append((k, r[1]["distance_m"]))
    first.sort(key=lambda t: t[1])
    fits = []
    for i, (k, _) in enumerate(first):
        r = fit_kind(k, x, y, z, area, theta, axis, refined=(i < refine_top and k.tier > 1))
        shape, info = r
        if flat_rule and k.name != "flat" and _pitches(info) and max(_pitches(info)) < LEVEL_DEG:
            continue
        if steepest(shape, x, y) > MAX_ROOF_DEG:
            continue                        # one of its faces is a wall
        n = faces_of(shape)
        if faces is not None and not (faces[0] <= n <= faces[1]):
            continue                        # the kind makes more or fewer faces than the prism has
        fits.append((k, shape, {**info, "faces": n}, info["distance_m"]))
    return fits


def rank(x, y, z, area, theta, axis=None, kinds=None, refine_top: int = 8, faces: tuple | None = None):
    """Every kind fitted, closest to the DSM first, without the kinds that only copy a simpler one:
    a pitched kind fitted flatter than LEVEL_DEG, and a kind of a higher tier that is not clearly
    closer than the best kind of a lower tier. The `refine_top` closest first fits are refined
    (all their numbers moved together) before the rule is applied. [(kind, shape, info, distance)]."""
    fits = _fits(x, y, z, area, theta, axis, kinds, refine_top, faces)
    out = []
    for k, shape, info, d in sorted(fits, key=lambda t: (t[0].tier, t[3])):
        simpler = [o[3] for o in out if o[0].tier < k.tier]
        if simpler and not (d <= COMPLEX_RATIO * min(simpler) and d <= min(simpler) - COMPLEX_GAIN_M):
            continue
        out.append((k, shape, info, d))
    # near-ties (within 5 mm) go to the kind with fewer planes
    return sorted(out, key=lambda t: (round(t[3] / 0.005), len(_planes_of(t[1])), t[3]))


def steepest(shape, x, y, share: float = 0.02) -> float:
    """The pitch (deg) of the steepest plane that is the roof over at least `share` of the points."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) == 0:
        return 0.0
    zs = shape.eval(x, y)
    worst = 0.0
    for pl in _planes_of(shape):
        if float(np.mean(np.abs(pl.eval(x, y) - zs) < 1e-6)) >= share:
            worst = max(worst, math.degrees(math.atan(math.hypot(pl.p[0], pl.p[1]))))
    return worst


def _planes_of(shape) -> list:
    planes, cuts = [], []
    _parts(shape, planes, cuts)
    return planes
