"""Valid surfaces in the DSM: is a roof surface of the mesh a surface the DSM really has?

GT-free. The DSM is read as a grid at its native pixel size (0.05 m in the Taito kit) and as
block medians at 0.25 m (files/<case>/dsm_grid.npz, written by the importer). A mesh is read as
a roof map (roofmap.py): a label per 0.25 m cell (the roof surface above it) and its plane.

valid surface   its DSM cells follow the plane it claims: of the cells at least INNER_M inside
                its own border and not within EDGE_M of the footprint outline, at least SHARE
                lie within TOL_M of the plane, at 0.25 m and at the native size. A strip too
                thin for that margin is judged at the native size only, with THIN_M as margin.
                A new part must also be at least MIN_PART_M2, MIN_WIDTH_M wide and no steeper
                than MAX_PITCH_DEG (steeper is the DSM falling off a wall).
q_valid         share of the 0.25 m cells under the roof (not within EDGE_M of the outline, not
                next to a border between roof surfaces) whose DSM height is within TOL_M of the
                mesh roof. It rises a little for a plane that only averages two real surfaces,
                so it never decides alone: the per-surface test does.
states          valid / "one DSM plane, mesh plane off it" (re-plane) / "not one DSM plane"
                (a part of it is another surface: split) / too small to test.
finder          places where mesh and DSM differ by more than MIN_STEP_M over a 4-connected
                area of the 0.25 m grid, across surface borders. Such a place, or the largest
                group of its cells that follow one plane, is a part the mesh lacks when it is
                a valid surface on the plane of its own DSM cells.
keep rule       an edit is kept when q_valid rises on the cells tested before and after, every
                surface it builds or re-planes is valid, and what is left of a surface that
                keeps its plane does not fit that plane worse than before.
roof type       mode "keep-type": over a level mesh area a part the DSM shows sloped is built
                level when a level plane is valid for its cells too; a sloped part must be
                SLOPE_WIDTH_M wide (a thinner strip cannot tell a slope from a level); a
                re-plane keeps level surfaces level and sloped ones sloped.
                mode "follow-dsm": every valid part and plane is offered as the DSM has it
                (LIAO, 2026-12-14: for the GT / measured DSM only; `mode_for` picks by source).

The harness measures and proposes here; nothing is built unless the LLM asks for it.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .roofmap import Cell, RoofMap, RoofMapError

TOL_M, SHARE, INNER_M, THIN_M, MIN_INNER = 0.15, 0.80, 0.30, 0.15, 6
STEP_M = 0.30           # "bounded by a step": just outside the border the DSM is this far off the part's plane
EDGE_M = 0.3            # DSM cells closer than this to the footprint outline are left out (wall / eave mixed pixels)
MIN_PART_M2 = 4.0       # a part covers at least this
MIN_WIDTH_M = 1.0       # ... and is at least this wide (inscribed width)
MIN_STEP_M = 0.5        # the finder: mesh and DSM differ by more than this
MAX_PITCH_DEG = 50.0    # a part steeper than this is the DSM falling off a wall
LEVEL_DEG = 5.0         # a DSM plane flatter than this is level, at the median height
LEVEL_MESH_DEG = 2.0    # a mesh surface flatter than this is level
SLOPE_WIDTH_M = 1.25    # keep-type: a sloped part is at least this wide
COARSE_M = 0.25
SCRAP_W = 0.2           # a strip narrower than this that a cut leaves of a surface goes with the part
SAME_SHARE = 0.005      # a remainder whose inlier share moves by less than this fits its plane as before
SAME_PLACE = 0.5        # an offer with this share of its area inside a dismissed place is the same place
NOTE_M2 = 1.0           # a smaller overlap with a dismissed place is told to the LLM from this area on
SIMPLIFY_M = 0.3        # the part's outline (0.25 m cells) is straightened by up to this
# Primary structures only (LIAO, 2026-12-15: "noises are reconstructed into faces"). Tested on the 12 Taito
# cases without a model: size does not tell noise from structure (the shapes to drop were patches of 24 to
# 79 m2 standing 0.55 to 0.85 m off the roof, with ragged outlines), the height off the roof and the shape do.
DENOISE_M = 1.25        # the finder: median of mesh minus DSM over a window this wide, and places lose what is
                        # narrower than MIN_WIDTH_M (tails, bridges); 0 = the difference as it is
PRIMARY_SHARE = 0.0     # a part covers at least this share of the roof area (and MIN_PART_M2)
PRIMARY_STEP_M = 0.8    # ... and stands this far off the mesh (median over the place); MIN_STEP_M still finds it
LEVEL_RISE_M = 0.0      # a surface that is level in the mesh takes a tilted DSM plane only if that plane rises
                        # this much over the surface; 0 = every valid tilt (as the DSM has it)
OUTLINE = "rectangle"   # "raw": the DSM cells' outline. "regular": along the building's two directions, a
                        # rectangle when the part fills RECT_SHARE of one, else steps of LATTICE_M.
                        # "rectangle": that rectangle, else the largest rectangle that fits inside the place
OUTLINES = ("raw", "regular", "rectangle")
RECT_SHARE = 0.8
LATTICE_M = 0.5
MODES = ("keep-type", "follow-dsm")
SETTINGS = {"min_area": "MIN_PART_M2", "min_width": "MIN_WIDTH_M", "min_share": "PRIMARY_SHARE",
            "min_step": "PRIMARY_STEP_M", "min_rise": "LEVEL_RISE_M", "denoise": "DENOISE_M", "outline": "OUTLINE"}


# `--surfaces-detail`: "primary" = the values above; "fine" = every valid part of 2 m2 with the DSM cells' outline
DETAIL = {"primary": {"min_area": 4.0, "min_width": 1.0, "min_share": 0.0, "min_step": 0.8, "min_rise": 0.0,
                      "denoise": 1.25, "outline": "rectangle"},
          "fine": {"min_area": 2.0, "min_width": 0.75, "min_share": 0.0, "min_step": 0.0, "min_rise": 0.0,
                   "denoise": 0.0, "outline": "raw"}}


def configure(**settings) -> dict:
    """Set what counts as a structure worth offering (keys of SETTINGS; None leaves a value as it
    is) and return the values in force. Assessments made before are forgotten."""
    for key, value in settings.items():
        if key not in SETTINGS:
            raise ValueError(f"unknown surfaces setting {key!r}; the settings are {', '.join(SETTINGS)}")
        if value is None:
            continue
        if key == "outline" and value not in OUTLINES:
            raise ValueError("outline is one of " + ", ".join(OUTLINES))
        globals()[SETTINGS[key]] = value if key == "outline" else float(value)
    _LAST.clear()
    return {key: globals()[name] for key, name in SETTINGS.items()}


def mode_for(building: dict, choice: str = "auto") -> str | None:
    """The mode for a building: None = the surfaces regime is off. "auto" follows the DSM fully
    when it is measured or ground truth, and keeps the roof type when it is predicted."""
    if choice == "off" or not building.get("dsm_grid"):
        return None
    if choice in MODES:
        return choice
    return "follow-dsm" if building.get("dsm_source") in ("measured", "gt") else "keep-type"


class ValidError(RuntimeError):
    pass


def _deps():
    try:
        import shapely
        from scipy import ndimage
    except ImportError as e:
        raise ValidError("the validity test needs shapely and scipy") from e
    return shapely, ndimage


def largest_rectangle(mask: np.ndarray) -> tuple[int, int, int, int]:
    """The largest rectangle of set cells: rows r0 to r1, columns c0 to c1 (ends excluded)."""
    best, box = 0, (0, 0, 0, 0)
    heights = [0] * mask.shape[1]
    for r, row in enumerate(mask.tolist()):
        heights = [hh + 1 if on else 0 for hh, on in zip(heights, row)]
        stack: list[tuple[int, int]] = []
        for c, hc in enumerate(heights + [0]):
            start = c
            while stack and stack[-1][1] >= hc:
                start, hh = stack.pop()
                if hh * (c - start) > best:
                    best, box = hh * (c - start), (r - hh + 1, r + 1, start, c)
            stack.append((start, hc))
    return box


def part_floor(frame) -> float:
    """The smallest part offered on this building, m2."""
    return max(MIN_PART_M2, PRIMARY_SHARE * frame.roof_m2)


def median_of(d: np.ndarray, k: int) -> np.ndarray:
    """Median of `d` over k x k cells, cells without a value left out; a cell without a value keeps none."""
    h = k // 2
    win = np.lib.stride_tricks.sliding_window_view(np.pad(d, h, constant_values=np.nan), (k, k))
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out = np.nanmedian(win.reshape(*d.shape, k * k), axis=2)
    return np.where(np.isfinite(d), out, np.nan)


def opened(mask: np.ndarray, cell: float) -> np.ndarray:
    """`mask` without what is narrower than MIN_WIDTH_M: tails, bridges, single cells."""
    _, ndimage = _deps()
    n = max(2, int(round(MIN_WIDTH_M / cell)))
    c = (np.arange(n) - (n - 1) / 2.0) ** 2
    disk = (c[:, None] + c[None, :]) <= (n / 2.0) ** 2 if n > 3 else np.ones((n, n), bool)
    return ndimage.binary_opening(mask, structure=disk) & mask


def robust_plane(x, y, z, rounds: int = 4) -> np.ndarray:
    """z = a x + b y + c refitted on the best-fitting 75 % (as the plane-fitting pipeline does)."""
    keep = np.ones(len(z), bool)
    p = np.array([0.0, 0.0, float(np.median(z))])
    if len(z) < 3 or (np.ptp(x) < 1e-9 and np.ptp(y) < 1e-9):
        return p
    for _ in range(rounds):
        A = np.c_[x[keep], y[keep], np.ones(int(keep.sum()))]
        if np.linalg.matrix_rank(A) < 3:
            return np.array([0.0, 0.0, float(np.median(z))])
        p, *_ = np.linalg.lstsq(A, z[keep], rcond=None)
        r = np.abs(z - (p[0] * x + p[1] * y + p[2]))
        keep = r <= max(float(np.percentile(r, 75)), 0.05)
    return p


def dsm_plane(x, y, z) -> np.ndarray:
    """The plane of DSM cells; level at their median when it is flatter than LEVEL_DEG."""
    p = robust_plane(x, y, z)
    return np.array([0.0, 0.0, float(np.median(z))]) if pitch_of(p) < LEVEL_DEG else p


def pitch_of(p) -> float:
    return math.degrees(math.atan(math.hypot(p[0], p[1])))


def azimuth_of(p) -> float | None:
    """Direction the plane rises toward, degrees clockwise from north; None when level."""
    return None if math.hypot(p[0], p[1]) < 1e-9 else math.degrees(math.atan2(p[0], p[1])) % 360.0


def is_level(p) -> bool:
    return bool(p[0] == 0 and p[1] == 0)


def plane_text(p, x: float, y: float) -> str:
    z = p[0] * x + p[1] * y + p[2]
    if is_level(p) or pitch_of(p) < 0.05:
        return f"level at {z:.2f} m"
    return f"{pitch_of(p):.1f} deg rising toward {azimuth_of(p):.0f} deg, {z:.2f} m at the centre"


def verdict(s: dict | None, part: bool = False):
    """True / False; None when the surface is too small or thin to test (False for a new part)."""
    if s is None or not s["testable"] or s.get("share05") is None:
        return False if part else None
    ok = s["share05"] >= SHARE and (s.get("thin") or (s.get("share25") is not None and s["share25"] >= SHARE))
    if part:
        ok = ok and s["area"] >= MIN_PART_M2 and s["width"] >= MIN_WIDTH_M and s["pitch"] <= MAX_PITCH_DEG
    return bool(ok)


# --- the DSM of one building as grids ------------------------------------------------------------

class Frame:
    """The mesh-independent half: the DSM at its native pixels (Zn) and as block medians (Z),
    cells inside the footprint, cells near its outline. Row 0 = south."""

    def __init__(self, zn: np.ndarray, px: float, x0: float, y0: float, footprint, offset: float = 0.0):
        shapely, _ = _deps()
        self.px = float(px)
        self.footprint = footprint
        self.K = K = max(1, int(round(COARSE_M / px)))
        self.C = K * self.px
        self.ny, self.nx = ny, nx = zn.shape[0] // K, zn.shape[1] // K
        if not nx or not ny:
            raise ValidError("the DSM grid is smaller than one 0.25 m cell")
        self.Zn = zn[:ny * K, :nx * K].astype(float) + offset
        self.xc, self.yc = x0 + self.C / 2 + np.arange(nx) * self.C, y0 + self.C / 2 + np.arange(ny) * self.C
        self.xn, self.yn = x0 + px / 2 + np.arange(nx * K) * px, y0 + px / 2 + np.arange(ny * K) * px
        self.X, self.Y = np.meshgrid(self.xc, self.yc)
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                h = np.nanmedian(self.Zn.reshape(ny, K, nx, K).transpose(0, 2, 1, 3).reshape(ny, nx, K * K), axis=2)
        self.inside = shapely.contains_xy(footprint, self.X, self.Y) & np.isfinite(h)
        self.Z = np.where(self.inside, h, np.nan)
        dist = shapely.distance(footprint.boundary, shapely.points(self.X, self.Y))
        self.edge = ~self.inside | (dist < EDGE_M)
        self.roof_m2 = float(self.inside.sum()) * self.C ** 2
        # the building's direction: the angle its outline edges share, modulo a right angle (length-weighted)
        acc = 0j
        for part in getattr(footprint, "geoms", [footprint]):
            for ring in (part.exterior, *part.interiors):
                q = np.asarray(ring.coords)[:, :2]
                e = np.diff(q, axis=0)
                acc += np.sum(np.hypot(e[:, 0], e[:, 1]) * np.exp(4j * np.arctan2(e[:, 1], e[:, 0])))
        self.theta = float(np.angle(acc) / 4.0) if abs(acc) > 1e-9 else 0.0
        self.min_n05 = MIN_INNER * K * K // 2

    def up(self, g: np.ndarray) -> np.ndarray:
        return np.repeat(np.repeat(g, self.K, axis=0), self.K, axis=1)

    def mask_of(self, polygon) -> np.ndarray:
        """0.25 m cells whose centre lies in `polygon`."""
        shapely, _ = _deps()
        out = np.zeros((self.ny, self.nx), bool)
        if polygon.is_empty:
            return out
        r, c = self._window(polygon.bounds)
        out[r, c] = shapely.contains_xy(polygon, self.X[r, c], self.Y[r, c])
        return out

    def _window(self, bounds):
        j0 = int(np.clip(np.floor((bounds[0] - self.xc[0]) / self.C), 0, self.nx))
        j1 = int(np.clip(np.ceil((bounds[2] - self.xc[0]) / self.C) + 1, 0, self.nx))
        i0 = int(np.clip(np.floor((bounds[1] - self.yc[0]) / self.C), 0, self.ny))
        i1 = int(np.clip(np.ceil((bounds[3] - self.yc[0]) / self.C) + 1, 0, self.ny))
        return slice(i0, i1), slice(j0, j1)

    def poly_of(self, mask: np.ndarray):
        shapely, _ = _deps()
        i, j = np.nonzero(mask)
        h = self.C / 2
        return shapely.union_all(shapely.box(self.xc[j] - h, self.yc[i] - h, self.xc[j] + h, self.yc[i] + h))

    def labels(self, roofmap: RoofMap) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Label grid (index into names, -1 = no roof), plane per cell, names. A name is a roof
        surface of the mesh the map came from, or the id of a cell cut since."""
        names = sorted({c.source or c.id for c in roofmap.cells})
        code = {s: k for k, s in enumerate(names)}
        L, P = np.full((self.ny, self.nx), -1), np.full((self.ny, self.nx, 3), np.nan)
        shapely, _ = _deps()
        for c in roofmap.cells:
            r, k = self._window(c.polygon.bounds)
            m = shapely.contains_xy(c.polygon, self.X[r, k], self.Y[r, k]) & self.inside[r, k]
            L[r, k][m] = code[c.source or c.id]
            P[r, k][m] = c.plane
        return L, P, names


_FRAMES: dict = {}


def frame_of(building: dict) -> Frame | None:
    """The DSM grids of a building, shifted by its pre-fit offset; None when it has no grid file."""
    ref = building.get("dsm_grid")
    if not ref:
        return None
    path = Path(building.get("_queue_dir", ".")) / ref
    off = float(building.get("dsm_offset_m") or 0.0)
    key = (str(path), round(off, 4), building.get("id"))
    if key not in _FRAMES:
        from .fit import footprint_polygon
        if not path.is_file():
            raise ValidError(f"the DSM grid file {path} is missing")
        g = np.load(path)
        _FRAMES.clear()             # one building at a time
        _FRAMES[key] = Frame(g["z"], float(g["cell"]), float(g["x0"]), float(g["y0"]), footprint_polygon(building), off)
    return _FRAMES[key]


# --- one mesh state against the DSM --------------------------------------------------------------

class Val:
    def __init__(self, frame: Frame, L: np.ndarray, P: np.ndarray, names: list[str]):
        self.f, self.L, self.P, self.names = frame, L, P, names
        self.code = {s: k for k, s in enumerate(names)}
        self.t0, self.ok0 = self.qv(L, P)
        self.q0 = float(self.ok0[self.t0].mean()) if self.t0.any() else None
        self.base = {k: self.stat(L == k, P, own=True) for k in range(len(names))}
        self.v0 = {k: verdict(s) for k, s in self.base.items()}

    @classmethod
    def of(cls, frame: Frame, roofmap: RoofMap) -> "Val":
        return cls(frame, *frame.labels(roofmap))

    # ---- q_valid ----
    def qv(self, L, P):
        f = self.f
        border = np.zeros(L.shape, bool)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di or dj:
                    nb = np.full(L.shape, -1)
                    nb[max(0, di):L.shape[0] - max(0, -di), max(0, dj):L.shape[1] - max(0, -dj)] = \
                        L[max(0, -di):L.shape[0] - max(0, di), max(0, -dj):L.shape[1] - max(0, dj)]
                    border |= (nb >= 0) & (nb != L)
        tested = (L >= 0) & f.inside & ~f.edge & ~border
        with np.errstate(invalid="ignore"):
            ok = np.abs(f.Z - (P[..., 0] * f.X + P[..., 1] * f.Y + P[..., 2])) <= TOL_M
        return tested, ok

    # ---- one surface: mask on the 0.25 m grid, the plane it claims per cell ----
    def stat(self, M, P, own: bool = False, plane=None) -> dict | None:
        _, ndimage = _deps()
        f, K, C, px = self.f, self.f.K, self.f.C, self.f.px
        rows, cols = np.flatnonzero(M.any(axis=1)), np.flatnonzero(M.any(axis=0))
        if not len(rows):
            return None
        r0, r1, c0, c1 = max(rows[0] - 1, 0), min(rows[-1] + 2, f.ny), max(cols[0] - 1, 0), min(cols[-1] + 2, f.nx)
        m = M[r0:r1, c0:c1]
        e25 = ndimage.distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1]
        Z, X, Y = f.Z[r0:r1, c0:c1], f.X[r0:r1, c0:c1], f.Y[r0:r1, c0:c1]
        ed = f.edge[r0:r1, c0:c1]
        inner = m & (e25 * C - C / 2 >= INNER_M) & ~ed & np.isfinite(Z)
        mn = f.up(m)
        edn = ndimage.distance_transform_edt(np.pad(mn, 1))[1:-1, 1:-1]
        Zn = f.Zn[r0 * K:r1 * K, c0 * K:c1 * K]
        free = mn & ~f.up(ed) & np.isfinite(Zn)
        innern = free & (edn * px - px / 2 >= INNER_M)
        thin = not (inner.sum() >= MIN_INNER and innern.sum() >= f.min_n05)
        if thin:
            inner = np.zeros(m.shape, bool)
            innern = free & (edn * px - px / 2 >= THIN_M)
        Xn, Yn = np.meshgrid(f.xn[c0 * K:c1 * K], f.yn[r0 * K:r1 * K])
        out = {"area": round(float(m.sum()) * C * C, 2), "width": round((2.0 * float(e25.max()) - 1.0) * C, 2),
               "n25": int(inner.sum()), "n05": int(innern.sum()), "thin": bool(thin),
               "testable": bool(innern.sum() >= f.min_n05),
               "centre": [float(X[m].mean()), float(Y[m].mean())]}

        def resid(pl25, pln, tag):
            r = np.abs(Z[inner] - pl25[inner])
            rn = np.abs(Zn[innern] - pln[innern])
            for nm, v in (("25", r), ("05", rn)):
                out[f"share{nm}{tag}"] = round(float((v <= TOL_M).mean()), 3) if len(v) else None
                out[f"med{nm}{tag}"] = round(float(np.median(v)), 3) if len(v) else None

        p = P[r0:r1, c0:c1]
        if plane is not None:
            resid(plane[0] * X + plane[1] * Y + plane[2], plane[0] * Xn + plane[1] * Yn + plane[2], "")
            out["pitch"] = round(pitch_of(plane), 1)
        else:
            pk = [f.up(np.where(m, p[..., k_], 0.0)) for k_ in range(3)]
            with np.errstate(invalid="ignore"):
                resid(p[..., 0] * X + p[..., 1] * Y + p[..., 2], pk[0] * Xn + pk[1] * Yn + pk[2], "")
            out["pitch"] = round(float(np.degrees(np.arctan(np.median(np.hypot(p[..., 0][m], p[..., 1][m]))))), 1)
        if out["testable"]:
            if own:     # the best plane of the DSM cells under it: is the DSM one plane here at all?
                pl = dsm_plane(Xn[innern], Yn[innern], Zn[innern])
                resid(pl[0] * X + pl[1] * Y + pl[2], pl[0] * Xn + pl[1] * Yn + pl[2], "_own")
                out["pitch_own"] = round(pitch_of(pl), 1)
                out["plane_own"] = [float(v) for v in pl]
                with np.errstate(invalid="ignore"):
                    diff = (pl[0] * X + pl[1] * Y + pl[2] - (p[..., 0] * X + p[..., 1] * Y + p[..., 2]))[m]
                out["own_minus_mesh"] = round(float(np.nanmedian(diff)), 2) if np.isfinite(diff).any() else None
            if plane is not None:   # just outside the border: is the DSM off the plane (a step), or does the roof end?
                d1 = ndimage.binary_dilation(M, structure=np.ones((3, 3), bool), iterations=1)
                ring = ndimage.binary_dilation(d1, structure=np.ones((3, 3), bool), iterations=1) & ~d1
                ins = ring & f.inside
                with np.errstate(invalid="ignore"):
                    stp = np.abs(f.Z - (plane[0] * f.X + plane[1] * f.Y + plane[2])) > STEP_M
                out["bounded_share"] = round(float(((ins & stp) | (ring & ~f.inside)).sum()) / max(int(ring.sum()), 1), 2)
        return out

    # ---- an edit: [("part", mask, plane, key) | ("refit", surface name, plane, None)] ----
    def judge(self, ops) -> dict:
        L, P = self.L.copy(), self.P.copy()
        new, touched, replaned, planes = {}, {}, set(), {}
        for kind, sel, plane, key in ops:
            if kind == "part":
                m = sel & (L == self.L) & (self.L >= 0)
                if not m.any():
                    continue
                for c in np.unique(self.L[m]).tolist():
                    touched[c] = touched.get(c, False) | (m & (self.L == c))
                c = new.setdefault(key, len(self.names) + len(new))
                planes[c] = np.asarray(plane, float)
                L[m] = c
                P[m] = plane
        for kind, sel, plane, key in ops:
            if kind == "refit" and sel in self.code:
                c = self.code[sel]
                P[L == c] = plane
                touched.setdefault(c, None)
                replaned.add(c)
                planes[c] = np.asarray(plane, float)
        t1, ok1 = self.qv(L, P)
        common = self.t0 & t1
        out = {"q_valid": round(float(ok1[t1].mean()), 4) if t1.any() else None,
               "dq_common": round(float(ok1[common].mean() - self.ok0[common].mean()), 4) if common.any() else 0.0,
               "cells_gained": int(ok1[common].sum() - self.ok0[common].sum()), "n_common": int(common.sum())}
        news, olds = [], []
        for c in new.values():
            s = self.stat(L == c, P, plane=planes[c])
            s["valid"] = verdict(s, part=True)
            news.append(s)
        for c in sorted(touched):
            b0 = self.base[c]
            s = self.stat(L == c, P, plane=planes[c] if c in replaned else None)
            olds.append({"sid": self.names[c], "replaned": c in replaned, "gone": s is None,
                         "valid_before": self.v0[c], "valid_after": verdict(s) if s else None,
                         "share_before": [b0.get("share25"), b0.get("share05")] if b0 else None,
                         "share_after": [s.get("share25"), s.get("share05")] if s else None,
                         "area_after": s["area"] if s else 0.0, "pitch_after": s["pitch"] if s else None})
        low = lambda sh: min(v for v in sh if v is not None) if sh and any(v is not None for v in sh) else None
        new_ok = bool(news or replaned) and all(s["valid"] for s in news)
        rise = out["dq_common"] > 0
        # what the edit builds or re-planes must be valid; a remainder that keeps its plane must not get worse
        worse = [o for o in olds if not ((o["valid_after"] is True) if o["replaned"] else
                                         (o["valid_after"] is not False
                                          or (low(o["share_after"]) is not None and low(o["share_before"]) is not None
                                              and low(o["share_after"]) >= low(o["share_before"]) - SAME_SHARE)))]
        out.update(new=news, old=olds, new_valid=bool(new_ok), q_up=bool(rise), worse=[o["sid"] for o in worse],
                   keep=bool(new_ok and rise and not worse))
        return out

    def why_not(self, j: dict) -> str | None:
        """Why the keep rule refuses the judged edit, in words; None when it keeps it."""
        if j["keep"]:
            return None
        if not j["new"] and not any(o["replaned"] for o in j["old"]):
            return "the edit changes no roof surface the DSM can be read under"
        for s in j["new"]:
            if not s["valid"]:
                if not s["testable"]:
                    return ("the part is too small or thin to test against the DSM "
                            f"({s['area']:.1f} m2, {s['width']:.2f} m wide)")
                if s["area"] < MIN_PART_M2 or s["width"] < MIN_WIDTH_M:
                    return (f"the part is {s['area']:.1f} m2 and {s['width']:.2f} m wide; a roof part is at least "
                            f"{MIN_PART_M2:g} m2 and {MIN_WIDTH_M:g} m wide")
                if s["pitch"] > MAX_PITCH_DEG:
                    return f"the part would stand at {s['pitch']:.0f} deg, steeper than {MAX_PITCH_DEG:g} deg"
                return ("the part is not a valid surface on that plane: " + _share_text(s) +
                        f" of its DSM cells lie within {TOL_M:g} m of it, {100 * SHARE:.0f} % are needed")
        for o in j["old"]:
            if o["replaned"] and o["valid_after"] is not True:
                return (f"{o['sid']} is not a valid surface on the new plane: {_share_pair(o['share_after'])} of its "
                        f"DSM cells lie within {TOL_M:g} m of it, {100 * SHARE:.0f} % are needed")
        if j["worse"]:
            o = next(o for o in j["old"] if o["sid"] == j["worse"][0])
            return (f"what is left of {o['sid']} fits its plane worse than before ({_share_pair(o['share_before'])} "
                    f"-> {_share_pair(o['share_after'])} of its DSM cells within {TOL_M:g} m)")
        return (f"q_valid did not rise: {j['cells_gained']:+d} of {j['n_common']} DSM cells came within "
                f"{TOL_M:g} m of the roof")

    def core(self, sel, plane):
        """The largest connected group of a region's cells that do follow one plane (the region
        itself does not): cells within TOL_M of the plane, 4-connected, refitted twice.
        -> (mask, plane) or None."""
        _, ndimage = _deps()
        f = self.f
        four, eight = ndimage.generate_binary_structure(2, 1), np.ones((3, 3), bool)
        pl = np.asarray(plane, float)
        best = None
        for _ in range(3):
            with np.errstate(invalid="ignore"):
                inl = sel & (np.abs(f.Z - (pl[0] * f.X + pl[1] * f.Y + pl[2])) <= TOL_M)
            comp, n = ndimage.label(inl, structure=four)
            if not n:
                return None
            big = comp == (1 + int(np.argmax(ndimage.sum(inl, comp, range(1, n + 1)))))
            big = ndimage.binary_opening(big, structure=eight) & big          # drop one-cell-wide threads
            if DENOISE_M > 0:
                big = opened(big, f.C)
            comp, n = ndimage.label(big, structure=four)
            if not n:
                return None
            big = comp == (1 + int(np.argmax(ndimage.sum(big, comp, range(1, n + 1)))))
            g = big & ~f.edge if (big & ~f.edge).sum() >= 3 else big
            pl = dsm_plane(f.X[g], f.Y[g], f.Z[g])
            best = (big, pl)
        big, pl = best
        width = (2.0 * float(ndimage.distance_transform_edt(np.pad(big, 1)).max()) - 1.0) * f.C
        if big.sum() * f.C ** 2 < part_floor(f) or width < MIN_WIDTH_M or pitch_of(pl) > MAX_PITCH_DEG:
            return None
        return big, pl

    def table(self) -> list[dict]:
        rows = []
        for k, s in self.base.items():
            if s is None:
                continue
            v = self.v0[k]
            own = verdict({**s, "share25": s.get("share25_own"), "share05": s.get("share05_own")}) if s["testable"] else None
            rows.append({"sid": self.names[k], **s, "valid": v, "own_valid": own,
                         "state": "valid" if v else ("too small to test" if v is None else (
                             "one DSM plane, mesh plane off it" if own else "not one DSM plane"))})
        return rows

    def summary(self) -> dict:
        rows = self.table()
        area = sum(r["area"] for r in rows) or 1.0
        count = lambda state: sum(1 for r in rows if r["state"] == state)
        return {"q_valid": round(self.q0, 4) if self.q0 is not None else None, "cells_tested": int(self.t0.sum()),
                "surfaces": len(rows), "valid": count("valid"), "plane_off": count("one DSM plane, mesh plane off it"),
                "not_one_plane": count("not one DSM plane"), "too_small": count("too small to test"),
                "valid_area_share": round(sum(r["area"] for r in rows if r["valid"]) / area, 3)}

    # ---- the finder ----
    def find(self) -> list[dict]:
        """Places where mesh and DSM differ by more than MIN_STEP_M, per sign, 4-connected on the
        0.25 m grid, across surface borders; at least MIN_PART_M2 and MIN_WIDTH_M wide."""
        _, ndimage = _deps()
        f, L, P = self.f, self.L, self.P
        four = ndimage.generate_binary_structure(2, 1)
        with np.errstate(invalid="ignore"):
            d = P[..., 0] * f.X + P[..., 1] * f.Y + P[..., 2] - f.Z          # mesh minus DSM
            cell_pitch = np.degrees(np.arctan(np.hypot(P[..., 0], P[..., 1])))
        if DENOISE_M > 0:
            d = median_of(d, max(3, int(round(DENOISE_M / f.C)) | 1))
        floor = part_floor(f)
        regions = []
        for sign in (1, -1):
            with np.errstate(invalid="ignore"):
                can = (L >= 0) & (sign * d > MIN_STEP_M)
            if DENOISE_M > 0:
                can = opened(can, f.C)
            comp, n = ndimage.label(can, structure=four)
            for c in range(1, n + 1):
                m = comp == c
                area = float(m.sum()) * f.C ** 2
                width = (2.0 * float(ndimage.distance_transform_edt(np.pad(m, 1)).max()) - 1.0) * f.C
                if area < floor or width < MIN_WIDTH_M or float(np.median(np.abs(d[m]))) < PRIMARY_STEP_M:
                    continue
                g = m & ~f.edge if (m & ~f.edge).sum() >= 3 else m
                pl = dsm_plane(f.X[g], f.Y[g], f.Z[g])
                regions.append({"sign": "below" if sign > 0 else "above", "mask": m, "area": round(area, 2),
                                "width": round(width, 2), "plane": pl, "pitch": pitch_of(pl),
                                "step": round(float(np.median(np.abs(d[m]))), 2),
                                "sids": [self.names[k] for k in np.unique(L[m]).tolist() if k >= 0],
                                "mesh_level": bool((cell_pitch[m] < LEVEL_MESH_DEG).sum() >= 0.5 * m.sum())})
        return sorted(regions, key=lambda r: -r["area"])


def _share_text(s: dict) -> str:
    return _share_pair([s.get("share25"), s.get("share05")])


def _share_pair(sh) -> str:
    vals = [v for v in sh or [] if v is not None]
    return f"{100 * min(vals):.0f} %" if vals else "none"


def add_arguments(parser) -> None:
    """The command-line switches of `configure`."""
    parser.add_argument("--surfaces-detail", choices=list(DETAIL), default="primary",
                        help="surfaces regime, what is offered: primary = structures only (a part stands 0.8 m "
                             "off the roof, covers 4 m2, is 1 m wide and is cut as a rectangle along the building; "
                             "default); fine = every valid part of 2 m2 with the outline of its DSM cells. The "
                             "switches below change single values of the choice")
    parser.add_argument("--surfaces-denoise", type=float, metavar="M",
                        help="surfaces regime: before the finder, the difference between mesh and DSM is replaced "
                             "by its median over a window this wide, and a place loses what is narrower than the "
                             "smallest width (tails, bridges); 0 = off")
    parser.add_argument("--surfaces-min-area", type=float, metavar="M2", help="surfaces regime: smallest part offered")
    parser.add_argument("--surfaces-min-width", type=float, metavar="M", help="surfaces regime: narrowest part offered")
    parser.add_argument("--surfaces-min-share", type=float, metavar="SHARE",
                        help="surfaces regime: a part covers at least this share of the roof area (0.01 = 1 %%)")
    parser.add_argument("--surfaces-min-step", type=float, metavar="M",
                        help="surfaces regime: a part stands at least this far off the mesh (median over the place)")
    parser.add_argument("--surfaces-min-rise", type=float, metavar="M",
                        help="surfaces regime: a surface that is level in the mesh takes a tilted DSM plane only "
                             "if that plane rises at least this much over the surface (0 = every valid tilt)")
    parser.add_argument("--surfaces-outline", choices=list(OUTLINES),
                        help="surfaces regime: raw = the outline of the DSM cells; regular = outlines along the "
                             "building's two directions (a rectangle where the part fills one, else 0.5 m steps); "
                             "rectangle = that rectangle, else the largest rectangle that fits inside the place")


def configure_from(args) -> dict:
    configure(**DETAIL[args.surfaces_detail])
    return configure(denoise=args.surfaces_denoise, min_area=args.surfaces_min_area, min_width=args.surfaces_min_width,
                     min_share=args.surfaces_min_share, min_step=args.surfaces_min_step, min_rise=args.surfaces_min_rise, outline=args.surfaces_outline)


# --- what the DSM proposes for one mesh ------------------------------------------------------------

@dataclass
class Proposal:
    """A change the DSM supports and the keep rule would keep: a part to build, or a surface to
    re-plane. `options` maps the name the LLM answers with ("level" or "plane") to the plane."""
    kind: str                           # "part" | "replane"
    sids: list[str]                     # mesh roof surfaces it lies on / the surface to re-plane
    options: dict[str, np.ndarray]
    stats: dict                         # the judged surface on the first option (area, width, shares, ...)
    centre: tuple[float, float, float]
    severity: float
    polygon: object = None              # part: the plan area to cut out
    sign: str = ""                      # part: DSM "below" or "above" the mesh
    step_m: float = 0.0                 # median |mesh - DSM| over it
    core: bool = False                  # part: the one-plane core of a larger place
    notes: list[str] = field(default_factory=list)
    judged: dict = field(default_factory=dict)     # option name -> judge()


@dataclass
class Assessment:
    frame: Frame
    roofmap: RoofMap
    val: Val
    proposals: list[Proposal]
    skipped: dict                       # reason -> count: what the finder saw and the rules do not offer


def copy_map(rm: RoofMap) -> RoofMap:
    return RoofMap([Cell(c.id, c.polygon, c.plane, c.source) for c in rm.cells], rm.ground_z)


def _from_corner(g):
    """The polygon with its ring started at a true corner (or the simplifier cuts one off)."""
    shapely, _ = _deps()
    ring = np.asarray(g.exterior.coords)[:-1]
    k = int(np.lexsort((ring[:, 1], ring[:, 0]))[0])
    return shapely.Polygon(np.roll(ring, -k, axis=0), [np.asarray(r.coords) for r in g.interiors])


def _largest(poly):
    shapely, _ = _deps()
    pieces = [g for g in shapely.get_parts(shapely.make_valid(poly)) if g.geom_type == "Polygon" and g.area > 1e-6]
    return max(pieces, key=lambda g: g.area) if pieces else None


def part_polygons(frame: Frame, roofmap: RoofMap, mask: np.ndarray, sids: list[str]) -> list:
    """Plan areas to try for a group of 0.25 m cells, first choice first, each kept to the
    surfaces the cells lie on (the largest piece).
    OUTLINE "raw": the cells' boxes joined, the staircase straightened.
    OUTLINE "regular": outlines along the building's two directions: the rectangle around the
    cells when they fill RECT_SHARE of it, then the cells redrawn in steps of LATTICE_M.
    OUTLINE "rectangle": that rectangle, then the largest rectangle that fits inside the cells."""
    shapely, _ = _deps()
    from shapely import affinity
    cells = shapely.buffer(frame.poly_of(mask), 0.0)
    under = shapely.union_all([c.polygon for c in roofmap.cells if (c.source or c.id) in sids])
    shapes = []
    if OUTLINE != "raw":
        deg = math.degrees(frame.theta)
        rot = affinity.rotate(cells, -deg, origin=(0.0, 0.0))
        x0, y0, x1, y1 = rot.bounds
        h = frame.C / 2                                     # the turned cells, sampled finer than they are
        gx, gy = np.arange(x0 + h / 2, x1, h), np.arange(y0 + h / 2, y1, h)
        X, Y = np.meshgrid(gx, gy)
        M = shapely.contains_xy(rot, X, Y)
        if M.any():
            # a side of the rectangle stands where half of the part's depth is reached, not at its last cell
            cols, rows = M.mean(axis=0), M.mean(axis=1)
            cs, rs = np.nonzero(cols >= 0.5 * cols.max())[0], np.nonzero(rows >= 0.5 * rows.max())[0]
            xa, xb, ya, yb = gx[cs[0]] - h / 2, gx[cs[-1]] + h / 2, gy[rs[0]] - h / 2, gy[rs[-1]] + h / 2
            inner = M[rs[0]:rs[-1] + 1, cs[0]:cs[-1] + 1]
            if inner.mean() >= RECT_SHARE and inner.sum() >= RECT_SHARE * M.sum():
                shapes.append(shapely.box(xa, ya, xb, yb))
            if OUTLINE == "rectangle":
                _, ndimage = _deps()
                r0, r1, c0, c1 = largest_rectangle(ndimage.binary_closing(np.pad(M, 1), np.ones((3, 3), bool))[1:-1, 1:-1] | M)
                if r1 > r0:
                    shapes.append(shapely.box(gx[c0] - h / 2, gy[r0] - h / 2, gx[c1 - 1] + h / 2, gy[r1 - 1] + h / 2))
        if M.any() and OUTLINE == "regular":
            # the cells redrawn on a lattice that starts at that rectangle's corner
            ex = xa + LATTICE_M * np.arange(math.floor((x0 - xa) / LATTICE_M), math.ceil((x1 - xa) / LATTICE_M) + 1)
            ey = ya + LATTICE_M * np.arange(math.floor((y0 - ya) / LATTICE_M), math.ceil((y1 - ya) / LATTICE_M) + 1)
            boxes = []
            for i in range(len(ey) - 1):
                for j in range(len(ex) - 1):
                    sel = M[(gy >= ey[i]) & (gy < ey[i + 1])][:, (gx >= ex[j]) & (gx < ex[j + 1])]
                    if sel.size and sel.mean() >= 0.5:
                        boxes.append(shapely.box(ex[j], ey[i], ex[j + 1], ey[i + 1]))
            big = _largest(shapely.simplify(shapely.union_all(boxes), 0.0)) if boxes else None
            if big is not None:
                shapes.append(shapely.simplify(_from_corner(big), SIMPLIFY_M, preserve_topology=True))
        shapes = [affinity.rotate(g, deg, origin=(0.0, 0.0)) for g in shapes]
    else:
        rings = [_from_corner(g) for g in shapely.get_parts(shapely.simplify(cells, 0.0)) if g.geom_type == "Polygon"]
        shapes.append(shapely.simplify(shapely.union_all(rings), SIMPLIFY_M, preserve_topology=True))
    out = [_largest(shapely.intersection(shapely.make_valid(g), under)) for g in shapes]
    return [g for g in out if g is not None]


def part_polygon(frame: Frame, roofmap: RoofMap, mask: np.ndarray, sids: list[str]):
    """The first choice of `part_polygons`, or None."""
    return next(iter(part_polygons(frame, roofmap, mask, sids)), None)


def cut_part(roofmap: RoofMap, polygon, plane, new_id: str = "new"):
    """Cut `polygon` out of a copy of the roof map and stand it on `plane`: (map, plan area of
    the new cells)."""
    shapely, _ = _deps()
    rm = copy_map(roofmap)
    rm.cut(polygon, plane, new_id, scrap_w=SCRAP_W)
    return rm, shapely.union_all([c.polygon for c in rm.last_cut])


def assess(roofmap: RoofMap, frame: Frame, mode: str = "keep-type") -> Assessment:
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; the modes are {', '.join(MODES)}")
    val = Val.of(frame, roofmap)
    f = frame
    skipped: dict[str, int] = {}
    skip = lambda why: skipped.__setitem__(why, skipped.get(why, 0) + 1)
    out: list[Proposal] = []

    def candidate(mask, sids, region, core=False) -> tuple[Proposal | None, bool]:
        """(proposal or None, whether the part is a valid surface on its own DSM plane)."""
        st = val.stat(mask, val.P, own=True)
        if st is None or not st.get("plane_own"):
            return None, False
        pl = np.array(st["plane_own"])
        got = (None, False)
        for poly in part_polygons(f, roofmap, mask, sids):      # the first outline that gives a part to offer
            got = shaped(poly, pl, st, sids, region, core)
            if got[0] is not None:
                break
        return got

    def shaped(poly, pl, st, sids, region, core) -> tuple[Proposal | None, bool]:
        def judged(plane):
            try:
                _, area = cut_part(roofmap, poly, plane)
            except RoofMapError:
                return None
            return val.judge([("part", f.mask_of(area), np.asarray(plane, float), "new")])
        v = judged(pl)
        if v is None or not v["new"]:
            return None, False
        cx, cy = st["centre"]
        zin = float(pl[0] * cx + pl[1] * cy + pl[2])
        options, picked, notes = {}, {}, []
        if is_level(pl):
            if v["keep"]:
                options["level"], picked["level"] = pl, v
        else:
            wide = v["new"][0]["width"] >= SLOPE_WIDTH_M
            if mode == "keep-type":
                lv = judged([0.0, 0.0, zin]) if region["mesh_level"] else None
                if region["mesh_level"] and lv and lv["keep"]:
                    options["level"], picked["level"] = np.array([0.0, 0.0, zin]), lv
                    notes.append(f"The DSM reads {pitch_of(pl):.0f} deg here, but the mesh is level around it and a "
                                 f"level plane at {zin:.2f} m is valid for these DSM cells too "
                                 f"({_share_text(lv['new'][0])} within {TOL_M:g} m): the roof type is kept, the part is "
                                 "offered level only.")
                elif v["keep"] and wide:
                    options["plane"], picked["plane"] = pl, v
                elif v["keep"]:
                    skip(f"sloped part narrower than {SLOPE_WIDTH_M:g} m")
            elif v["keep"]:
                options["plane"], picked["plane"] = pl, v
        if not options:
            return None, bool(v["new_valid"])
        first = next(iter(picked.values()))
        if first["new"][0]["area"] < part_floor(f):
            skip("part smaller than the smallest part offered, once cut")
            return None, bool(v["new_valid"])
        return Proposal("part", sorted({o["sid"] for o in first["old"]}) or list(sids), options, first["new"][0],
                        (cx, cy, zin), region["step"] * first["new"][0]["area"], polygon=poly, sign=region["sign"],
                        step_m=region["step"], core=core, notes=notes, judged=picked), bool(v["new_valid"])

    for r in val.find():
        prop, valid = candidate(r["mask"], r["sids"], r)
        if prop is None and not valid and r["pitch"] <= MAX_PITCH_DEG:     # not one plane: its largest one-plane core
            co = val.core(r["mask"], r["plane"])
            if co is not None:
                mask, _ = co
                prop, _ = candidate(mask, [val.names[k] for k in np.unique(val.L[mask]).tolist() if k >= 0], r, core=True)
        if prop is None:
            skip("place where mesh and DSM differ, without a part the keep rule would keep")
        else:
            out.append(prop)

    for row in val.table():
        if row["valid"] is not False or not row.get("plane_own"):
            continue
        pl = np.array(row["plane_own"])
        if DENOISE_M > 0 and row["area"] < MIN_PART_M2:
            skip("surface smaller than the smallest part: not re-planed")
            continue
        if LEVEL_RISE_M > 0 and row["pitch"] < LEVEL_MESH_DEG and not is_level(pl):
            under = val.L == val.names.index(row["sid"])
            rise = float(np.ptp(pl[0] * f.X[under] + pl[1] * f.Y[under])) if under.any() else 0.0
            if rise < LEVEL_RISE_M:
                skip(f"level surface whose DSM plane rises less than {LEVEL_RISE_M:g} m over it: left level")
                continue
        if mode == "keep-type" and (row["pitch"] < LEVEL_MESH_DEG) != (row["pitch_own"] < LEVEL_DEG):
            skip("re-plane that would change the roof type")
            continue
        j = val.judge([("refit", row["sid"], pl, None)])
        if not j["keep"]:
            skip("surface off the DSM without a plane the keep rule would keep")
            continue
        cx, cy = row["centre"]
        name = "level" if is_level(pl) else "plane"
        o = j["old"][0]
        out.append(Proposal("replane", [row["sid"]], {name: pl},
                            {**row, "share25_new": o["share_after"][0], "share05_new": o["share_after"][1]},
                            (cx, cy, float(pl[0] * cx + pl[1] * cy + pl[2])),
                            abs(row.get("own_minus_mesh") or 0.0) * row["area"] + 1e-3 * row["area"],
                            step_m=abs(row.get("own_minus_mesh") or 0.0), judged={name: j}))
    # a part that is most of one surface which is also offered a re-plane is that re-plane
    areas = {row["sid"]: row["area"] for row in val.table()}
    whole = {p.sids[0] for p in out if p.kind == "replane"}
    for p in [p for p in out if p.kind == "part"]:
        if len(p.sids) == 1 and p.sids[0] in whole and p.stats["area"] >= 0.5 * areas.get(p.sids[0], math.inf):
            out.remove(p)
            skip("part that is most of its surface: offered as a re-plane")
    out.sort(key=lambda p: -p.severity)
    return Assessment(frame, roofmap, val, out, skipped)


_LAST: dict = {}


def assess_model(model, building: dict, mode: str | None = None) -> Assessment | None:
    """The assessment of a surface model against its building's DSM grid; None when the building
    has no grid. The last one is remembered: the localizer and the keep rule of one step ask
    for the same mesh."""
    frame = frame_of(building)
    if frame is None:
        return None
    mode = mode or building.get("surfaces_mode") or "keep-type"
    key = (hashlib.sha1(np.ascontiguousarray(model.V).tobytes() + np.ascontiguousarray(model.F).tobytes()).hexdigest(),
           id(frame), mode)
    if _LAST.get("key") != key:
        _LAST.clear()
        _LAST.update(key=key, value=assess(RoofMap.from_model(model), frame, mode))
    return _LAST["value"]


def summary_of(mesh, building: dict) -> dict | None:
    """q_valid and the surface states of a mesh, for the score report; None without a DSM grid."""
    try:
        frame = frame_of(building)
        if frame is None:
            return None
        from .surfaces import build_model
        model = build_model(mesh, building.get("ground_z", 0.0))
        return Val.of(frame, RoofMap.from_model(model)).summary()
    except (ValidError, RoofMapError) as e:
        return {"error": str(e)}
