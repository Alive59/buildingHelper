"""A terraced reading of the DSM: level treads, each with a sloped strip along its downhill edge.

A stepped roof (setback floors: terraces one below the other, each ending in a short sloped strip
above the wall down to the next) defeats the other structure stages. A plane fitted through a
strip and the terrace behind it lies closer to the DSM than one level does, so the plane-fitting
pipeline emits tilted faces across the terrace; a level face that spans two treads reads as one
pitched plane; and no roof kind is "level with a strip on one edge" (case07 of the Taito set,
LIAO 2026-12-20: "should be on the same elevation, without that many non-parallel steps within").

Here the DSM is read cell by cell on a raster turned to the building's direction:
- a cell is level or sloped by the plane of its 1.25 m window (cells across a riser are neither);
- a strip is a band of sloped cells rising along one of the building's directions that has its own
  evidence: a riser (or the outline) on its low side, and level roof at its top height on its high side;
- a tread is a connected area of level cells at one height.
Mesh faces that this reading contradicts (a pitched face over a tread, a level face over a strip or
over two treads), with the faces that share their treads, are offered as one change: their area is
cut again along the building's directions, one face per tread and per strip. Nothing is built unless
the LLM asks for it.
"""
from __future__ import annotations

import math

import numpy as np

from .roofmap import Cell, RoofMapError
from . import valid as V

WINDOW = 5                  # cells of 0.25 m: the window whose plane classes a cell
LEVEL_DEG = 4.0             # a window flatter than this is level ...
LEVEL_RES_M = 0.08          # ... when its cells lie this close to its plane on mean
SLOPE_MIN_DEG = 5.0         # a window between these pitches is sloped ...
SLOPE_MAX_DEG = 45.0
SLOPE_RES_M = 0.10          # ... when its cells lie this close to its plane
SLOPE_DIR_DEG = 25.0        # ... and it rises within this of one of the building's four directions
STRIP_WIDTH_M = 0.75        # a strip is at least this wide ...
STRIP_LENGTH_M = 2.0        # ... and this long
RISER_M = 0.4               # the DSM drops this much just below a strip (or the outline is there)
TOP_M = 0.3                 # the level roof above a strip stands within this of the strip's top
BEYOND_M = 3.0              # ... and does not fall away from it as far as this (or to the next wall)
SIDE_SHARE = 0.6            # share of the cells beside a strip that must show the riser / the level roof
TREAD_M2 = 2.0              # a tread is at least this large
TREAD_STEP_M = 0.12         # neighbouring level cells closer than this in height are one tread
TREAD_SAME_M = 0.2          # treads that touch and differ less than this are one
TREAD_SPREAD_M = 0.2        # nine in ten of a tread's cells lie this close to its level
GROW_STRIP_M = 0.2          # a strip grows over neighbouring cells this close to its plane ...
STRIP_GROW = 6              # ... at most this many cells outward
GROW_TREAD_M = 0.3          # a tread grows over neighbouring cells this close to its level (objects, small steps) ...
TREAD_GROW = 200            # ... cell by cell, at most this far
FACE_READ_SHARE = 0.7       # a face is read when this share of its cells is tread or strip
MISMATCH_M2 = 4.0           # ... and it is contradicted on this much area or FACE_SHARE of it
MISMATCH_SHARE = 0.15
PITCHED_DEG = 3.0           # a mesh face steeper than this is pitched
OFF_LEVEL_M = 0.3           # a level mesh face this far from the tread's level is on another tread
RIM_M = 0.3                 # a rim of a label inside a neighbouring face, narrower than this, follows that face's border
RIM_M2 = 0.25               # ... when it is at least this large (a smaller one is the tip where two borders cross)
FOLD_CELLS = 3              # the top edge of a strip is made straight where it strays at most this many cells
ISLAND_M2 = 1.0             # a piece of a tread or strip smaller than this goes to what surrounds it


def _plane_windows(Z: np.ndarray):
    """Per cell, the least-squares plane of the cells in its window that have a value: slope along the
    columns and the rows (per cell), mean absolute residual, and whether enough cells were there."""
    h = WINDOW // 2
    pad = np.pad(Z, h, constant_values=np.nan)
    win = np.lib.stride_tricks.sliding_window_view(pad, (WINDOW, WINDOW)).reshape(*Z.shape, WINDOW * WINDOW)
    jj, ii = np.meshgrid(np.arange(WINDOW) - h, np.arange(WINDOW) - h)
    i, j = ii.ravel().astype(float), jj.ravel().astype(float)
    ok = np.isfinite(win)
    z = np.where(ok, win, 0.0)
    n = ok.sum(axis=2).astype(float)
    S = lambda w: (ok * w).sum(axis=2)
    A = np.empty(Z.shape + (3, 3))
    A[..., 0, 0], A[..., 0, 1], A[..., 0, 2] = S(i * i), S(i * j), S(i)
    A[..., 1, 0], A[..., 1, 1], A[..., 1, 2] = A[..., 0, 1], S(j * j), S(j)
    A[..., 2, 0], A[..., 2, 1], A[..., 2, 2] = A[..., 0, 2], A[..., 1, 2], n
    b = np.stack([(z * i).sum(axis=2), (z * j).sum(axis=2), z.sum(axis=2)], axis=-1)
    enough = (n >= int(round(0.6 * WINDOW * WINDOW))) & np.isfinite(Z)
    A[~enough] = np.eye(3)
    with np.errstate(all="ignore"):
        det = np.linalg.det(A)
        enough &= np.abs(det) > 1e-6
        A[~enough] = np.eye(3)
        p = np.linalg.solve(A, b[..., None])[..., 0]
    fit = p[..., 0:1] * i + p[..., 1:2] * j + p[..., 2:3]
    res = (np.abs(win - fit) * ok).sum(axis=2) / np.maximum(n, 1)
    return p[..., 0], p[..., 1], res, enough


def _shifted(mask: np.ndarray, di: int, dj: int, k0: int, k1: int) -> np.ndarray:
    """Cells `k0`..`k1` steps beyond `mask` in direction (di, dj), not in the mask itself."""
    out = np.zeros_like(mask)
    for k in range(k0, k1 + 1):
        s = np.zeros_like(mask)
        a, b = k * di, k * dj
        src = mask[max(0, -a):mask.shape[0] - max(0, a), max(0, -b):mask.shape[1] - max(0, b)]
        s[max(0, a):mask.shape[0] - max(0, -a), max(0, b):mask.shape[1] - max(0, -b)] = src
        out |= s
    return out & ~mask


def _mode_1d(L: np.ndarray, axis: int, n_labels: int, size: int = 5) -> np.ndarray:
    """Each cell takes the label most frequent among `size` cells along `axis` (cells without a
    label do not vote and stay without one). Straight borders lose their jags; corners stay."""
    from scipy import ndimage
    best, out = np.zeros(L.shape), L.copy()
    for k in range(n_labels):
        cnt = ndimage.uniform_filter1d((L == k).astype(float), size, axis=axis, mode="constant")
        cnt += 1e-3 * (L == k)                         # ties keep the cell's own label
        take = cnt > best
        best[take], out[take] = cnt[take], k
    out[L < 0] = -1
    return out


class Reading:
    """The DSM of one building read as treads and strips, on a raster turned to the building."""

    def __init__(self, g):
        from scipy import ndimage
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        self.g, f = g, g.f
        self.C = C = f.C
        ct, st = math.cos(f.theta), math.sin(f.theta)
        self.eu, self.ev = np.array([ct, st]), np.array([-st, ct])       # the raster's column and row directions
        xs, ys = f.X[f.inside], f.Y[f.inside]
        if not len(xs):
            raise ValueError("no DSM cell inside the footprint")
        u, v = xs * ct + ys * st, -xs * st + ys * ct
        pad = WINDOW + 2
        self.u0, self.v0 = float(u.min()) - pad * C, float(v.min()) - pad * C
        self.nu = int(math.ceil((float(u.max()) - self.u0) / C)) + pad
        self.nv = int(math.ceil((float(v.max()) - self.v0) / C)) + pad
        U, Vv = np.meshgrid(self.u0 + (np.arange(self.nu) + 0.5) * C, self.v0 + (np.arange(self.nv) + 0.5) * C)
        self.Xr, self.Yr = U * ct - Vv * st, U * st + Vv * ct
        j = np.round((self.Xr - f.xc[0]) / C).astype(int)
        i = np.round((self.Yr - f.yc[0]) / C).astype(int)
        ok = (i >= 0) & (i < f.ny) & (j >= 0) & (j < f.nx)
        ic, jc = np.clip(i, 0, f.ny - 1), np.clip(j, 0, f.nx - 1)
        self.inside = ok & f.inside[ic, jc]
        self.Z = np.where(self.inside, g.Zd[ic, jc], np.nan)
        self.face = np.where(self.inside, g.G[ic, jc], -1)               # the mesh face over each cell
        self.H = np.where(self.inside, g.H[ic, jc], np.nan)
        self.src = (ic, jc)

        gi, gj, res, enough = _plane_windows(self.Z)
        gv, gu = gi / C, gj / C                                          # rise per metre along the rows, the columns
        slope = np.hypot(gu, gv)
        self.level = enough & (slope < math.tan(math.radians(LEVEL_DEG))) & (res < LEVEL_RES_M)
        sloped = enough & (slope >= math.tan(math.radians(SLOPE_MIN_DEG))) & \
            (slope <= math.tan(math.radians(SLOPE_MAX_DEG))) & (res < SLOPE_RES_M)

        # treads: level cells joined where neighbours stand at one height
        idx = -np.ones(self.Z.shape, int)
        idx[self.level] = np.arange(int(self.level.sum()))
        rows, cols = [], []
        for a, b in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])):
            both = self.level[a] & self.level[b]
            with np.errstate(invalid="ignore"):
                both &= np.abs(self.Z[a] - self.Z[b]) < TREAD_STEP_M
            rows.append(idx[a][both])
            cols.append(idx[b][both])
        n = int(self.level.sum())
        self.tread = -np.ones(self.Z.shape, int)
        self.levels: list[float] = []
        if n:
            r, c = np.concatenate(rows), np.concatenate(cols)
            _, lab = connected_components(coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n)), directed=False)
            comp = -np.ones(self.Z.shape, int)
            comp[self.level] = lab
            sizes = np.bincount(lab)
            keep = [k for k in np.nonzero(sizes * C * C >= TREAD_M2)[0]
                    if float(np.percentile(np.abs(self.Z[comp == k] - np.median(self.Z[comp == k])), 90)) <= TREAD_SPREAD_M]
            heights = {k: float(np.median(self.Z[comp == k])) for k in keep}
            parent = {k: k for k in keep}

            def root(k):
                while parent[k] != k:
                    k = parent[k]
                return k
            grown = {k: ndimage.binary_dilation(comp == k, iterations=2) for k in keep}
            for a_i, a_k in enumerate(keep):
                for b_k in keep[a_i + 1:]:
                    if abs(heights[a_k] - heights[b_k]) < TREAD_SAME_M and (grown[a_k] & grown[b_k]).any():
                        parent[root(b_k)] = root(a_k)
            for t, r0 in enumerate(sorted({root(k) for k in keep})):
                m = np.isin(comp, [k for k in keep if root(k) == r0])
                self.tread[m] = t
                self.levels.append(float(np.median(self.Z[m])))

        # strips: bands of sloped cells rising along a building direction, with a riser below and level roof above
        self.strip = -np.ones(self.Z.shape, int)
        self.strips: list[dict] = []
        ang = np.degrees(np.arctan2(gv, gu))                             # direction of rise in the raster, 0 = +columns
        w_min, l_min = int(round(STRIP_WIDTH_M / C)), int(round(STRIP_LENGTH_M / C))
        bands = []
        self.band = np.zeros(self.Z.shape, bool)                         # evenly sloped roof: no tread grows over it
        for name, deg, (di, dj) in (("+u", 0.0, (0, 1)), ("+v", 90.0, (1, 0)), ("-u", 180.0, (0, -1)), ("-v", -90.0, (-1, 0))):
            off = np.abs((ang - deg + 180.0) % 360.0 - 180.0)
            lab, count = ndimage.label(sloped & (off <= SLOPE_DIR_DEG))
            for k in range(1, count + 1):
                m = lab == k
                ii, jj = np.nonzero(m)
                across = (np.ptp(ii) if di else np.ptp(jj)) + 1
                along = (np.ptp(jj) if di else np.ptp(ii)) + 1
                if across < w_min or along < l_min or m.sum() < w_min * l_min:
                    continue
                bands.append((name, di, dj, m, across, along))
                self.band |= m
        self.bands: list[dict] = []                                      # each band with the test that decided it
        for name, di, dj, m, across, along in bands:
            z = self.Z[m]
            lo, hi = float(np.percentile(z, 5)), float(np.percentile(z, 95))
            rec = {"dir": (di, dj), "name": name, "cells": m, "lo": lo, "hi": hi, "why": "strip"}
            self.bands.append(rec)
            # past the cells a riser or a fold spoils (their windows straddle it)
            h = WINDOW // 2
            below, above = _shifted(m, -di, -dj, h + 1, h + 4), _shifted(m, di, dj, h, h + 3)
            zb = self.Z[below]
            if not below.any() or not above.any():
                rec["why"] = "nothing below or above it"
                continue
            gone = float(np.isnan(zb).mean())
            with np.errstate(invalid="ignore"):
                drop = float((zb[np.isfinite(zb)] <= lo - RISER_M).mean()) if np.isfinite(zb).any() else 0.0
            rec.update(outline=gone, drop=drop)
            if gone + (1 - gone) * drop < SIDE_SHARE:
                rec["why"] = "no riser and no outline below it"
                continue
            with np.errstate(invalid="ignore"):
                near = above & (np.abs(self.Z - hi) <= TOP_M)
            rec["near"] = float(near.sum()) / float(above.sum())
            if near.sum() < SIDE_SHARE * above.sum():
                rec["why"] = "the roof above it does not stand at its top"
                continue
            level, rec["beyond_m"], rec["beyond_slope"] = self._level_beyond(m, di, dj, hi)
            if not level:
                rec["why"] = "the roof beyond its top falls away or ends: a ridge, not a tread"
                continue
            treads = self.tread[near]
            treads = treads[treads >= 0]
            t = int(np.bincount(treads).argmax()) if len(treads) else -1
            if t < 0 or abs(self.levels[t] - hi) > TOP_M:
                # no tread was classed there (roof equipment, small steps): the roof at that height is one
                # when it is level as a whole
                t = self._tread_by_height(near)
                if t is None:
                    rec["why"] = "no level roof of TREAD_M2 at its top's height"
                    continue
            self.strip[m] = len(self.strips)
            rise = float(np.median((gv if di else gu)[m] * (di + dj)))
            self.strips.append({"dir": (di, dj), "name": name, "tread": t, "lo": lo, "hi": hi,
                                "slope": rise, "width": across * C, "length": along * C,
                                "riser": None if gone >= SIDE_SHARE else float(lo - np.nanmedian(zb)),
                                "outline": gone >= SIDE_SHARE, "band": len(self.bands) - 1})

        # A band with only the outline below it shows no drop: it is a strip only when it rises the way the
        # bands with a drop below them rise (the stairs go down one way; an edge that falls off is not a strip).
        seen = {s["dir"] for s in self.strips if not s["outline"]}
        keep = [k for k, s in enumerate(self.strips) if not s["outline"] or s["dir"] in seen]
        if len(keep) < len(self.strips):
            for k, sdef in enumerate(self.strips):
                if k not in keep:
                    self.bands[sdef["band"]]["why"] = "only the outline below it, and no band with a drop rises its way"
            new = -np.ones(len(self.strips) + 1, int)
            new[keep] = np.arange(len(keep))
            self.strip = new[self.strip]
            self.strips = [self.strips[k] for k in keep]

        # Grow both over the cells a window could not class (beside a riser or a fold, under roof equipment):
        # a strip takes neighbours that lie on its plane, a tread takes neighbours near its level.
        ri, rj = np.meshgrid(np.arange(self.nv) * C, np.arange(self.nu) * C, indexing="ij")
        free = lambda: np.isfinite(self.Z) & (self.tread < 0) & (self.strip < 0)
        open_ = lambda: free() & ~self.band
        for k, sdef in enumerate(self.strips):
            di, dj = sdef["dir"]
            t = (ri if di else rj) * (di + dj)
            m = self.strip == k
            z0 = float(np.median(self.Z[m] - sdef["slope"] * t[m]))
            top = float(t[m].max())                    # downhill and sideways only: above its top the tread begins
            for _ in range(STRIP_GROW):
                with np.errstate(invalid="ignore"):
                    add = ndimage.binary_dilation(m) & free() & (t <= top + 1e-9) & \
                        (np.abs(self.Z - (z0 + sdef["slope"] * t)) <= GROW_STRIP_M)
                if not add.any():
                    break
                self.strip[add] = k
                m |= add
            sdef["width"] = float((np.ptp(np.nonzero(m)[0 if di else 1]) + 1) * C)
        for _ in range(TREAD_GROW):
            grew = False
            for t, lv in enumerate(self.levels):
                with np.errstate(invalid="ignore"):
                    add = ndimage.binary_dilation(self.tread == t) & open_() & (np.abs(self.Z - lv) <= GROW_TREAD_M)
                if add.any():
                    self.tread[add] = t
                    grew = True
            if not grew:
                break

        # treads at one level that growth brought together are one tread
        n_t = len(self.levels)
        parent2 = list(range(n_t))

        def root2(k):
            while parent2[k] != k:
                k = parent2[k]
            return k
        beside = [ndimage.binary_dilation(self.tread == k) for k in range(n_t)]
        for a_k in range(n_t):
            for b_k in range(a_k + 1, n_t):
                if abs(self.levels[a_k] - self.levels[b_k]) < TREAD_SAME_M and (beside[a_k] & beside[b_k]).any():
                    parent2[root2(b_k)] = root2(a_k)
        roots = sorted({root2(k) for k in range(n_t)})
        if len(roots) < n_t:
            new = np.array([roots.index(root2(k)) for k in range(n_t)] + [-1])
            self.tread = new[self.tread]
            self.levels = [float(np.median(self.Z[self.tread == t])) for t in range(len(roots))]
            for sdef in self.strips:
                sdef["tread"] = int(new[sdef["tread"]])

        # The fold between a strip and its tread is one straight line: the strip's top edge at its median place.
        for k, sdef in enumerate(self.strips):
            di, dj = sdef["dir"]
            sg, turn = di + dj, (lambda a: a) if di else (lambda a: a.T)
            St, Tr, Zt = turn(self.strip), turn(self.tread), turn(self.Z)          # views: the rise runs along the rows
            M = St == k
            cols = np.nonzero(M.any(axis=0))[0]
            if not len(cols):
                continue
            idx = np.arange(M.shape[0]) * sg
            tops = np.array([idx[M[:, c]].max() for c in cols])
            top = int(np.median(tops))
            for c, tc in zip(cols, tops):
                if tc == top or abs(tc - top) > FOLD_CELLS:
                    continue
                if tc > top:
                    rows = np.nonzero(M[:, c] & (idx > top))[0]
                    St[rows, c], Tr[rows, c] = -1, sdef["tread"]
                else:
                    rows = np.nonzero((idx > tc) & (idx <= top) & np.isfinite(Zt[:, c]) & (St[:, c] < 0) &
                                      ((Tr[:, c] == sdef["tread"]) | (Tr[:, c] < 0)))[0]
                    St[rows, c] = k

    def _level_beyond(self, m: np.ndarray, di: int, dj: int, hi: float):
        """Past the top of band `m` the roof does not fall away: the medians of the rows of cells beyond it, out
        to BEYOND_M or to the next wall, do not fall steeper than LEVEL_DEG (past a ridge they do).
        Returns (level or not, how far the roof beyond it was followed in metres, its median slope or None)."""
        ds, zs, before = [], [], _shifted(m, di, dj, 1, 1)
        for k in range(max(WINDOW // 2, 2), int(round(BEYOND_M / self.C)) + 1):
            row = _shifted(m, di, dj, k, k) & ~before
            before |= row
            z = self.Z[row]
            if not row.any() or np.isfinite(z).mean() < 0.5:
                break
            med = float(np.nanmedian(z))
            if abs(med - hi) > max(RISER_M, TOP_M):
                break                                                     # the next wall
            ds.append(k * self.C)
            zs.append(med)
        if len(ds) < 3:
            return False, (ds[-1] if ds else 0.0), None
        pairs = [(zs[b] - zs[a]) / (ds[b] - ds[a]) for a in range(len(ds)) for b in range(a + 1, len(ds))]
        slope = float(np.median(pairs))                                   # the median slope: equipment does not tip it
        return slope > -math.tan(math.radians(LEVEL_DEG)), ds[-1], slope

    def _tread_by_height(self, seed: np.ndarray):
        """A tread no window classed (roof equipment, small steps), found from the cells `seed` above a band:
        the connected roof within GROW_TREAD_M of their height that is not evenly sloped, if it is large enough.
        Its number, or None."""
        from scipy import ndimage
        lv = float(np.median(self.Z[seed]))
        with np.errstate(invalid="ignore"):
            cand = np.isfinite(self.Z) & (self.tread < 0) & (self.strip < 0) & ~self.band & (np.abs(self.Z - lv) <= GROW_TREAD_M)
        lab, _ = ndimage.label(cand)
        ids = np.unique(lab[seed & cand])
        m = np.isin(lab, ids[ids > 0])
        if m.sum() * self.C ** 2 < TREAD_M2:
            return None
        self.levels.append(float(np.median(self.Z[m])))
        self.tread[m] = len(self.levels) - 1
        return len(self.levels) - 1

    # --- against the mesh ------------------------------------------------------------------------

    def faces(self) -> dict:
        """Per mesh face: its cells, how much of it the reading covers, and where the reading contradicts it."""
        g, out, c2 = self.g, {}, self.C ** 2
        read = (self.tread >= 0) | (self.strip >= 0)
        lv = np.array(self.levels + [np.nan])
        stair = np.array([t in self.stair_treads() for t in range(len(self.levels))] + [False])
        for name in g.names:
            m = self.face == g.code[name]
            n = int(m.sum())
            if not n:
                continue
            pitched = V.pitch_of(g.plane(name)) > PITCHED_DEG
            on_tread, on_strip = m & (self.tread >= 0) & (self.strip < 0), m & (self.strip >= 0)
            with np.errstate(invalid="ignore"):
                off = np.abs(self.H - lv[self.tread]) > OFF_LEVEL_M
            treads = np.bincount(self.tread[on_tread], minlength=len(self.levels)) * c2 if on_tread.any() else np.zeros(len(self.levels))
            # A level face at the wrong height is no terrace matter; over two treads it is, where the other tread
            # is one of the stairs (it ends in a strip): a raised patch without one is a box on the roof.
            two = (treads >= TREAD_M2).sum() >= 2
            wrong = (on_tread if pitched else (on_strip | (on_tread & off & two & stair[self.tread])))
            out[name] = {"cells": m, "area": n * c2, "read": float((m & read).sum()) / n, "pitched": pitched,
                         "wrong_m2": float(wrong.sum()) * c2, "treads": treads,
                         "strip_m2": float(on_strip.sum()) * c2,
                         "strips": {int(k) for k in np.unique(self.strip[on_strip])}}
        return out

    def stair_treads(self) -> set:
        """The treads that end in a strip."""
        return {int(s["tread"]) for s in self.strips}

    def polygon_of(self, mask: np.ndarray):
        """The plan area of raster cells, as a polygon with its sides on the building's directions."""
        import shapely
        from shapely import affinity
        boxes = []
        for i in np.nonzero(mask.any(axis=1))[0]:
            row = np.r_[False, mask[i], False]
            starts, ends = np.nonzero(row[1:] & ~row[:-1])[0], np.nonzero(~row[1:] & row[:-1])[0]
            for a, b in zip(starts, ends):
                boxes.append(shapely.box(self.u0 + a * self.C, self.v0 + i * self.C, self.u0 + b * self.C, self.v0 + (i + 1) * self.C))
        if not boxes:
            return shapely.Polygon()
        return affinity.rotate(shapely.union_all(boxes), self.g.f.theta, origin=(0, 0), use_radians=True)

    def strip_plane(self, k: int, mask: np.ndarray) -> tuple[float, float, float]:
        """The strip's plane: its own slope along the building's direction, meeting its tread's level at its top edge."""
        s = self.strips[k]
        di, dj = s["dir"]
        d = (self.ev if di else self.eu) * (di + dj)
        t = self.Xr[mask] * d[0] + self.Yr[mask] * d[1]
        top = float(t.max()) + self.C / 2
        slope = max(s["slope"], math.tan(math.radians(SLOPE_MIN_DEG)))
        return (slope * d[0], slope * d[1], self.levels[s["tread"]] - slope * top)


def find_terraces(rm, frame) -> list:
    """Offers (structure.Offer, kind "terrace"): one per connected group of faces the terraced reading contradicts."""
    import shapely
    from scipy import ndimage
    from . import structure as S
    g = S.Grid(frame, rm)
    try:
        rd = Reading(g)
    except ValueError:
        return []
    if not rd.levels:
        return []
    info = rd.faces()
    read = {n: d for n, d in info.items() if d["read"] >= FACE_READ_SHARE}
    wrong = {n for n, d in read.items() if d["wrong_m2"] >= MISMATCH_M2 or
             (d["wrong_m2"] >= ISLAND_M2 and d["wrong_m2"] >= MISMATCH_SHARE * d["area"])}
    if not wrong:
        return []
    treads_hit = {int(t) for n in wrong for t in np.nonzero(read[n]["treads"] >= ISLAND_M2)[0]} | \
        {rd.strips[int(k)]["tread"] for n in wrong for k in np.unique(rd.strip[read[n]["cells"] & (rd.strip >= 0)])}
    # ... and the faces that lie on the same treads, level already: they become one face with them
    share = {n for n, d in read.items() if n not in wrong and not d["pitched"] and d["treads"].sum() and
             int(d["treads"].argmax()) in treads_hit and d["treads"].max() >= 0.5 * d["area"]}
    # ... and the pitched faces that already are part of a strip of those treads: one strip, one face
    share |= {n for n, d in read.items() if n not in wrong and d["pitched"] and d["strip_m2"] >= 0.5 * d["area"] and
              any(rd.strips[k]["tread"] in treads_hit for k in d["strips"])}
    names = sorted(wrong | share)
    area = shapely.union_all([g.polygon(n) for n in names])
    offers = []
    for part in sorted(S._pieces(area), key=lambda q: -q.area):
        group = [n for n in names if g.polygon(n).representative_point().within(part.buffer(1e-6)) or
                 g.polygon(n).intersection(part).area > 0.5 * g.polygon(n).area]
        if not any(n in wrong for n in group):
            continue
        try:
            o = _offer(g, rd, group, part, info)
        except (RoofMapError, ValueError):
            o = None
        if o is not None:
            offers.append(o)
    return offers


def _offer(g, rd: "Reading", group: list[str], area, info: dict):
    import shapely
    from scipy import ndimage
    from . import structure as S
    f, c2 = g.f, rd.C ** 2
    codes = [g.code[n] for n in group]
    mine = np.isin(rd.face, codes)
    # labels: treads 0..T-1, strips T.., over the group's cells and a rim around them (so the pieces cover its border)
    T = len(rd.levels)
    lab = np.where(rd.strip >= 0, T + rd.strip, rd.tread)
    rim = ndimage.binary_dilation(mine, iterations=3)
    lab = np.where(rim, lab, -1)
    used = [k for k in np.unique(lab[mine]) if k >= 0 and (lab[mine] == k).sum() * c2 >= ISLAND_M2]
    if not used:
        return None
    known = np.isin(lab, used) & mine
    if not known.any():
        return None
    _, (ni, nj) = ndimage.distance_transform_edt(~known, return_indices=True)
    lab = np.where(rim, lab[ni, nj], -1)                                  # cells without a label take the nearest one
    order = {int(k): n for n, k in enumerate(used)}
    lut = -np.ones(int(lab.max()) + 2, int)
    for k, n in order.items():
        lut[k] = n
    L = lut[lab]                                                          # -1 (outside the rim) reads the last entry: -1
    # A level face that stands at its tread's level keeps that tread over all of it, but for another tread that
    # really lies on it (TREAD_M2 of it, off its level): the reading moves no border between level faces that are
    # right already. (The heights are medians over 1.25 m; beside a high wall the raster's border lies cells off,
    # and a tread cut by it would reach onto the roof below.)
    is_tread = np.array([k < T for k in used] + [False])
    stairs = rd.stair_treads()
    keeps: dict[str, tuple] = {}                                          # such a face: its tread, the other treads on it
    for nm in group:
        d = info[nm]
        if d["pitched"] or not d["treads"].sum():
            continue
        t = int(d["treads"].argmax())
        if t not in order or abs(float(np.nanmedian(rd.H[rd.face == g.code[nm]])) - rd.levels[t]) > OFF_LEVEL_M:
            continue
        real = [order[k] for k in order if k < T and k != t and k in stairs and d["treads"][k] >= TREAD_M2 and
                abs(rd.levels[k] - rd.levels[t]) > OFF_LEVEL_M]
        own = (rd.face == g.code[nm]) & (L >= 0) & is_tread[L] & ~np.isin(L, real)
        L[own] = order[t]
        keeps[nm] = (order[t], real)
    for _ in range(2):
        L = _mode_1d(_mode_1d(L, 1, len(used)), 0, len(used))
    for n in range(len(used)):                                            # islands go to what surrounds them
        parts, count = ndimage.label(L == n)
        if count > 1:
            sizes = ndimage.sum(np.ones_like(L), parts, index=range(1, count + 1))
            for k, size in enumerate(sizes, start=1):
                if size * c2 < ISLAND_M2 or (k != int(np.argmax(sizes)) + 1 and size * c2 < TREAD_M2):
                    L[parts == k] = -2
    if (L == -2).any():
        _, (ni, nj) = ndimage.distance_transform_edt(L < 0, return_indices=True)
        L = np.where(L == -2, L[ni, nj], L)
    rm = V.copy_map(g.rm)
    rm.cells = [c for c in rm.cells if (c.source or c.id) not in group]
    taken = {(c.source or c.id) for c in rm.cells}
    pieces, notes, left = [], [], area
    free = list(group)
    by_size = sorted(range(len(used)), key=lambda n: -int((L == n).sum()))
    named = {}
    # The pieces, cut on the raster. Then a border the faces already have (a riser) is put back exactly where
    # it is: the raster misses it by up to half a cell, which leaves a rim of one label inside the face next
    # door; such a rim (nowhere RIM_M wide) goes to the piece it lies against inside that face.
    per_label: dict[int, object] = {}
    for n in range(len(used)):
        q = S._pieces(shapely.intersection(rd.polygon_of(L == n), area))
        if q:
            per_label[n] = shapely.union_all(q)
    # ... and a face that keeps its tread keeps its border with the next face to the millimetre: what the raster
    # gave of another tread inside it is its own.
    for nm, (mine_n, real) in keeps.items():
        fpoly = g.polygon(nm)
        for n in list(per_label):
            if n == mine_n or n in real or not is_tread[n]:
                continue
            inside_f = shapely.intersection(per_label[n], fpoly)
            if inside_f.is_empty or inside_f.area < 1e-9:
                continue
            per_label[n] = shapely.difference(per_label[n], inside_f)
            per_label[mine_n] = shapely.union(per_label.get(mine_n, shapely.Polygon()), inside_f)
    for nm in group:
        fpoly = g.polygon(nm)
        inside = {n: shapely.union_all(S._pieces(shapely.intersection(q, fpoly))) for n, q in per_label.items()}
        for n, part in inside.items():
            for rim in S._pieces(part):
                if rim.area < RIM_M2 or not rim.buffer(-RIM_M / 2).is_empty:
                    continue                           # a real part of the face, or the tip of a wedge: left as cut
                to = max((m for m in inside if m != n and not inside[m].is_empty),
                         key=lambda m: rim.buffer(1e-3).intersection(inside[m].boundary).length, default=None)
                if to is None or rim.buffer(1e-3).intersection(inside[to].boundary).length < 0.1:
                    continue
                per_label[n] = shapely.difference(per_label[n], rim)
                per_label[to] = shapely.union(per_label[to], rim)
    for n in by_size:
        k = used[n]
        m = (L == n)
        if n not in per_label:
            continue
        poly = S._snap(shapely.union_all(S._pieces(shapely.intersection(per_label[n], area))).simplify(1e-6))
        if poly.is_empty or poly.area < 1e-3:
            continue
        if k < T:
            plane, what = (0.0, 0.0, float(rd.levels[k])), "tread"
            over = max(free, key=lambda nm: g.polygon(nm).intersection(poly).area, default=None)
            name = over if over is not None and g.polygon(over).intersection(poly).area > 0 else None
            if name is not None:
                free.remove(name)
        else:
            plane, what, name = rd.strip_plane(k - T, m & mine if (m & mine).any() else m), "strip", None
        if name is None:
            stem, i = ("S" if what == "strip" else "T"), 1
            while f"{stem}{i}" in taken or f"{stem}{i}" in named.values():
                i += 1
            name = f"{stem}{i}"
        named[n] = name
        for q_i, q in enumerate(S._pieces(poly)):
            rm.cells.append(Cell(f"{name}.t{q_i}", q, plane, name))
        pieces.append({"polygon": poly, "plane": plane, "to": name, "what": what,
                       **({"strip": rd.strips[k - T]} if k >= T else {"level": float(rd.levels[k])})})
        left = shapely.difference(left, poly)
    if not pieces:
        return None
    for q in S._pieces(left):                                             # what the raster missed along the border
        near = max(pieces, key=lambda p: p["polygon"].buffer(rd.C).intersection(q).area)
        near["polygon"] = S._snap(shapely.union(near["polygon"], q))
        rm.cells.append(Cell(f"{near['to']}.x{len(rm.cells)}", q, near["plane"], near["to"]))
    t = np.zeros((f.ny, f.nx), bool)
    for n in group:
        t |= g.mask(n)
    t &= f.inside & ~f.edge & np.isfinite(g.Zd)
    e0 = g.distance(t)
    e1 = S.Grid(f, rm).distance(t)
    if e0 is None or e1 is None:
        return None
    treads = [p for p in pieces if p["what"] == "tread"]
    strips = [p for p in pieces if p["what"] == "strip"]
    for p in treads:
        was = sorted(n for n in group if g.polygon(n).intersection(p["polygon"]).area >= ISLAND_M2)
        notes.append(f"{p['to']}: a level tread at {p['level']:.2f} m, {p['polygon'].area:.1f} m2 (now "
                     + ", ".join(f"{n} {_was(g, n)}" for n in was) + ")")
    for p in strips:
        s = p["strip"]
        notes.append(f"{p['to']}: a strip {s['width']:.1f} m wide and {s['length']:.1f} m long along the low edge of "
                     f"{named.get(order.get(s['tread'], -1), 'its tread')}, {math.degrees(math.atan(max(s['slope'], 0))):.0f} deg "
                     f"in the DSM, {p['polygon'].area:.1f} m2; below it "
                     + ("the outline" if s["outline"] else f"the DSM drops {s['riser']:.1f} m"))
    lines = []
    for i in range(len(pieces)):
        for j in range(i + 1, len(pieces)):
            common = pieces[i]["polygon"].boundary.intersection(pieces[j]["polygon"].buffer(1e-3))
            for gg in shapely.get_parts(common):
                if gg.geom_type == "LineString" and gg.length > 0.2:
                    lines.append([tuple(c) for c in gg.coords])
    return S.Offer("terrace", group[0], rm, t, e0, e1, float(area.area), [], pieces, "terrace",
                   float(area.area), notes=notes, lines=lines, names=list(group))


def _was(g, name: str) -> str:
    p = g.plane(name)
    pitch = V.pitch_of(p)
    q = g.polygon(name).representative_point()
    return f"{pitch:.0f} deg" if pitch > PITCHED_DEG else f"level {p[0] * q.x + p[1] * q.y + p[2]:.2f} m"
