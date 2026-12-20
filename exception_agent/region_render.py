"""Pictures of one region of a surface model, for a vision LLM (numpy + stdlib only).

`render_region` draws the whole mesh in grays (shaded by slope with a fixed light, brightened
with height, white background) and marks one region on it:

  faces     tinted red-orange (the shading stays visible), with a dark red line around the set
            that is drawn on top, so a marked face hidden in this view still leaves a trace;
            a marked face seen from behind gets red and blue stripes
  edges     magenta lines, 3 px, always on top
  vertices  small magenta squares
  labels    text at a 3D anchor, dark on a small white box

Views: "top" is orthographic from above with north (+y) up and east (+x) right, like an ortho
image; "oblique" looks from the south-west and down 35 degrees; "oblique_ne" from the
north-east. No view culls back faces: a face seen from behind is drawn bluish, so a hole (the
inside of the building shows through it) and a face wound inward read as such.
"""
import math
import struct
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

from .surfaces import SurfaceModel

VIEWS = ("top", "oblique", "oblique_ne")
_ELEVATION_DEG = 35.0
_AZIMUTH_DEG = {"oblique": 45.0, "oblique_ne": 225.0}    # direction the camera looks toward
_LIGHTS = {"top": (-1.0, 1.0, 2.0), "oblique": (-2.0, -1.0, 3.0), "oblique_ne": (2.0, 1.0, 3.0)}

_WHITE = np.array([255.0, 255.0, 255.0])
_REGION = np.array([235.0, 70.0, 20.0])      # red-orange tint of marked faces
_REGION_MIX = 0.55
_STRIPE_PX = 5                               # width of the stripes on a marked face seen from behind
_REGION_LINE = (170.0, 0.0, 0.0)
_MAGENTA = (255.0, 0.0, 255.0)
_CYAN = (0.0, 200.0, 255.0)                  # the building outline in the close-ups
_OUTSIDE = np.array([70.0, 110.0, 200.0])    # blue tint of what lies outside the building in the DSM close-up
_OUTLINE = (60.0, 60.0, 60.0)
_TEXT = (20.0, 20.0, 20.0)
_BOX_EDGE = (110.0, 110.0, 110.0)
_MARGIN = 0.08
_ZOOM_MARGIN = 0.25
_FONT_SCALE = 2

_FONT_ROWS = {
    "A": ".###. #...# #...# ##### #...# #...# #...#", "B": "####. #...# #...# ####. #...# #...# ####.",
    "C": ".###. #...# #.... #.... #.... #...# .###.", "D": "####. #...# #...# #...# #...# #...# ####.",
    "E": "##### #.... #.... ####. #.... #.... #####", "F": "##### #.... #.... ####. #.... #.... #....",
    "G": ".###. #...# #.... #.### #...# #...# .###.", "H": "#...# #...# #...# ##### #...# #...# #...#",
    "I": ".###. ..#.. ..#.. ..#.. ..#.. ..#.. .###.", "J": "..### ...#. ...#. ...#. ...#. #..#. .##..",
    "K": "#...# #..#. #.#.. ##... #.#.. #..#. #...#", "L": "#.... #.... #.... #.... #.... #.... #####",
    "M": "#...# ##.## #.#.# #.#.# #...# #...# #...#", "N": "#...# ##..# #.#.# #..## #...# #...# #...#",
    "O": ".###. #...# #...# #...# #...# #...# .###.", "P": "####. #...# #...# ####. #.... #.... #....",
    "Q": ".###. #...# #...# #...# #.#.# #..#. .##.#", "R": "####. #...# #...# ####. #.#.. #..#. #...#",
    "S": ".#### #.... #.... .###. ....# ....# ####.", "T": "##### ..#.. ..#.. ..#.. ..#.. ..#.. ..#..",
    "U": "#...# #...# #...# #...# #...# #...# .###.", "V": "#...# #...# #...# #...# #...# .#.#. ..#..",
    "W": "#...# #...# #...# #.#.# #.#.# ##.## #...#", "X": "#...# #...# .#.#. ..#.. .#.#. #...# #...#",
    "Y": "#...# #...# .#.#. ..#.. ..#.. ..#.. ..#..", "Z": "##### ....# ...#. ..#.. .#... #.... #####",
    "0": ".###. #...# #..## #.#.# ##..# #...# .###.", "1": "..#.. .##.. ..#.. ..#.. ..#.. ..#.. .###.",
    "2": ".###. #...# ....# ...#. ..#.. .#... #####", "3": ".###. #...# ....# ..##. ....# #...# .###.",
    "4": "...#. ..##. .#.#. #..#. ##### ...#. ...#.", "5": "##### #.... ####. ....# ....# #...# .###.",
    "6": ".###. #.... #.... ####. #...# #...# .###.", "7": "##### ....# ...#. ..#.. .#... .#... .#...",
    "8": ".###. #...# #...# .###. #...# #...# .###.", "9": ".###. #...# #...# .#### ....# ....# .###.",
    "-": "..... ..... ..... .###. ..... ..... .....", ".": "..... ..... ..... ..... ..... .##.. .##..",
    " ": "..... ..... ..... ..... ..... ..... .....", "_": "..... ..... ..... ..... ..... ..... #####",
    "/": "....# ....# ...#. ..#.. .#... #.... #....", "+": "..... ..#.. ..#.. ##### ..#.. ..#.. .....",
    ":": "..... .##.. .##.. ..... .##.. .##.. .....",
}
_FONT = {ch: np.array([[c == "#" for c in row] for row in rows.split()], dtype=bool)
         for ch, rows in _FONT_ROWS.items()}


# --- PNG -----------------------------------------------------------------------------------

def write_rgb_png(img: np.ndarray, path: Path) -> None:
    """8-bit RGB PNG from an (h, w, 3) array of values in [0, 255]."""
    arr = np.clip(np.nan_to_num(np.asarray(img, dtype=float)), 0, 255).astype(np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"write_rgb_png needs an (h, w, 3) array, got shape {arr.shape}")
    h, w = arr.shape[:2]
    rows = b"".join(b"\x00" + row.tobytes() for row in arr)

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


# --- camera --------------------------------------------------------------------------------

def _axes(view: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(right, up, look) unit vectors of the orthographic camera; `look` points into the scene."""
    if view == "top":
        return np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, -1.0])
    if view not in _AZIMUTH_DEG:
        raise ValueError(f"unknown view '{view}'; use one of {', '.join(VIEWS)}")
    az, el = math.radians(_AZIMUTH_DEG[view]), math.radians(_ELEVATION_DEG)
    look = np.array([math.cos(el) * math.sin(az), math.cos(el) * math.cos(az), -math.sin(el)])
    right = np.array([math.cos(az), -math.sin(az), 0.0])
    return right, np.cross(right, look), look


class _Camera:
    """Maps model points to pixel columns, rows and a depth (larger is nearer)."""

    def __init__(self, V: np.ndarray, view: str, size: int, zoom_box=None):
        self.size = size
        self.right, self.up, self.look = _axes(view)
        ok = np.isfinite(V).all(axis=1) if len(V) else np.zeros(0, dtype=bool)
        lo = hi = None
        margin = _MARGIN
        if view == "top" and zoom_box is not None:
            x0, y0, x1, y1 = (float(c) for c in zoom_box)
            if all(math.isfinite(c) for c in (x0, y0, x1, y1)):
                lo = np.array([min(x0, x1), min(y0, y1)])
                hi = np.array([max(x0, x1), max(y0, y1)])
                pad = _ZOOM_MARGIN * max(float((hi - lo).max()), 0.2)
                lo, hi, margin = lo - pad, hi + pad, 0.0
        if lo is None and ok.any():
            s = np.stack([V[ok] @ self.right, V[ok] @ self.up], axis=1)
            lo, hi = s.min(axis=0), s.max(axis=0)
        if lo is None:
            lo, hi = np.zeros(2), np.ones(2)
        span = max(float((hi - lo).max()), 1e-6)
        self.scale = size * (1 - 2 * margin) / span      # pixels per metre
        self.centre = (lo + hi) / 2

    def project(self, P: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        P = np.asarray(P, dtype=float).reshape(-1, 3)
        px = (P @ self.right - self.centre[0]) * self.scale + self.size / 2
        py = self.size / 2 - (P @ self.up - self.centre[1]) * self.scale   # image rows grow downward
        return px, py, -(P @ self.look)


def project_points(model: SurfaceModel, points, *, view: str = "top", size: int = 448,
                   zoom_box: tuple[float, float, float, float] | None = None) -> np.ndarray:
    """(n, 2) pixel positions (column, row) of 3D model points in the picture that
    `render_region` draws with the same view, size and zoom_box."""
    cam = _Camera(np.asarray(model.V, dtype=float).reshape(-1, 3), view, int(size), zoom_box)
    px, py, _ = cam.project(points)
    return np.stack([px, py], axis=1)


# --- drawing primitives --------------------------------------------------------------------

def _clip_segment(x0, y0, x1, y1, lo, hi):
    """Liang-Barsky: the part (t0, t1) of the segment inside the square [lo, hi]^2, or None."""
    t0, t1 = 0.0, 1.0
    dx, dy = x1 - x0, y1 - y0
    for p, q in ((-dx, x0 - lo), (dx, hi - x0), (-dy, y0 - lo), (dy, hi - y0)):
        if p == 0:
            if q < 0:
                return None
            continue
        t = q / p
        if p < 0:
            t0 = max(t0, t)
        else:
            t1 = min(t1, t)
    return (t0, t1) if t0 <= t1 else None


def _draw_lines(img, segments, color, width=1, zbuf=None, bias=0.0) -> None:
    """Lines on top of `img`. `segments` holds (x0, y0, d0, x1, y1, d1) in pixels and depth.
    With `zbuf`, only the parts that are not behind the drawn surface (within `bias`) show."""
    size = img.shape[0]
    offs = range(-(width // 2), width - width // 2)
    for x0, y0, d0, x1, y1, d1 in segments:
        if not all(math.isfinite(c) for c in (x0, y0, d0, x1, y1, d1)):
            continue
        clip = _clip_segment(x0, y0, x1, y1, -width, size + width)
        if clip is None:
            continue
        length = math.hypot(x1 - x0, y1 - y0) * (clip[1] - clip[0])
        t = np.linspace(clip[0], clip[1], int(length * 2) + 2)
        cx = np.floor(x0 + (x1 - x0) * t).astype(np.int64)
        cy = np.floor(y0 + (y1 - y0) * t).astype(np.int64)
        if zbuf is not None:
            inside = (cx >= 0) & (cx < size) & (cy >= 0) & (cy < size)
            seen = np.zeros(len(t), dtype=bool)
            seen[inside] = (d0 + (d1 - d0) * t[inside]) >= zbuf[cy[inside], cx[inside]] - bias
            cx, cy = cx[seen], cy[seen]
        for oy in offs:
            for ox in offs:
                xx, yy = cx + ox, cy + oy
                keep = (xx >= 0) & (xx < size) & (yy >= 0) & (yy < size)
                img[yy[keep], xx[keep]] = color


def _point_seen(zbuf, x: float, y: float, depth: float, bias: float, reach: int = 2) -> bool:
    """True when a point is not behind the drawn surface at some pixel within `reach` of it
    (so a point on the rim of a face, such as the middle of a wall seen from above, counts)."""
    size = zbuf.shape[0]
    c, r = math.floor(x), math.floor(y)
    win = zbuf[max(r - reach, 0):min(r + reach + 1, size), max(c - reach, 0):min(c + reach + 1, size)]
    return win.size > 0 and bool((win <= depth + bias).any())


def _fill_rect(img, x0, y0, x1, y1, color) -> None:
    size = img.shape[0]
    x0, y0, x1, y1 = max(int(x0), 0), max(int(y0), 0), min(int(x1), size), min(int(y1), size)
    if x0 < x1 and y0 < y1:
        img[y0:y1, x0:x1] = color


def _text_bitmap(text: str) -> np.ndarray:
    """Boolean bitmap of `text` in the 5x7 font, scaled; characters the font lacks are skipped."""
    glyphs = [_FONT[ch] for ch in str(text).upper() if ch in _FONT]
    if not glyphs:
        return np.zeros((7 * _FONT_SCALE, 0), dtype=bool)
    gap = np.zeros((7, 1), dtype=bool)
    row = np.concatenate([part for g in glyphs for part in (g, gap)][:-1], axis=1)
    return np.kron(row, np.ones((_FONT_SCALE, _FONT_SCALE), dtype=bool))


def _draw_labels(img, cam: _Camera, labels, zbuf, bias) -> None:
    """Texts at their anchors. A label whose anchor is outside the picture or behind the drawn
    surface is left out, so no text sits on a part it does not name."""
    size = img.shape[0]
    placed: list[tuple[int, int, int, int]] = []
    pad = 3
    for text, anchor in labels.items():
        try:
            p = np.asarray(anchor, dtype=float).reshape(-1)[:3]
        except (TypeError, ValueError):
            continue
        if p.shape != (3,) or not np.isfinite(p).all():
            continue
        bitmap = _text_bitmap(text)
        if bitmap.shape[1] == 0:
            continue
        px, py, depth = cam.project(p)
        ax, ay = float(px[0]), float(py[0])
        if not (0 <= ax < size and 0 <= ay < size):
            continue                                  # anchor outside this picture (zoomed view)
        if not _point_seen(zbuf, ax, ay, float(depth[0]), bias):
            continue                                  # anchor behind a nearer face in this view
        bh, bw = bitmap.shape[0] + 2 * pad, bitmap.shape[1] + 2 * pad
        if bw > size or bh > size:
            continue
        steps = [(0, 0), (0, -1), (0, 1), (1, 0), (-1, 0), (1, -1), (-1, -1), (1, 1), (-1, 1),
                 (0, -2), (0, 2), (2, 0), (-2, 0), (1, -2), (-1, -2), (1, 2), (-1, 2)]
        box = None
        for sx, sy in steps:
            x0 = int(round(ax - bw / 2 + sx * (bw + 3)))
            y0 = int(round(ay - bh / 2 + sy * (bh + 3)))
            x0, y0 = min(max(x0, 0), size - bw), min(max(y0, 0), size - bh)
            cand = (x0, y0, x0 + bw, y0 + bh)
            if box is None:
                box = cand                            # fallback: centred on the anchor
            if not any(cand[0] < q[2] and q[0] < cand[2] and cand[1] < q[3] and q[1] < cand[3] for q in placed):
                box = cand
                break
        placed.append(box)
        x0, y0, x1, y1 = box
        if not (x0 <= ax < x1 and y0 <= ay < y1):     # nudged away: a leader back to the anchor
            _draw_lines(img, [(ax, ay, 0.0, (x0 + x1) / 2, (y0 + y1) / 2, 0.0)], _TEXT, 1)
            _fill_rect(img, ax - 2, ay - 2, ax + 3, ay + 3, _TEXT)
        _fill_rect(img, x0, y0, x1, y1, _BOX_EDGE)
        _fill_rect(img, x0 + 1, y0 + 1, x1 - 1, y1 - 1, _WHITE)
        window = img[y0 + pad:y0 + pad + bitmap.shape[0], x0 + pad:x0 + pad + bitmap.shape[1]]
        window[bitmap[:window.shape[0], :window.shape[1]]] = _TEXT


# --- the picture ---------------------------------------------------------------------------

def _rasterise(px, py, depth, wz, F, size):
    """Per pixel: the nearest face (-1 where none), its depth and its world z."""
    fid = np.full((size, size), -1, dtype=np.int64)
    zbuf = np.full((size, size), -np.inf)
    hbuf = np.zeros((size, size))
    for i, (a, b, c) in enumerate(F):
        xs, ys = px[[a, b, c]], py[[a, b, c]]
        if not (np.isfinite(xs).all() and np.isfinite(ys).all()):
            continue
        x0, x1 = int(max(math.floor(xs.min()), 0)), int(min(math.floor(xs.max()) + 1, size))
        y0, y1 = int(max(math.floor(ys.min()), 0)), int(min(math.floor(ys.max()) + 1, size))
        if x0 >= x1 or y0 >= y1:
            continue
        det = (ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (ys[0] - ys[2])
        if abs(det) < 1e-9:
            continue                                  # edge-on or degenerate in this view
        gx, gy = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
        l1 = ((ys[1] - ys[2]) * (gx - xs[2]) + (xs[2] - xs[1]) * (gy - ys[2])) / det
        l2 = ((ys[2] - ys[0]) * (gx - xs[2]) + (xs[0] - xs[2]) * (gy - ys[2])) / det
        l3 = 1 - l1 - l2
        d = l1 * depth[a] + l2 * depth[b] + l3 * depth[c]
        win = zbuf[y0:y1, x0:x1]
        mask = (l1 >= -1e-6) & (l2 >= -1e-6) & (l3 >= -1e-6) & (d > win + 1e-9)
        if not mask.any():
            continue
        win[mask] = d[mask]
        fid[y0:y1, x0:x1][mask] = i
        hbuf[y0:y1, x0:x1][mask] = (l1 * wz[a] + l2 * wz[b] + l3 * wz[c])[mask]
    return fid, zbuf, hbuf


def _edge_faces(F) -> dict[tuple[int, int], list[int]]:
    out = defaultdict(list)
    for i, (a, b, c) in enumerate(F):
        for u, v in ((a, b), (b, c), (c, a)):
            if u != v:
                out[(u, v) if u < v else (v, u)].append(i)
    return out


def _scene(model: SurfaceModel, view: str, size: int, zoom_box=None):
    """Camera, projected vertices and the per-pixel buffers of one view."""
    size = max(int(size), 8)
    V = np.asarray(model.V, dtype=float).reshape(-1, 3)
    F = np.asarray(model.F, dtype=np.int64).reshape(-1, 3)
    cam = _Camera(V, view, size, zoom_box)
    px, py, depth = cam.project(V)
    usable = len(F) > 0 and bool(((F >= 0) & (F < len(V))).all())   # a bad index: draw no surface
    if usable:
        fid, zbuf, hbuf = _rasterise(px, py, depth, V[:, 2], F, size)
    else:
        fid, zbuf = np.full((size, size), -1, dtype=np.int64), np.full((size, size), -np.inf)
        hbuf = np.zeros((size, size))
    return V, F, cam, px, py, depth, fid, zbuf, hbuf, usable


def _region_visibility(model: SurfaceModel, view: str, size: int, faces, edges, vertices) -> float:
    """How much of a region one view shows: pixels of its faces, plus the pixel length of its
    edges and its vertices where no nearer face hides them."""
    V, F, cam, px, py, depth, fid, zbuf, _, _ = _scene(model, view, size)
    marked = np.zeros(len(F) + 1, dtype=bool)
    for f in faces or ():
        if isinstance(f, (int, np.integer)) and 0 <= int(f) < len(F):
            marked[int(f)] = True
    score = float(marked[fid].sum())                   # fid -1 reads the spare False at the end
    bias = 4.0 / cam.scale
    points = [(int(v), int(v), 12) for v in vertices or () if isinstance(v, (int, np.integer))]
    for e in edges or ():
        try:
            points.append((int(e[0]), int(e[1]), 0))
        except (TypeError, ValueError, IndexError):
            continue
    for u, v, weight in points:
        if not (0 <= u < len(V) and 0 <= v < len(V)):
            continue
        if not all(math.isfinite(c) for c in (px[u], py[u], px[v], py[v], depth[u], depth[v])):
            continue
        n = min(int(math.hypot(px[v] - px[u], py[v] - py[u])) + 1, 4 * cam.size)
        for t in (np.arange(n) + 0.5) / n:
            x, y = px[u] + (px[v] - px[u]) * t, py[u] + (py[v] - py[u]) * t
            if 0 <= x < cam.size and 0 <= y < cam.size and \
                    _point_seen(zbuf, x, y, depth[u] + (depth[v] - depth[u]) * t, bias, reach=0):
                score += weight or 1
    return score


def render_region(model: SurfaceModel, path: Path, *, faces: list[int] = (), vertices: list[int] = (),
                  edges: list[tuple[int, int]] = (), labels: dict[str, tuple[float, float, float]] | None = None,
                  view: str = "top", size: int = 448, zoom_box: tuple[float, float, float, float] | None = None,
                  outline: bool = True, polylines=()) -> None:
    """Write an RGB PNG of the model's mesh with one region marked (see the module text).

    `faces` index `model.F`; `vertices` and `edges` are welded vertex ids of the model;
    `labels` maps a text to the 3D point it names. `zoom_box` = (xmin, ymin, xmax, ymax) in
    model x, y crops the top view to that box plus a 25 % margin; oblique views ignore it.
    `outline` draws the edges between two surfaces and the open edges as thin dark lines.
    `polylines` are lists of 3D points that are no vertices of the mesh (the outline of a part
    to cut out), drawn as magenta lines. Ids that the model does not have are ignored."""
    V, F, cam, px, py, depth, fid, zbuf, hbuf, usable = _scene(model, view, size, zoom_box)
    size, n_v, n_f = cam.size, len(V), len(F)
    img = np.empty((size, size, 3))
    img[:] = _WHITE
    seen = fid >= 0

    marked = np.zeros(n_f, dtype=bool)
    for f in faces or ():
        if isinstance(f, (int, np.integer)) and 0 <= int(f) < n_f:
            marked[int(f)] = True

    if seen.any():
        tri = V[F]
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-12)[:, None]
        back = normal @ cam.look > 0                   # the camera sees the inner side
        toward = np.where(back[:, None], -normal, normal)
        light = np.asarray(_LIGHTS[view])
        slope = np.clip(toward @ (light / np.linalg.norm(light)), 0, 1)
        finite = np.isfinite(V[:, 2])
        z_lo, z_hi = float(V[finite, 2].min()), float(V[finite, 2].max())
        height = np.clip((hbuf[seen] - z_lo) / max(z_hi - z_lo, 1e-6), 0, 1)
        gray = 60 + 120 * slope[fid[seen]] + 50 * height
        rgb = np.repeat(gray[:, None], 3, axis=1)
        behind = back[fid[seen]]
        rgb[behind] = np.stack([0.35 * gray + 10, 0.5 * gray + 20, 0.8 * gray + 50], axis=1)[behind]
        tint = marked[fid[seen]]
        rows, cols = np.nonzero(seen)                  # a marked face seen from behind: stripes
        tint &= ~behind | ((rows + cols) // _STRIPE_PX % 2 == 0)
        rgb[tint] = (1 - _REGION_MIX) * rgb[tint] + _REGION_MIX * _REGION
        img[seen] = rgb

    bias = 4.0 / cam.scale

    def segment(u: int, v: int):
        return (px[u], py[u], depth[u], px[v], py[v], depth[v])

    edge_faces = _edge_faces(F) if usable else {}
    if outline and edge_faces:
        surf = list(model.face_surface) if len(model.face_surface) == n_f else [None] * n_f
        lines = [segment(u, v) for (u, v), fs in edge_faces.items()
                 if len(fs) == 1 or len({surf[f] for f in fs}) > 1]
        _draw_lines(img, lines, _OUTLINE, 1, zbuf, bias)
    if marked.any():
        rim = [segment(u, v) for (u, v), fs in edge_faces.items() if sum(marked[f] for f in fs) == 1]
        _draw_lines(img, rim, _REGION_LINE, 2)

    lines = []
    for e in edges or ():
        try:
            u, v = int(e[0]), int(e[1])
        except (TypeError, ValueError, IndexError):
            continue
        if 0 <= u < n_v and 0 <= v < n_v:
            lines.append(segment(u, v))
    for line in polylines or ():
        qx, qy, qd = cam.project(np.asarray(line, dtype=float).reshape(-1, 3))
        lines += [(qx[i], qy[i], qd[i], qx[i + 1], qy[i + 1], qd[i + 1]) for i in range(len(qx) - 1)]
    _draw_lines(img, lines, _MAGENTA, 3)

    for v in vertices or ():
        if isinstance(v, (int, np.integer)) and 0 <= int(v) < n_v and math.isfinite(px[v]) and math.isfinite(py[v]):
            x, y = math.floor(px[v]), math.floor(py[v])
            if -8 < x < size + 8 and -8 < y < size + 8:
                _fill_rect(img, x - 4, y - 4, x + 5, y + 5, (90.0, 0.0, 90.0))
                _fill_rect(img, x - 3, y - 3, x + 4, y + 4, _MAGENTA)

    if labels:
        _draw_labels(img, cam, labels, zbuf, bias)
    if path is not None:
        write_rgb_png(img, Path(path))
    return img


def tiles_png(tiles: list, path: Path, gap: int = 6) -> bool:
    """Images of one size side by side, white gaps between, as one PNG."""
    if not tiles:
        return False
    h, w = tiles[0].shape[:2]
    out = np.full((h, len(tiles) * w + (len(tiles) - 1) * gap, 3), 255.0)
    for i, t in enumerate(tiles):
        out[:, i * (w + gap):i * (w + gap) + w] = t
    write_rgb_png(out, Path(path))
    return True


def region_images(model: SurfaceModel, out_prefix: Path, *, faces=(), vertices=(), edges=(), labels=None,
                  bbox: tuple[float, float, float, float] | None = None, size: int = 448,
                  polylines=()) -> list[tuple[str, str]]:
    """Write `<prefix>_top.png`, `<prefix>_zoom.png` and `<prefix>_oblique.png` for one region
    and return [(caption, path), ...] in that order. The zoom is written only when `bbox` =
    (xmin, ymin, xmax, ymax) is given and is smaller than 60 % of the building extent."""
    prefix = str(out_prefix)
    faces, vertices, edges = list(faces or ()), list(vertices or ()), list(edges or ())
    polylines = list(polylines or ())
    marks = dict(faces=faces, vertices=vertices, edges=edges, labels=labels, size=size, polylines=polylines)
    legend = "the region is marked in red (red and blue stripes where it is seen from behind)" if faces \
        else "the region is marked"
    if edges:
        legend += ", magenta lines are its edges"
    if polylines:
        legend += ", the magenta outline is the part the DSM shows"
    if vertices:
        legend += ", magenta squares are its vertices"
    out = []

    top = prefix + "_top.png"
    render_region(model, Path(top), view="top", **marks)
    out.append((f"Top-down view of the current mesh, north up; {legend}:", top))

    if bbox is not None and _zoom_is_useful(model, bbox):
        zoom = prefix + "_zoom.png"
        render_region(model, Path(zoom), view="top", zoom_box=bbox, **marks)
        out.append(("Zoom on the region (top-down, north up):", zoom))

    view, side = "oblique", "south-west"
    if faces or edges or vertices:                     # the side that shows more of the region
        sw = _region_visibility(model, "oblique", size, faces, edges, vertices)
        ne = _region_visibility(model, "oblique_ne", size, faces, edges, vertices)
        if ne > 1.5 * sw + 20:
            view, side = "oblique_ne", "north-east"
    oblique = prefix + "_oblique.png"
    render_region(model, Path(oblique), view=view, **marks)
    out.append((f"Oblique view from the {side}; {legend}, faces seen from behind are bluish:", oblique))
    return out


def _zoom_is_useful(model: SurfaceModel, bbox, share: float = 0.6) -> bool:
    V = np.asarray(model.V, dtype=float).reshape(-1, 3)
    try:
        x0, y0, x1, y1 = (float(c) for c in bbox)
    except (TypeError, ValueError):
        return False
    ok = np.isfinite(V).all(axis=1) if len(V) else np.zeros(0, dtype=bool)
    if not ok.any() or not all(math.isfinite(c) for c in (x0, y0, x1, y1)):
        return False
    extent = float((V[ok, :2].max(axis=0) - V[ok, :2].min(axis=0)).max())
    return max(abs(x1 - x0), abs(y1 - y0)) < share * extent


def _window_lines(lines, cx: float, cy: float, half: float, size: int) -> list:
    out = []
    for line in lines or ():
        q = np.asarray(line, dtype=float).reshape(-1, 2)
        u, v = (q[:, 0] - (cx - half)) / (2 * half) * size, ((cy + half) - q[:, 1]) / (2 * half) * size
        out += [(u[i], v[i], 0.0, u[i + 1], v[i + 1], 0.0) for i in range(len(q) - 1)]
    return out


def _rings(footprint) -> list:
    """Outer and inner rings of a shapely polygon (or of several) as lists of x, y."""
    parts = getattr(footprint, "geoms", [footprint])
    return [np.asarray(r.coords)[:, :2] for g in parts for r in (g.exterior, *g.interiors)]


def dsm_closeup(z: np.ndarray, x0: float, y0: float, cell: float, bbox, path: Path, polylines=(),
                size: int = 448, margin_m: float = 2.0, footprint=None) -> tuple[float, float] | None:
    """Write a grey picture of DSM heights around `bbox` = (xmin, ymin, xmax, ymax), north up,
    lighter = higher, stretched over the heights in and within 1 m of the box; `polylines` (lists of x, y) in
    magenta. `z` has row 0 = south, `x0`, `y0` its south-west corner. With `footprint` (a
    shapely polygon) the stretch uses only heights inside the building, what lies outside it is
    tinted blue and its outline is cyan. Returns the darkest and the lightest height, or None
    when the window holds no DSM."""
    xa, ya, xb, yb = (float(c) for c in bbox)
    half = max(xb - xa, yb - ya) / 2 + margin_m
    cx, cy = (xa + xb) / 2, (ya + yb) / 2
    px = (np.arange(size) + 0.5) / size * 2 * half          # metres from the window's west / north edge
    cols = np.floor((cx - half + px - x0) / cell).astype(int)
    rows = np.floor((cy + half - px - y0) / cell).astype(int)
    ok = ((rows >= 0) & (rows < z.shape[0]))[:, None] & ((cols >= 0) & (cols < z.shape[1]))[None, :]
    h = np.where(ok, z[np.clip(rows, 0, z.shape[0] - 1)][:, np.clip(cols, 0, z.shape[1] - 1)], np.nan)
    if not np.isfinite(h).any():
        return None
    # the grey scale spans the heights in and just around the box, not the ground beside the building
    near = ((np.abs(cx - half + px - cx) <= (xb - xa) / 2 + 1.0)[None, :]
            & (np.abs(cy + half - px - cy) <= (yb - ya) / 2 + 1.0)[:, None] & np.isfinite(h))
    outside = None
    if footprint is not None:
        import shapely
        wx, wy = np.meshgrid(cx - half + px, cy + half - px)
        outside = ~shapely.contains_xy(footprint, wx, wy)
        if (near & ~outside).any():
            near &= ~outside
    lo, hi = (float(v) for v in np.nanpercentile(h[near] if near.any() else h, [2, 98]))
    lo, hi = lo - 0.3, hi + 0.3
    grey = 40 + 200 * np.clip((np.nan_to_num(h, nan=lo) - lo) / max(hi - lo, 0.05), 0, 1)
    img = np.repeat(grey[:, :, None], 3, axis=2)
    if outside is not None:
        img[outside] = 0.45 * img[outside] + 0.55 * _OUTSIDE
        _draw_lines(img, _window_lines(_rings(footprint), cx, cy, half, size), _CYAN, 2)
    img[~np.isfinite(h)] = _WHITE
    _draw_lines(img, _window_lines(polylines, cx, cy, half, size), _MAGENTA, 2)
    write_rgb_png(img, Path(path))
    return lo, hi


def image_closeup(image_path: Path, frame, bbox, path: Path, polylines=(), size: int = 448,
                  margin_m: float = 2.0, footprint=None) -> bool:
    """Write the part of a north-up picture around `bbox` = (xmin, ymin, xmax, ymax), enlarged,
    with `polylines` (lists of x, y) in magenta and the outline of `footprint` (a shapely
    polygon) in cyan. `frame` = (x of the picture's west edge, y of its north edge, metres per
    pixel). False when the window lies off the picture."""
    from PIL import Image
    x_west, y_north, mpp = (float(v) for v in frame)
    xa, ya, xb, yb = (float(c) for c in bbox)
    half = max(xb - xa, yb - ya) / 2 + margin_m
    cx, cy = (xa + xb) / 2, (ya + yb) / 2
    src = Image.open(image_path).convert("RGB")
    box = ((cx - half - x_west) / mpp, (y_north - cy - half) / mpp, (cx + half - x_west) / mpp, (y_north - cy + half) / mpp)
    if box[2] <= 0 or box[3] <= 0 or box[0] >= src.width or box[1] >= src.height:
        return False
    img = np.asarray(src.crop(tuple(int(round(v)) for v in box)).resize((size, size), Image.BICUBIC), dtype=float)
    if footprint is not None:
        _draw_lines(img, _window_lines(_rings(footprint), cx, cy, half, size), _CYAN, 2)
    _draw_lines(img, _window_lines(polylines, cx, cy, half, size), _MAGENTA, 2)
    write_rgb_png(img, Path(path))
    return True


# a fixed order of distinct hues for the faces of the nadir view (lightened by the shading)
_FACE_COLOURS = [(66, 133, 244), (234, 67, 53), (251, 188, 5), (52, 168, 83), (171, 71, 188), (0, 172, 193),
                 (255, 112, 67), (158, 157, 36), (92, 107, 192), (240, 98, 146), (121, 85, 72), (0, 137, 123)]


def nadir_view(cells, bbox, path: Path, size: int = 448, margin_m: float = 2.0, footprint=None,
               labels: dict | None = None, contours_m: float | None = None, colours: dict | None = None) -> bool:
    """Write a view of the mesh roof straight from above, in the same window as `image_closeup`
    and `dsm_closeup`: each roof face (`cells`: [(name, shapely polygon, plane a, b, c)]) in its own
    colour, shaded by its slope with the light from the north-west, borders between faces dark,
    the building outline cyan, `labels` (text -> x, y) at their points. With `contours_m`, lines of
    equal roof height every that many metres, white, inside each face: a level face has none, a
    pitched face has parallel ones across its slope, closer the steeper. `colours` (name -> number) sets a
    face's colour instead of its place in the list. False when nothing is seen."""
    import shapely
    xa, ya, xb, yb = (float(c) for c in bbox)
    half = max(xb - xa, yb - ya) / 2 + margin_m
    cx, cy = (xa + xb) / 2, (ya + yb) / 2
    px = (np.arange(size) + 0.5) / size * 2 * half
    WX, WY = np.meshgrid(cx - half + px, cy + half - px)
    img = np.empty((size, size, 3))
    img[:] = _WHITE
    names = []
    for name, _, _ in [(c[0], c[1], c[2]) for c in cells]:
        if name not in names:
            names.append(name)
    light = np.array([-1.0, 1.0, 1.5])
    light /= np.linalg.norm(light)
    seen = False
    lines = []
    for name, poly, plane in cells:
        m = shapely.contains_xy(poly, WX, WY)
        if not m.any():
            continue
        seen = True
        a, b, _ = plane
        n = np.array([-a, -b, 1.0])
        n /= np.linalg.norm(n)
        shade = 0.55 + 0.45 * float(np.clip(n @ light, 0, 1))
        col = np.array(_FACE_COLOURS[(colours[name] if colours and name in colours else names.index(name)) % len(_FACE_COLOURS)], float)
        img[m] = np.clip(col * shade + (1 - shade) * 40, 0, 255)
        if contours_m and math.hypot(a, b) > 1e-3:
            band = np.floor((a * WX + b * WY + plane[2]) / contours_m)
            edge = np.zeros_like(m)
            edge[:, 1:] |= band[:, 1:] != band[:, :-1]
            edge[1:, :] |= band[1:, :] != band[:-1, :]
            img[m & edge] = _WHITE
        lines += [np.asarray(r.coords)[:, :2] for g in getattr(poly, "geoms", [poly]) for r in (g.exterior, *g.interiors)]
    if not seen:
        return False
    _draw_lines(img, _window_lines(lines, cx, cy, half, size), _OUTLINE, 1)
    if footprint is not None:
        _draw_lines(img, _window_lines(_rings(footprint), cx, cy, half, size), _CYAN, 2)
    for text, (x, y) in (labels or {}).items():
        bitmap = _text_bitmap(text)
        u, v = (x - (cx - half)) / (2 * half) * size, ((cy + half) - y) / (2 * half) * size
        bh, bw = bitmap.shape[0] + 4, bitmap.shape[1] + 4
        x0, y0 = int(min(max(u - bw / 2, 0), size - bw)), int(min(max(v - bh / 2, 0), size - bh))
        _fill_rect(img, x0, y0, x0 + bw, y0 + bh, _BOX_EDGE)
        _fill_rect(img, x0 + 1, y0 + 1, x0 + bw - 1, y0 + bh - 1, _WHITE)
        win = img[y0 + 2:y0 + 2 + bitmap.shape[0], x0 + 2:x0 + 2 + bitmap.shape[1]]
        win[bitmap[:win.shape[0], :win.shape[1]]] = _TEXT
    write_rgb_png(img, Path(path))
    return True
