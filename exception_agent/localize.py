"""Defect localizer: from a failing regime to concrete regions of the mesh.

A sub-score says what is wrong; a region says where. Each regime has its own localizer. It
reads the surface model and the inputs (footprint, DSM), never the reference mesh, and
returns regions, worst first. The loop hands the LLM one region per step.

A region lists the parts the LLM may name (`targets`), the faces it covers, the local
actions that exist for its kind, and its measurements as text. The localizer measures and
describes; it does not choose a fix, and a region may be no defect at all (a real roof step,
a courtyard), which is the LLM's call.

`key` identifies a region across steps (kind + rounded position), so a dismissed region is
not raised again and a region whose fix was rolled back comes back with its earlier tries.
"""
import math
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .config import GateThresholds
from .fit import FitParams, dsm_residuals, fit_position, outline_parts
from .surfaces import SurfaceModel, _sid_key, touched_surfaces

CRACK_M = 0.10            # a hole narrower than this (mean width) is reported as a crack
WALL_LEAN_LIMIT = 0.025   # BMQI's limit: tangent of the lean q_semantic leaves uncharged
SLIVER_RATIO = 1e-3       # BMQI's limit: shortest / longest edge of a sliver face
MIN_ROOF_SAMPLES = 6
COPLANAR_DEG = 15.0       # neighbouring surfaces closer than this are listed for the face budget


@dataclass
class Region:
    key: str
    regime: str
    kind: str
    severity: float                 # comparable within one regime; larger is worse
    title: str
    lines: list[str]                # measurements, LLM-readable
    targets: list[str]              # ids the LLM may name in target / surface / surfaces
    actions: list[str]              # local actions that exist for this kind
    faces: list[int] = field(default_factory=list)
    edges: list[tuple[int, int]] = field(default_factory=list)
    vertices: list[int] = field(default_factory=list)
    labels: dict = field(default_factory=dict)       # text -> (x, y, z) anchor for the pictures
    bbox: tuple | None = None                        # (xmin, ymin, xmax, ymax)
    similar: list[str] = field(default_factory=list)  # same kind elsewhere: allowed in params.also
    shape: object = None                             # position and surfaces regions: the area as a polygon (not logged)
    polylines: list = field(default_factory=list)    # 3D lines for the pictures that are no mesh edges (not logged)
    data: dict = field(default_factory=dict)         # what the region's actions need (not logged)

    def to_dict(self) -> dict:
        return {"key": self.key, "regime": self.regime, "kind": self.kind, "severity": round(self.severity, 4),
                "title": self.title, "targets": self.targets, "actions": self.actions,
                "faces": self.faces[:40], "similar": self.similar}


def _key(kind: str, p) -> str:
    return f"{kind}@{round(float(p[0]) * 2) / 2:.1f},{round(float(p[1]) * 2) / 2:.1f},{round(float(p[2]) * 2) / 2:.1f}"


def _bbox(points: np.ndarray) -> tuple:
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    lo, hi = points[:, :2].min(axis=0), points[:, :2].max(axis=0)
    return (float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]))


def _ring_edges(vertices: list[int], closed: bool) -> list[tuple[int, int]]:
    edges = [(vertices[i], vertices[i + 1]) for i in range(len(vertices) - 1)]
    return edges + ([(vertices[-1], vertices[0])] if closed and len(vertices) > 2 else [])


def _surface_labels(model: SurfaceModel, sids) -> dict:
    return {sid: model.surfaces[sid].centroid for sid in sids if sid in model.surfaces}


def _describe(model: SurfaceModel, sids) -> list[str]:
    return ["  " + model.describe_surface(sid) for sid in sids if sid in model.surfaces]


# --- topology -------------------------------------------------------------------------------

def _same_way(F, reversed_faces=()) -> int:
    """Edges that two or more faces run along in the same direction (what the gate's manifold
    check calls inconsistent orientation), counted with `reversed_faces` wound the other way."""
    turn = set(int(f) for f in reversed_faces)
    seen = defaultdict(int)
    for f, (a, b, c) in enumerate(np.asarray(F).tolist()):
        if len({a, b, c}) < 3:
            continue
        if f in turn:
            b, c = c, b
        for e in ((a, b), (b, c), (c, a)):
            seen[e] += 1
    return sum(1 for n in seen.values() if n > 1)


def localize_topology(model: SurfaceModel, building: dict, th: GateThresholds, fit: FitParams) -> list[Region]:
    out = []
    g = model.ground_z
    closed = [h for h in model.holes.values() if h.closed]
    cracks = [h.id for h in closed if h.width < CRACK_M]
    wide = [h.id for h in closed if h.width >= CRACK_M]
    for h in model.holes.values():
        pts = model.V[h.vertices]
        if not h.closed:
            out.append(Region(
                key=_key("open_run", h.centroid), regime="topology", kind="open_run",
                severity=0.05 * h.perimeter,
                title=f"{h.id}: a run of {len(h.vertices) - 1} open edges that does not close into a loop",
                lines=[model.describe_hole(h.id),
                       "It ends at an edge that more than two faces use, so it cannot be patched as a hole.",
                       f"Faces along it: {h.faces}"] + _describe(model, h.surfaces),
                targets=[h.id] + h.surfaces, actions=["remove_faces", "clean"], faces=h.faces,
                edges=_ring_edges(h.vertices, False), vertices=h.vertices,
                labels={h.id: h.centroid, **_surface_labels(model, h.surfaces)}, bbox=_bbox(pts)))
            continue
        crack = h.width < CRACK_M
        kind = "crack" if crack else "hole"
        others = [x for x in (cracks if crack else wide) if x != h.id]
        lengths = np.linalg.norm(pts - np.roll(pts, -1, axis=0), axis=1)
        zs = pts[:, 2] - g
        lines = [model.describe_hole(h.id),
                 f"Loop corners (x, y, z above ground): " + "; ".join(
                     f"({p[0]:.2f}, {p[1]:.2f}, {p[2] - g:.2f})" for p in pts[:12]) + (" ..." if len(pts) > 12 else ""),
                 f"Edge lengths {lengths.min():.2f}-{lengths.max():.2f} m; z {zs.min():.2f}-{zs.max():.2f} m.",
                 "Surfaces around it:"] + _describe(model, h.surfaces)
        if others:
            lines.append(f"{len(others)} other {kind}s of the same kind in this mesh: {', '.join(others[:20])}"
                         + (" ..." if len(others) > 20 else ""))
        out.append(Region(
            key=_key(kind, h.centroid), regime="topology", kind=kind, severity=h.area + 0.05 * h.perimeter,
            title=(f"{h.id}: a crack {h.perimeter / 2:.1f} m long, mean width {h.width:.3f} m" if crack else
                   f"{h.id}: a hole of {h.area:.2f} m2 with {len(h.vertices)} edges"),
            lines=lines, targets=[h.id] + h.surfaces, actions=["close_hole", "remove_faces"], faces=h.faces,
            edges=_ring_edges(h.vertices, True), vertices=h.vertices,
            labels={h.id: h.centroid, **_surface_labels(model, h.surfaces)}, bbox=_bbox(pts), similar=others))

    # edges used by more than two faces, grouped where they share a vertex
    if model.nonmanifold_edges:
        parent = {}

        def find(i):
            while parent.setdefault(i, i) != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for u, v, _ in model.nonmanifold_edges:
            parent[find(u)] = find(v)
        groups = defaultdict(list)
        for u, v, fs in model.nonmanifold_edges:
            groups[find(u)].append((u, v, fs))
        open_edge_faces = {f for h in model.holes.values() for f in h.faces}
        for items in groups.values():
            faces = sorted({f for _, _, fs in items for f in fs})
            verts = sorted({x for u, v, _ in items for x in (u, v)})
            length = sum(float(np.linalg.norm(model.V[u] - model.V[v])) for u, v, _ in items)
            sids = touched_surfaces(model, faces)
            face_lines = []
            for f in faces[:24]:
                c = model.V[model.F[f]].mean(axis=0)
                face_lines.append(f"  face {f}: on {model.face_surface[f]}, {model.face_area[f]:.2f} m2, centre "
                                  f"({c[0]:.1f}, {c[1]:.1f}, z {c[2] - g:.1f})"
                                  + (", has an open edge" if f in open_edge_faces else ""))
            centre = model.V[verts].mean(axis=0)
            out.append(Region(
                key=_key("overshared", centre), regime="topology", kind="overshared_edges", severity=length,
                title=f"{len(items)} edges ({length:.1f} m) that more than two faces use",
                lines=[f"An edge of a closed solid has exactly two faces. Here {len(items)} edges have "
                       f"{min(len(fs) for _, _, fs in items)}-{max(len(fs) for _, _, fs in items)}: an inner face, "
                       "a face stored twice, a fin, or two parts stuck together.",
                       "Faces on these edges:"] + face_lines + ["Surfaces involved:"] + _describe(model, sids),
                targets=sids, actions=["remove_faces", "clean"], faces=faces,
                edges=[(u, v) for u, v, _ in items], vertices=verts,
                labels=_surface_labels(model, sids[:8]), bbox=_bbox(model.V[verts])))

    same_way = _same_way(model.F)
    for s in model.surfaces.values():
        if s.inverted_faces and _same_way(model.F, s.inverted_faces) > same_way:
            # Their normals point against the surface's, but along their edges they are wound like
            # their neighbours (a face folded over): reversing them would break the winding.
            continue
        if not s.inverted_faces:
            mended = same_way - _same_way(model.F, s.faces)
            if mended > 0:
                pts = model.V[model.F[s.faces]].reshape(-1, 3)
                out.append(Region(
                    key=_key("against", pts.mean(axis=0)), regime="topology", kind="wound_against_neighbours",
                    severity=s.area,
                    title=f"{s.id}: all its {len(s.faces)} faces are wound against the surfaces around it",
                    lines=[model.describe_surface(s.id),
                           f"Two faces that share an edge must run along it in opposite directions. On {same_way} "
                           f"edges of this mesh two faces run the same way; reversing {s.id} mends {mended} of them.",
                           "Surfaces around it:"] + _describe(model, s.neighbors[:8]),
                    targets=[s.id], actions=["flip_faces"], faces=s.faces,
                    labels={s.id: s.centroid}, bbox=_bbox(pts)))
            continue
        if s.inverted_faces:
            pts = model.V[model.F[s.inverted_faces]].reshape(-1, 3)
            area = float(model.face_area[s.inverted_faces].sum())
            out.append(Region(
                key=_key("inverted", pts.mean(axis=0)), regime="topology", kind="inverted_faces", severity=area,
                title=f"{s.id}: {len(s.inverted_faces)} of {len(s.faces)} faces are wound against the rest of the surface",
                lines=[model.describe_surface(s.id), f"Faces wound the other way: {s.inverted_faces} ({area:.2f} m2)."],
                targets=[s.id], actions=["flip_faces", "remove_faces"], faces=s.inverted_faces,
                labels={s.id: s.centroid}, bbox=_bbox(pts)))
    for c in model.components.values():
        pts = model.V[model.F[c.faces]].reshape(-1, 3)
        box = (f"x {c.bbox[0]:.1f} to {c.bbox[3]:.1f}, y {c.bbox[1]:.1f} to {c.bbox[4]:.1f}, "
               f"z {c.bbox[2] - g:.1f} to {c.bbox[5] - g:.1f}")
        if c.closed and c.volume < 0:
            out.append(Region(
                key=_key("inside_out", pts.mean(axis=0)), regime="topology", kind="inside_out_part", severity=c.area,
                title=f"{c.id}: a closed part whose faces all point inward",
                lines=[f"{c.id}: {len(c.faces)} faces, {c.area:.1f} m2, {box}; signed volume {c.volume:.1f} m3."],
                targets=[c.id], actions=["flip_faces"], faces=c.faces, labels={c.id: tuple(pts.mean(axis=0))},
                bbox=_bbox(pts)))
        if c.id != "C1":
            out.append(Region(
                key=_key("part", pts.mean(axis=0)), regime="topology", kind="separate_part", severity=c.area,
                title=f"{c.id}: {len(c.faces)} faces not connected to the main body",
                lines=[f"{c.id}: {len(c.faces)} faces, {c.area:.1f} m2, {box}; "
                       + ("a closed solid of its own" if c.closed else "not closed") + ".",
                       "A second part may overlap the main body (surfaces passing through each other) or be a stray piece."],
                targets=[c.id], actions=["remove_part"], faces=c.faces, labels={c.id: tuple(pts.mean(axis=0))},
                bbox=_bbox(pts)))
    if model.degenerate_faces:
        pts = model.V[model.F[model.degenerate_faces]].reshape(-1, 3)
        out.append(Region(
            key="degenerate", regime="topology", kind="degenerate_faces", severity=0.01 * len(model.degenerate_faces),
            title=f"{len(model.degenerate_faces)} faces with no area",
            lines=[f"Faces {model.degenerate_faces[:30]} have two equal corners or three corners on one line."],
            targets=[], actions=["clean"], faces=model.degenerate_faces, bbox=_bbox(pts)))
    return sorted(out, key=lambda r: -r.severity)


# --- position -------------------------------------------------------------------------------

def _footprint_edges_near(building: dict, part, reach: float) -> list[str]:
    fp = building["footprint"]
    import shapely
    lines = []
    for k in range(len(fp)):
        a, b = fp[k], fp[(k + 1) % len(fp)]
        d = shapely.LineString([a, b]).distance(part)
        if d <= reach:
            lines.append(f"  footprint edge {k}: ({a[0]:.2f}, {a[1]:.2f}) to ({b[0]:.2f}, {b[1]:.2f}), "
                         f"{math.dist(a, b):.1f} m long")
    return lines[:10]


def _walls_near(model: SurfaceModel, part, reach: float) -> list[tuple[float, str]]:
    import shapely
    found = []
    for w in model.walls():
        xy = model.V[w.vertices][:, :2]
        d = shapely.MultiPoint(xy).convex_hull.distance(part)
        if d <= reach:
            found.append((float(d), w.id))
    return sorted(found)[:6]


def _snap_pairs(model: SurfaceModel, building: dict, wall_ids: list[str], part, reach: float) -> list[str]:
    """Wall and footprint edge pairs snap_wall accepts at this area: the edge runs within 45
    degrees of the wall. The move is the distance from the wall's centre to the edge's line."""
    import shapely
    fp = building["footprint"]
    lines = []
    for wid in wall_ids:
        w = model.surfaces[wid]
        n = np.asarray(w.normal, dtype=float)[:2]
        if np.linalg.norm(n) < 1e-9:
            continue
        n = n / np.linalg.norm(n)
        for k in range(len(fp)):
            a, b = np.asarray(fp[k], dtype=float)[:2], np.asarray(fp[(k + 1) % len(fp)], dtype=float)[:2]
            length = float(np.linalg.norm(b - a))
            if length < 1e-6 or shapely.LineString([a, b]).distance(part) > reach:
                continue
            en = np.array([b[1] - a[1], a[0] - b[0]]) / length
            turn = math.degrees(math.acos(min(1.0, abs(float(en @ n)))))
            if turn > 45.0:
                continue
            move = abs(float(en @ (np.asarray(w.centroid, dtype=float)[:2] - a)))
            lines.append((move, f"  {wid} -> footprint edge {k}: {turn:.0f} deg apart, the wall would move {move:.2f} m"))
    return [text for _, text in sorted(lines)[:8]]


def localize_position(model: SurfaceModel, building: dict, th: GateThresholds, fit: FitParams) -> list[Region]:
    import shapely
    plan, fp, missing, outside = outline_parts(model.mesh, building, fit)
    out = []
    g = model.ground_z
    # q_fitP is the lower of two terms. Where the boundary term holds it, only the farthest
    # piece moves the score, so that piece comes first; where the area term does, the largest.
    _, pos = fit_position(model.mesh, building, fit)
    by_distance = pos.get("q_boundary", 1.0) <= pos.get("q_area", 1.0)
    centroids = model.V[model.F].mean(axis=1) if len(model.F) else np.zeros((0, 3))
    for kind, parts, other in (("uncovered_footprint", missing, plan), ("outside_footprint", outside, fp)):
        for part in parts:
            x0, y0, x1, y1 = part.bounds
            reach = max(0.5, 0.25 * math.sqrt(part.area))
            walls = _walls_near(model, part, reach)
            wall_ids = [w for _, w in walls]
            far = float(shapely.distance(shapely.points(shapely.get_coordinates(
                shapely.segmentize(part.boundary, 0.25))), other.boundary).max()) if not other.is_empty else 0.0
            c = part.representative_point()
            faces = []
            if kind == "outside_footprint":
                inside = shapely.contains_xy(part.buffer(1e-6), centroids[:, 0], centroids[:, 1])
                faces = [int(i) for i in np.flatnonzero(inside)]
            what = ("The footprint reaches here but no face of the mesh covers it" if kind == "uncovered_footprint"
                    else "The mesh covers this area but it lies outside the footprint")
            holds = by_distance and far >= pos.get("boundary_m", 0.0) - 0.01
            lines = [f"{what}: {part.area:.1f} m2, x {x0:.1f} to {x1:.1f}, y {y0:.1f} to {y1:.1f}; "
                     f"up to {far:.2f} m from the {'mesh outline' if kind == 'uncovered_footprint' else 'footprint'}."
                     + (" This is the farthest piece: q_fitP does not rise until it is brought in." if holds else ""),
                     "Footprint edges at this area (index k for snap_wall):"] + _footprint_edges_near(building, part, reach)
            lines += ["Walls of the mesh at this area:"] + (_describe(model, wall_ids) or ["  none within reach"])
            pairs = _snap_pairs(model, building, wall_ids, part, reach)
            lines += (["snap_wall takes only these pairs here (a wall and a footprint edge that run the same way), "
                       "nearest first:"] + pairs if pairs else
                      ["No wall here runs along a footprint edge of this area: snap_wall has no pair to take."])
            targets = list(wall_ids)
            actions = ["clip_to_footprint" if kind == "outside_footprint" else "extend_to_footprint"]
            actions += ["snap_wall"] if pairs else []
            if faces:
                comps = sorted({c2.id for c2 in model.components.values() if c2.id != "C1" and set(c2.faces) <= set(faces)})
                lines.append(f"Faces whose centre lies in this area: {faces[:40]}")
                targets += comps
                actions += ["remove_faces"] + (["remove_part"] if comps else [])
            z = float(model.V[:, 2].max()) if len(model.V) else g
            out.append(Region(
                key=_key(kind, (c.x, c.y, 0.0)), regime="position", kind=kind, severity=far * (1.0 + 1e-3 * part.area) if by_distance else part.area * (1.0 + far),
                title=f"{part.area:.1f} m2 {'of the footprint not covered by the mesh' if kind == 'uncovered_footprint' else 'of the mesh outside the footprint'}",
                lines=lines, targets=targets, actions=actions, faces=faces,
                labels={**_surface_labels(model, wall_ids[:4]), "AREA": (c.x, c.y, z)}, bbox=(x0, y0, x1, y1),
                shape=part))
    return sorted(out, key=lambda r: -r.severity)


# --- geometry -------------------------------------------------------------------------------

MIN_ERROR_SHARE = 0.05    # a roof surface with less than this share of the roof's height error is not a region
MIN_ROOF_ERROR_M = 0.3    # nor is one whose mean error is below this (DSM noise)
ONE_PLANE_RMS_M = 0.5     # samples that leave more than this around their best plane are not one plane


def roof_fit_table(model: SurfaceModel, building: dict, fit: FitParams) -> dict[str, dict]:
    """Per roof surface: DSM residual statistics over the samples whose top face it carries."""
    res = dsm_residuals(model.mesh, building)
    if res is None:
        return {}
    table = {}
    face_sid = np.array([model.face_surface[f] if f >= 0 else None for f in res["face"]], dtype=object)
    for s in model.roofs():
        pick = res["covered"] & (face_sid == s.id)
        n = int(pick.sum())
        if not n:
            continue
        diff = res["diff"][pick]
        excess = np.maximum(np.abs(diff) - fit.dsm_tolerance_m, 0.0)   # "excess_sq" below: the summed height error
        row = {"n": n, "mean": float(diff.mean()), "rmse": float(np.sqrt((diff ** 2).mean())),
               "mean_abs": float(np.abs(diff).mean()), "excess_sq": float(excess.sum()), "low": float(np.percentile(diff, 10)),
               "high": float(np.percentile(diff, 90)), "best_rms": None}
        if n >= MIN_ROOF_SAMPLES:
            xy, z = res["xy"][pick], res["dsm"][pick]
            A = np.c_[xy - xy.mean(axis=0), np.ones(n)]
            coef, *_ = np.linalg.lstsq(A, z, rcond=None)
            row["best_rms"] = float(np.sqrt(((A @ coef - z) ** 2).mean()))
            row["best_pitch"] = math.degrees(math.atan(math.hypot(coef[0], coef[1])))
            row["dsm_mean"] = float(z.mean()) - model.ground_z
        table[s.id] = row
    return table


def localize_geometry(model: SurfaceModel, building: dict, th: GateThresholds, fit: FitParams) -> list[Region]:
    table = roof_fit_table(model, building, fit)
    total = sum(r["excess_sq"] for r in table.values())
    out = []
    for sid, r in table.items():
        if r["excess_sq"] <= 0 or r["n"] < 3 or r["excess_sq"] < MIN_ERROR_SHARE * total or r["mean_abs"] < MIN_ROOF_ERROR_M:
            continue      # a surface that carries little of the roof's height error is no region
        s = model.surfaces[sid]
        side = "above" if r["mean"] > 0 else "below"
        lines = [model.describe_surface(sid),
                 f"{r['n']} DSM samples under it: the surface is on average {abs(r['mean']):.2f} m {side} the DSM "
                 f"(mean error {r['mean_abs']:.2f} m, RMSE {r['rmse']:.2f} m; the middle 80 % of differences run from {r['low']:+.2f} to {r['high']:+.2f} m). "
                 f"It carries {100 * r['excess_sq'] / total:.0f} % of the height error of the whole roof."]
        if r["best_rms"] is not None:
            lines.append(f"The best single plane through those samples has pitch {r['best_pitch']:.0f} deg, mean height "
                         f"{r['dsm_mean']:.2f} m, and leaves {r['best_rms']:.2f} m RMS"
                         + (": one plane does not explain them (two slopes or two levels under one surface, or roof equipment)."
                            if r["best_rms"] > max(fit.dsm_tolerance_m, ONE_PLANE_RMS_M) else "."))
        feats = [f for f in model.features.values()
                 if sid in f.surfaces and f.kind in ("ridge", "hip", "valley", "eave", "step_base")]
        feats.sort(key=lambda f: -f.length)
        if feats:
            lines.append("Its edges:")
            lines += ["  " + model.describe_feature(f.id) for f in feats[:8]]
        near = [n for n in s.neighbors if n in table and n != sid][:4]
        if near:
            lines.append("Neighbouring roof surfaces (DSM difference mean / RMSE): " + "; ".join(
                f"{n} {table[n]['mean']:+.2f} / {table[n]['rmse']:.2f} m" for n in near))
        pts = model.V[s.vertices]
        out.append(Region(
            key=_key("roof_fit", s.centroid), regime="geometry", kind="roof_off_dsm", severity=r["excess_sq"],
            title=f"{sid}: roof surface {abs(r['mean']):.1f} m {side} the DSM on average (RMSE {r['rmse']:.1f} m)",
            lines=lines, targets=[sid] + [f.id for f in feats[:8]] + [n for n in s.neighbors if n.startswith("R")],
            actions=["refit_plane", "set_plane", "set_edge_height", "merge_surfaces"], faces=s.faces,
            edges=[e for f in feats[:8] for e in _ring_edges(f.vertices, f.closed)],
            labels={sid: s.centroid, **{f.id: tuple(model.V[f.vertices].mean(axis=0)) for f in feats[:4]}},
            bbox=_bbox(pts)))
    return sorted(out, key=lambda r: -r.severity)


# --- walls, regularity, face budget -----------------------------------------------------------

def localize_walls(model: SurfaceModel, building: dict, th: GateThresholds, fit: FitParams) -> list[Region]:
    out = []
    for w in model.walls():
        n = np.asarray(w.normal)
        tilt = abs(n[2]) / max(math.hypot(n[0], n[1]), 1e-12)
        if tilt <= WALL_LEAN_LIMIT:
            continue
        share = 1.0 - WALL_LEAN_LIMIT / tilt
        height = w.z_max - w.z_min
        out.append(Region(
            key=_key("lean", w.centroid), regime="walls", kind="leaning_wall", severity=w.area * share,
            title=f"{w.id}: wall leaning {math.degrees(math.atan(tilt)):.1f} deg from the vertical",
            lines=[model.describe_surface(w.id),
                   f"Over its {height:.1f} m height the top is {tilt * height:.2f} m off the foot; a lean up to "
                   f"{math.degrees(math.atan(WALL_LEAN_LIMIT)):.1f} deg costs nothing.",
                   "Neighbouring surfaces:"] + _describe(model, w.neighbors[:6]),
            targets=[w.id] + [x for x in w.neighbors if x.startswith("W")],
            actions=["straighten_wall", "snap_wall", "merge_surfaces"], faces=w.faces,
            labels={w.id: w.centroid}, bbox=_bbox(model.V[w.vertices])))
    return sorted(out, key=lambda r: -r.severity)


def localize_regularity(model: SurfaceModel, building: dict, th: GateThresholds, fit: FitParams) -> list[Region]:
    if not len(model.F):
        return []
    tri = model.V[model.F]
    edge = np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2)
    sliver = sorted(set(np.flatnonzero(edge.min(axis=1) <= SLIVER_RATIO * edge.max(axis=1)).tolist())
                    | set(model.degenerate_faces))
    if not sliver:
        return []
    pts = tri[sliver].reshape(-1, 3)
    return [Region(
        key="slivers", regime="regularity", kind="sliver_faces", severity=float(edge[sliver].sum()),
        title=f"{len(sliver)} sliver or zero-area faces",
        lines=[f"Faces {sliver[:40]}: two corners closer than 1/1000 of the longest edge, or no area.",
               f"{len(model.degenerate_faces)} of them have no area at all."],
        targets=[], actions=["clean", "remove_faces"], faces=sliver, bbox=_bbox(pts))]


def localize_faces(model: SurfaceModel, building: dict, th: GateThresholds, fit: FitParams) -> list[Region]:
    n = len(model.F)
    if n <= th.max_faces:
        return []
    out = []
    cos = math.cos(math.radians(COPLANAR_DEG))
    seen = set()
    for s in model.surfaces.values():
        if s.kind not in ("roof", "wall"):
            continue
        for nid in s.neighbors:
            t = model.surfaces[nid]
            pair = tuple(sorted((s.id, nid), key=_sid_key))
            if t.kind != s.kind or pair in seen:
                continue
            seen.add(pair)
            c = abs(float(np.dot(s.normal, t.normal)))
            if c < cos:
                continue
            angle = math.degrees(math.acos(min(1.0, c)))
            faces = sorted(s.faces + t.faces)
            out.append(Region(
                key=_key("coplanar", np.add(s.centroid, t.centroid) / 2), regime="face budget", kind="near_coplanar_surfaces",
                severity=len(faces) / (1.0 + angle),
                title=f"{n} faces, limit {th.max_faces}: {pair[0]} and {pair[1]} are {angle:.1f} deg apart ({len(faces)} faces)",
                lines=[f"The mesh has {n} faces and may have {th.max_faces}. Two neighbouring {s.kind} surfaces "
                       f"that differ by {angle:.1f} deg:"] + _describe(model, pair),
                targets=list(pair), actions=["merge_surfaces"], faces=faces,
                labels=_surface_labels(model, pair), bbox=_bbox(model.V[model.F[faces]].reshape(-1, 3))))
    return sorted(out, key=lambda r: -r.severity)


# --- surfaces: what the DSM has and the mesh lacks (valid.py) ---------------------------------

def localize_surfaces(model: SurfaceModel, building: dict, th: GateThresholds, fit: FitParams) -> list[Region]:
    """One region per change the DSM supports and the validity keep rule would keep: a part the
    mesh lacks (a terrace step, a skirt roof), or a surface whose DSM cells are one plane that
    the mesh plane misses. Nothing is built here; the LLM builds it or dismisses it."""
    from shapely.ops import unary_union
    from . import valid as V
    a = V.assess_model(model, building)
    if a is None:
        return []
    g, out = model.ground_z, []
    share = lambda s, tag="": V._share_pair([s.get("share25" + tag), s.get("share05" + tag)])
    need = f"a valid surface needs {100 * V.SHARE:.0f} %"
    for p in a.proposals:
        cx, cy, cz = p.centre
        sids = [s for s in p.sids if s in model.surfaces]
        first = next(iter(p.options))
        if p.kind == "part":
            x0, y0, x1, y1 = p.polygon.bounds
            ring = np.asarray(p.polygon.exterior.coords)
            pl = p.options[first]
            line = np.c_[ring, pl[0] * ring[:, 0] + pl[1] * ring[:, 1] + pl[2] + g]
            st = p.stats
            what = "level" if first == "level" else f"sloped ({V.pitch_of(pl):.0f} deg)"
            lines = [f"Where: centre ({cx:.1f}, {cy:.1f}), x {x0:.1f} to {x1:.1f}, y {y0:.1f} to {y1:.1f}; "
                     f"{st['area']:.1f} m2, {st['width']:.2f} m wide" + (" (the part of a larger place where the DSM "
                     "is one plane)" if p.core else "") + ". Its outline is magenta in the pictures.",
                     f"The DSM there is {p.step_m:.2f} m {p.sign} the mesh (median) and does not follow the mesh "
                     "surfaces it lies under:", *_describe(model, sids)]
            for name, plane in p.options.items():
                s = p.judged[name]["new"][0]
                lines.append(f'Offered, by "{name}": {V.plane_text(plane, cx, cy)}. {share(s)} of the DSM cells at '
                             f"least {V.INNER_M:g} m inside the part lie within {V.TOL_M:g} m of that plane ({need})."
                             + (f" Along {100 * s['bounded_share']:.0f} % of its border the DSM steps off that plane "
                                f"by more than {V.STEP_M:g} m or the roof ends." if "bounded_share" in s else ""))
            lines += p.notes
            try:        # a part at a wall: said in words, since "on the outline" is easily read as "outside"
                wall = p.polygon.exterior.intersection(a.frame.footprint.boundary.buffer(0.05)).length
                if wall >= 0.5:
                    lines.append(f"The part lies inside the building and runs along the building outline for "
                                 f"{wall:.1f} m: there it ends at a wall of this building. Its centre is "
                                 f"{pl[0] * cx + pl[1] * cy + pl[2]:.1f} m above the ground.")
            except Exception:
                pass
            lines.append("If the pictures show a roof surface there (a terrace, a lower roof, a skirt roof under a "
                         "gable wall), build it. If they show roof equipment or a tree crown over the roof, dismiss it.")
            out.append(Region(
                key=_key("part", (cx, cy, 0.0)), regime="surfaces", kind="missing_part", severity=p.severity,
                title=f"The DSM shows a {what} part of {st['area']:.1f} m2, {p.step_m:.2f} m {p.sign} the mesh, on "
                      + ", ".join(sids or p.sids),
                lines=lines, targets=sids, actions=["build_part"], labels=_surface_labels(model, sids),
                bbox=(x0, y0, x1, y1), shape=p.polygon, polylines=[line], data={"proposal": p}))
        else:
            sid = p.sids[0]
            if sid not in model.surfaces:
                continue
            s, st, pl = model.surfaces[sid], p.stats, p.options[first]
            cells = [c.polygon for c in a.roofmap.cells if (c.source or c.id) == sid]
            lines = [model.describe_surface(sid),
                     f"{share(st)} of the DSM cells at least {V.INNER_M:g} m inside it lie within {V.TOL_M:g} m of "
                     f"the mesh plane ({need}).",
                     f"The DSM cells under it are one plane: {V.plane_text(pl, cx, cy)}; {share(st, '_own')} of them "
                     f"lie within {V.TOL_M:g} m of it. That plane is {st.get('own_minus_mesh') or 0.0:+.2f} m from "
                     "the mesh plane (median, DSM plane minus mesh plane).",
                     f'Offered, by "{first}": the surface takes that plane.',
                     "If the pictures show equipment or clutter covering the surface, so that the DSM plane is not "
                     "the roof, dismiss it."]
            out.append(Region(
                key=_key("replane", s.centroid), regime="surfaces", kind="plane_off_dsm", severity=p.severity,
                title=f"{sid}: the DSM under it is one plane ({V.plane_text(pl, cx, cy)}) and the mesh plane "
                      f"({s.pitch_deg:.0f} deg) misses it",
                lines=lines, targets=[sid], actions=["replane_surface"], faces=list(s.faces),
                labels=_surface_labels(model, [sid]), bbox=_bbox(model.V[model.F[s.faces]].reshape(-1, 3)),
                shape=unary_union(cells) if cells else None, data={"proposal": p}))
    return sorted(out, key=lambda r: -r.severity)


# --- underfit faces and shape consistency (structure.py) -------------------------------------

def localize_noise(model: SurfaceModel, building: dict, th: GateThresholds, fit: FitParams) -> list[Region]:
    """Noise in the roof's faces: a face under 2 m2, a sliver along a border or a spike where faces
    meet (parts narrower than 0.5 m). One region per face; it goes to its neighbours."""
    from . import structure as S
    from shapely.geometry import box as _box
    out = []
    for o in S.noise_of(model, building):
        if o.sid not in model.surfaces:
            continue
        names = [n for n in o.names if n in model.surfaces]
        pts = [p for ln in o.lines for p in ln]
        x0, y0 = min(p[0] for p in pts) - 2, min(p[1] for p in pts) - 2
        x1, y1 = max(p[0] for p in pts) + 2, max(p[1] for p in pts) + 2
        z = lambda x, y: float(model.plane_z(o.sid, x, y) or 0.0)
        line3 = [np.array([[x, y, z(x, y)] for x, y in ln]) for ln in o.lines if len(ln) >= 2]
        area = S._shapely().union_all([p["polygon"] for p in o.pieces])
        if S.AGENT == "evidence":
            lines = ["Small faces, thin parts and pointed arms of faces the harness measured (magenta outlines). Each "
                     "may be a leftover of the fitting or a real roof part: judge from the roof image and the nadir "
                     "view. Pieces:", *(f"- {k + 1}: " + S._piece_text(p) for k, p in enumerate(o.pieces)),
                     f"All of them at once: mean distance to the DSM around them {o.before_m:.2f} m, {o.after_m:.2f} m "
                     "after. clean_noise with params.faces = the numbers you clean (null = all); dismiss if none."]
            if S.GUIDANCE == "loose":
                lines.append("Rough guide: faces under about 2 m2, parts thinner than about 0.5 m and pointed arms "
                             "under about 1 m wide where faces meet are usually leftovers.")
            title = f"Small or thin pieces in the roof: {len(o.pieces)} listed"
        else:
            lines = ["Parts too small or too thin to be roof surfaces (leftovers of earlier cuts or of the fitting): "
                     "faces under 2 m2, parts narrower than 0.5 m, pointed arms under 1 m wide where faces meet. The "
                     "magenta outlines are the parts:", *("- " + n for n in o.notes),
                     f"Offered: all of them at once, each to the neighbour named, on its plane. Mean distance to the "
                     f"DSM around them {o.before_m:.2f} m, {o.after_m:.2f} m after.",
                     "If the pictures show a real roof part among them, dismiss it."]
            title = f"Noise in the roof: {len(o.notes)} face(s) with parts too small or too thin"
        out.append(Region(
            key=_key("noise", (*area.representative_point().coords[0], 0.0)), regime="noise", kind="noise",
            severity=o.severity, title=title, lines=lines,
            targets=names, actions=["clean_noise"], faces=[f for n in names for f in model.surfaces[n].faces],
            labels=_surface_labels(model, names), bbox=(x0, y0, x1, y1), shape=area, polylines=line3,
            data={"offer": o}))
    return sorted(out, key=lambda r: -r.severity)


def localize_terraces(model: SurfaceModel, building: dict, th: GateThresholds, fit: FitParams) -> list[Region]:
    """Faces the DSM shows as level treads with a sloped strip on the downhill edge (terraces.py): one
    region per connected group of faces, offered one re-cut along the building's directions."""
    from . import structure as S
    out = []
    for o in S.terraces_of(model, building):
        names = [n for n in o.names if n in model.surfaces]
        if not names:
            continue
        area = S._shapely().union_all([p["polygon"] for p in o.pieces])
        x0, y0, x1, y1 = area.bounds
        z = lambda p, x, y: p["plane"][0] * x + p["plane"][1] * y + p["plane"][2]
        line3 = []
        for p in o.pieces:
            for q in S._pieces(p["polygon"]):
                line3.append(np.array([[x, y, z(p, x, y)] for x, y in np.asarray(q.exterior.coords)[:, :2]]))
        treads = [p for p in o.pieces if p["what"] == "tread"]
        strips = [p for p in o.pieces if p["what"] == "strip"]
        lines = [f"The DSM under {', '.join(names)} reads as terraces: level treads, and along the downhill edge of a "
                 "tread a sloped strip that ends at a drop (the wall down to the next tread) or at the outline. The "
                 "mesh has it otherwise: a pitched face laid through a strip and the tread behind it, a level face "
                 "over a strip or over two treads, or one tread cut into several faces.",
                 "Now: " + "; ".join(model.describe_surface(n) for n in names) + ".",
                 f"Offered: these {len(names)} face(s) are cut again into {len(treads)} tread(s) and {len(strips)} "
                 "strip(s), every border along the building's directions (magenta in the pictures):",
                 *("- " + n for n in o.notes),
                 f"Mean distance to the DSM over these faces {o.before_m:.2f} m, {o.after_m:.2f} m after. A plane laid "
                 "through a strip and its tread can lie as close to the DSM as the level and the strip do, so the "
                 "distance does not decide this; the drop below each strip and the level roof above it were measured.",
                 "Look at the roof image: a terrace or roof deck (paving, planting, railings or parapets around it, "
                 "equipment standing on it) with a band of sloped roofing along its outer edge is this. If the image "
                 "shows one evenly sloped roof surface running from a ridge or a wall down to an eave, dismiss it."]
        out.append(Region(
            key=_key("terraces", (*area.representative_point().coords[0], 0.0)), regime="terraces", kind="terraces",
            severity=o.severity, title=f"Terraces: {len(names)} face(s) the DSM reads as {len(treads)} level tread(s) "
                                       f"with {len(strips)} sloped strip(s) ({', '.join(names)})",
            lines=lines, targets=names, actions=["fit_terraces"],
            faces=[f for n in names for f in model.surfaces[n].faces], labels=_surface_labels(model, names),
            bbox=(x0 - 1, y0 - 1, x1 + 1, y1 + 1), shape=area, polylines=line3, data={"offer": o}))
    return sorted(out, key=lambda r: -r.severity)


def on_terraces(building: dict, polygons: list) -> bool:
    """Half or more of this plan area lies where a kept fit_terraces step cut the roof into treads and strips."""
    done = building.get("terraces_done")
    if not done or not polygons:
        return False
    from . import structure as S
    shapely = S._shapely()
    area = shapely.union_all(list(polygons))
    return area.area > 0 and shapely.intersection(area, shapely.union_all(list(done))).area >= 0.5 * area.area


def localize_underfit(model: SurfaceModel, building: dict, th: GateThresholds, fit: FitParams) -> list[Region]:
    """One region per roof face that the DSM shows to be two surfaces: two planes along one
    straight line (a fold or a step), or a narrow face where its neighbours meet (a rounded
    edge). Measured by the mean distance between the face and the denoised DSM."""
    from . import structure as S
    from . import valid as V
    out = []
    for o in S.underfit_of(model, building):
        if o.sid not in model.surfaces:
            continue
        if on_terraces(building, [p["polygon"] for p in o.pieces]):
            continue            # a face a kept terraces step made (a strip reads as a narrow face between two others)
        s = model.surfaces[o.sid]
        cx, cy = o.pieces[0]["polygon"].representative_point().coords[0]
        pl = o.pieces[0]["plane"]
        line3 = [np.array([[x, y, pl[0] * x + pl[1] * y + pl[2]] for x, y in ln])
                 for ln in (o.lines or ([o.line] if o.line else [])) if len(ln) >= 2]
        head = [model.describe_surface(o.sid),
                f"Mean distance between this face and the DSM (DSM cells at least 0.25 m inside the face, "
                f"medians over {S.DENOISE_M:g} m so that roof equipment does not count): {o.before_m:.2f} m."]
        if o.kind == "split" and o.how == "folds":
            planes = "; ".join(f"{V.plane_text(p['plane'], *p['polygon'].representative_point().coords[0])} over "
                               f"{p['polygon'].area:.1f} m2" for p in o.pieces)
            lines = head + [
                f"The DSM under it is {len(o.pieces)} planes: {planes}. They meet along the magenta lines "
                "(where each plane is the lowest, or the highest for a valley). " + " ".join(o.notes) + ".",
                f"Offered: the face is cut into these {len(o.pieces)} pieces, each on its plane. The mean distance "
                f"over the face becomes {o.after_m:.2f} m.",
                "If the pictures show these roof surfaces here (a hip end, a cross ridge), split it. If they show one "
                "roof surface with something on it, dismiss it."]
            title = (f"{o.sid}: one face where the DSM has {len(o.pieces)} planes, mean distance {o.before_m:.2f} m, "
                     f"{o.after_m:.2f} m if split")
            targets = [o.sid]
        elif o.kind == "split":
            a, b = o.pieces[0], o.pieces[1]
            how = ("the fold where the two planes meet" if o.how == "fold" else
                   "a step line along one of the building's two directions")
            lines = head + [
                f"The DSM under it is two planes: {V.plane_text(a['plane'], *a['polygon'].representative_point().coords[0])} "
                f"over {a['polygon'].area:.1f} m2 and {V.plane_text(b['plane'], *b['polygon'].representative_point().coords[0])} "
                f"over {b['polygon'].area:.1f} m2, divided by {how} (magenta in the pictures). " + " ".join(o.notes) + ".",
                f"Offered: the face is split along that line, each side on its plane. The mean distance over the face "
                f"becomes {o.after_m:.2f} m.",
                "If the pictures show two roof surfaces here (a ridge, a step between two roof levels), split it. "
                "If they show one roof surface with something on it (equipment, a tree crown), dismiss it."]
            title = (f"{o.sid}: one face where the DSM has two planes ({how.split(' where')[0].split(' along')[0]}), "
                     f"mean distance {o.before_m:.2f} m, {o.after_m:.2f} m if split")
            targets = [o.sid]
        else:
            to = sorted({p["to"] for p in o.pieces})
            lines = head + [
                f"It is a narrow face between {', '.join(to)}. Their planes, extended until they meet over it, fit "
                f"its DSM cells with a mean distance of {o.after_m:.2f} m.",
                f"Offered: its area goes to {' and '.join(to)}" + (", which then meet at one sharp line (magenta)"
                                                                     if len(to) > 1 else "") + ".",
                "If the pictures show a real face here (a narrow roof strip, a gutter level, a parapet), dismiss it."]
            title = f"{o.sid}: a narrow face where {' and '.join(to)} should meet (a rounded edge), mean distance {o.before_m:.2f} m"
            targets = [o.sid] + [t for t in to if t != o.sid]
        poly = o.pieces[0]["polygon"].union(o.pieces[1]["polygon"]) if len(o.pieces) > 1 else o.pieces[0]["polygon"]
        out.append(Region(
            key=_key("underfit_" + o.kind, (cx, cy, 0.0)), regime="underfit",
            kind="underfit_split" if o.kind == "split" else "rounded_edge", severity=o.severity, title=title,
            lines=lines, targets=targets, actions=["split_surface"], faces=list(s.faces),
            labels=_surface_labels(model, targets), bbox=poly.bounds, shape=poly, polylines=line3,
            data={"offer": o}))
    return sorted(out, key=lambda r: -r.severity)


def localize_lines(model: SurfaceModel, building: dict, th: GateThresholds, fit: FitParams) -> list[Region]:
    """One region per ridge or step between two faces that lies off where the DSM has it."""
    from . import structure as S
    out = []
    inside = None
    if building.get("refine_order") == "parts":       # the lines inside a prism go with the prism (localize_parts)
        st = S.state_of(model, building)
        inside = {} if st is None else {n: k for k, grp in enumerate(S.prism_groups(st[2])[0]) for n in grp}
    for o in S.lines_of(model, building):
        a, b = o.names
        if a not in model.surfaces or b not in model.surfaces:
            continue
        if inside is not None and (a in inside or b in inside):
            continue
        faces = list(model.surfaces[a].faces) + list(model.surfaces[b].faces)
        pl = model.surfaces[a]
        z = lambda x, y, sid: float(model.plane_z(sid, x, y) or 0.0)
        line3 = [np.array([[x, y, z(x, y, a)] for x, y in ln]) for ln in o.lines if len(ln) >= 2]
        if o.how == "ridge":
            word = "valley" if "valley" in o.notes[0] else "ridge or hip"
            title = f"The {word} between {a} and {b} lies off where the DSM planes meet ({o.notes[0].split(' m')[0]} m)"
            lines = [model.describe_surface(a), model.describe_surface(b),
                     f"The {word} between {a} and {b}, {o.notes[1]}: {o.notes[0]}. The first magenta line is "
                     f"the mesh's {word}, the second the DSM's.",
                     f"Offered: {a} and {b} take the planes of their own DSM cells and meet on the DSM's line. Mean "
                     f"distance near the ridge {o.before_m:.2f} m, {o.after_m:.2f} m after.",
                     "If the pictures show the ridge where the mesh has it (the DSM is shifted by trees or equipment), "
                     "dismiss it."]
        elif o.how == "direction":
            title = f"The edge between {a} and {b} runs {o.notes[0]}"
            lines = [model.describe_surface(a), model.describe_surface(b),
                     f"The edge between {a} and {b}, {o.notes[1]}, runs {o.notes[0]} " + (
                         "(the outline's directions are the building's direction and each outline edge more than 1 deg "
                         "off it" + ("; straight edges of about 2 m or more usually run along one of them, shorter ones "
                                     "often do not). The " if S.GUIDANCE == "loose" else "). The ")
                         if S.AGENT == "evidence" else
                         "(roof lines of 2 m or more run along the outline: the building's direction, or an outline "
                         "edge more than 1 deg off it). The ") +
                     "first magenta line is the edge now, the second the edge turned about its middle onto that direction.",
                     f"Offered: turn it; each face keeps its plane, the slivers between the two lines change hands. "
                     f"Mean distance near the edge {o.before_m:.2f} m, {o.after_m:.2f} m after (it may get a little worse: "
                     "the edge is made regular).",
                     "If the roof image shows the edge running as the mesh has it, dismiss it."]
        else:
            title = f"The step between {a} and {b} lies off where the DSM height drops"
            lines = [model.describe_surface(a), model.describe_surface(b),
                     f"The step (wall) between {a} and {b}, {o.notes[1]}: {o.notes[0]}. The first magenta line is the "
                     "mesh step, the second where the DSM has it.",
                     f"Offered: the step moves to the DSM's line; the strip between the two lines takes the plane of the "
                     f"face it then belongs to. Mean distance near the step {o.before_m:.2f} m, {o.after_m:.2f} m after."
                     + (f" {o.notes[2]}." if len(o.notes) > 2 else ""),
                     "If the pictures show the wall where the mesh has it, dismiss it."]
        x0 = min(p[0] for ln in o.lines for p in ln) - 1
        y0 = min(p[1] for ln in o.lines for p in ln) - 1
        x1 = max(p[0] for ln in o.lines for p in ln) + 1
        y1 = max(p[1] for ln in o.lines for p in ln) + 1
        from shapely.geometry import box as _box
        mid = np.mean([p for ln in o.lines for p in ln], axis=0)
        out.append(Region(
            key=_key("line_" + o.how.replace(" ", "_"), (mid[0], mid[1], 0.0)), regime="lines",
            kind={"ridge": "ridge_offset", "direction": "edge_direction"}.get(o.how, "step_offset"), severity=o.severity,
            title=title,
            lines=lines, targets=[a, b], actions=["move_line"], faces=faces, labels=_surface_labels(model, [a, b]),
            bbox=(x0, y0, x1, y1), shape=_box(x0, y0, x1, y1), polylines=line3, data={"offer": o}))
    return sorted(out, key=lambda r: -r.severity)


def _part_key(g, grp) -> str:
    """Where a prism stands, by the centre of its faces together (stable while lines move inside it)."""
    from . import structure as S
    c = S._shapely().union_all([g.polygon(n) for n in grp]).centroid
    return f"prism@{c.x:.0f},{c.y:.0f}"


def localize_parts(model: SurfaceModel, building: dict, th: GateThresholds, fit: FitParams) -> list[Region]:
    """One prism at a time (LIAO 2026-12-16): for each prism the DSM shows, largest first, the lines
    between its own faces, then the prism itself (its roof kind). Severity orders them so: the loop
    takes the lines of the first prism not yet done, then that prism, then the next prism."""
    from . import structure as S
    st = S.state_of(model, building)
    if st is None:
        return []
    frame, rm, g = st
    groups = [grp for grp in S.prism_groups(g)[0] if any(n in model.surfaces for n in grp)]
    lines = localize_lines(model, {**building, "refine_order": None}, th, fit)
    shapely = S._shapely()
    done_area = shapely.union_all(list(building.get("parts_done") or [])) if building.get("parts_done") else None
    areas = [shapely.union_all([g.polygon(n) for n in grp]) for grp in groups]
    done = [done_area is not None and shapely.intersection(a, done_area).area >= 0.5 * a.area for a in areas]
    faces_done = {n for grp, d in zip(groups, done) if d for n in grp}
    out, taken = [], set()
    # neighbouring prisms that fit one terraced roof, taken together, before their prisms one by one (rule mode: the full list and its
    # rule are needed to weigh a joined kind against the faces as they are)
    if S.PRISM_PICK == "rule":
        seen = list(building.get("parts_done") or []) + list(building.get("joined_done") or [])
        seen_area = shapely.union_all(seen) if seen else None
        for j, faces in enumerate(S.joined_groups(g)):
            if not all(n in model.surfaces for n in faces):
                continue
            a = shapely.union_all([g.polygon(n) for n in faces])
            if seen_area is not None and shapely.intersection(a, seen_area).area >= 0.5 * a.area:
                continue        # taken or dismissed together already, or most of it done prism by prism
            for r in localize_shape(model, building, th, fit, joined=faces):
                r.severity = 2000.0 - j
                out.append(r)
    for k, grp in enumerate(groups):
        if done[k]:
            continue            # a prism already done (kept, dismissed, set aside), whatever its faces are called now
        key = _part_key(g, grp)
        base = 1000.0 - 10.0 * k
        for r in lines:
            if set(r.targets) & faces_done:
                continue        # the outline of a prism that is done stays
            # a prism's lines: between its own faces and on its outline (to a prism not yet taken, which
            # comes later): its extent is set before its roof kind
            if r.key not in taken and set(r.targets) & set(grp):
                taken.add(r.key)
                r.regime, r.severity = "parts", base + 5.0 + r.severity / (1.0 + r.severity)
                r.title = f"Prism P{k + 1} ({', '.join(grp)}), its lines first: " + r.title
                if not set(r.targets) <= set(grp):
                    r.lines = r.lines + [f"This line is on the outline of P{k + 1}: it sets where P{k + 1} ends."]
                r.data = {**(r.data or {}), "part": key}
                out.append(r)
        if len(grp) >= 1:
            prism = localize_shape(model, building, th, fit, only=k)
            for r in prism:
                r.severity = base + 1.0
                out.append(r)
    return sorted(out, key=lambda r: -r.severity)


def localize_shape(model: SurfaceModel, building: dict, th: GateThresholds, fit: FitParams,
                   only: int | None = None, joined: list | None = None) -> list[Region]:
    """One region for the whole roof: the LLM compares the roof image with a nadir view of the
    mesh and names the prism (gable, hip, shed, box) a group of faces should be. With `only`, one
    region for that prism alone (the parts order). With `joined` (faces of neighbouring prisms,
    structure.joined_groups), one region for those prisms taken together as a terraced kind."""
    from . import structure as S
    from . import valid as V
    st = S.state_of(model, building)
    if st is None:
        return []
    frame, rm, g = st
    rows, labels = [], {}
    for name in g.names:
        if name not in model.surfaces:
            continue
        t = g.stats(name)
        if t["area"] < 1.0:
            continue
        az = f", rises toward {t['azimuth']:.0f} deg" if t["azimuth"] is not None and t["pitch"] >= 1.0 else ""
        dsm = (f", DSM under it {t['dsm_lo']:.1f} to {t['dsm_hi']:.1f} m" if t["dsm_lo"] is not None else "")
        dist = f", mean distance to the DSM {t['distance']:.2f} m" if t["distance"] is not None else ""
        rows.append(f"- {name}: {t['area']:.1f} m2, pitch {t['pitch']:.0f} deg{az}, {t['z_centre']:.1f} m at its "
                    f"centre{dsm}{dist}; next to {', '.join(g.neighbours(name)) or 'none'}")
        s = model.surfaces[name]
        labels[name] = tuple(s.centroid)
    if not rows:
        return []
    a = (90.0 - math.degrees(frame.theta)) % 90.0
    total = g.distance()
    groups, how = S.prism_groups(g)
    glines = []
    groups = [grp for grp in groups if any(n in model.surfaces for n in grp)]
    members = []
    if joined is not None:
        members = [f"P{k + 1} ({', '.join(grp)})" for k, grp in enumerate(groups) if set(grp) <= set(joined)]
        groups, only = [list(joined)], 0
    pn = (lambda k: "J") if joined is not None else (lambda k: f"P{k + 1}")
    for k, grp in enumerate(groups):
        if only is not None and k != only:
            continue
        area = sum(g.polygon(n).area for n in grp)
        apart = sorted({f"{how[(a_, b_)][0]} to {b_}" for a_ in grp for b_ in g.names
                        if b_ not in grp and (a_, b_) in how and how[(a_, b_)][0] in ("step", "valley", "bend")})
        ranked_all = S.kinds_for(g, grp)
        ranked = S.listed_kinds(ranked_all)
        now = ranked_all[0][1].get("mesh_m") if ranked_all else None
        if S.PRISM_PICK == "rule" and ranked:
            i0 = ranked[0][1]
            kinds = "; ".join(f"{kd.name} ({kd.jp}, code {kd.code}) {info['distance_m']:.3f} m, {info['params']} numbers, "
                              f"BIC {info['bic']:.1f}" for kd, info, _ in ranked)
            if i0.get("mesh_bic") is not None:
                kinds += (f"; the mesh as it is (keep: dismiss) {i0['mesh_m']:.3f} m, {i0['mesh_params']} numbers, "
                          f"BIC {i0['mesh_bic']:.1f}")
        else:
            kinds = "; ".join(f"{kd.name} ({kd.jp}, code {kd.code}) {info['distance_m']:.2f} m"
                              + (f", {info['params']} free numbers (the mesh's {len(grp)} faces: {info['mesh_params']})"
                                 if "params" in info and "mesh_params" in info else "") for kd, info, _ in ranked)
        glines.append(f"- {pn(k)}: {', '.join(grp)} ({area:.0f} m2)" + (f"; apart from the rest by a {', a '.join(apart[:4])}"
                                                                          if apart else "")
                      + (f". {ranked_all[0][1]['prism_faces']} face(s) in the mesh, {ranked_all[0][1]['dsm_planes']} plane(s) "
                         f"in its DSM, so kinds of {ranked_all[0][1]['faces_allowed'][0]} to "
                         f"{ranked_all[0][1]['faces_allowed'][1]} faces. Mesh now {now:.2f} m from the DSM; " +
                         ("best match among every kind its outline and faces allow (lowest BIC: the closest fit to its "
                          f"DSM for the free numbers it uses, the mesh as it is included): {kinds}" if S.PRISM_PICK == "best"
                          else f"every roof kind its outline and faces allow, fitted to its DSM, lowest BIC first: {kinds}"
                          if S.PRISM_PICK == "rule"
                          else f"roof kinds fitted to its DSM, closest first: {kinds}") if ranked and now is not None else ""))
    gtext = (["Prisms the DSM shows (faces whose DSM planes meet at a ridge or hip, or lie in one plane, are one prism; "
              "a step, a valley or a bend between faces separates prisms):", *glines,
              ("fit_prism takes the faces of one of these prisms, all of them, and the one roof kind listed for it "
               "(params.by = its name): the harness fitted every kind the prism's outline corners and face count allow "
               "and lists only the best match. The distances are mean |DSM - roof| over the prism. A picture shows the "
               "mesh now and that kind built, from the south-west. Fit it when the roof image shows that kind; dismiss "
               "when the image shows otherwise or the mesh already is that kind." if S.PRISM_PICK == "best" else
               "fit_prism takes the faces of one of these prisms, all of them, and one of the roof kinds listed for it "
               "(params.by = its name). The list is every kind the prism's outline corners and face count allow, each "
               "fitted to its DSM: its mean |DSM - roof| over the prism, the free numbers it uses, and its BIC (the fit "
               "to the DSM penalised by those numbers, the DSM's own 0.05 m noise taken in; lower is better). The rule: "
               "the lowest BIC is usually the best match; when two are within about 2 of each other, prefer the "
               "simpler kind (fewer numbers); when the mesh as it is has the lowest BIC, or the roof image shows it "
               "already is the right kind, dismiss. Follow the roof image where it clearly shows another kind of the "
               "list, and say so in the reason. Pictures show the mesh now and the three lowest-BIC kinds built, "
               "from the south-west." if S.PRISM_PICK == "rule" else
               "fit_prism takes the faces of one of these prisms, all of them, and one of the roof kinds listed for it "
               "(params.by = its name); any other kind is refused. The distances are mean |DSM - roof| over the prism; "
               "a more complex kind is listed above a simpler one only when it is clearly closer; a prism lists only kinds "
               "with about as many faces as it has. For the largest prisms of several faces a picture shows the mesh now "
               "and each listed kind built, from the south-west. Use those pictures and the roof image to choose among "
               "them, and dismiss when the mesh already is the right kind.")] if glines else [])
    lines = [f"The building's outline runs at {a:.0f} deg and {a + 90:.0f} deg (clockwise from north); prisms are "
             "fitted along these two directions.",
             "Roof surfaces of the mesh (heights above the ground):", *rows,
             *([f"Mean distance between the whole roof and the DSM: {total:.2f} m."] if total is not None else []),
             *gtext,
             "Compare the roof image with the nadir view of the mesh (the same window; every face in its own colour "
             "with its id). A building is made of a few prisms, each of one roof kind. Where the mesh breaks a prism "
             "that the roof image shows (a side cut into faces of different pitch, a ridge that is not straight, a "
             "missing hip end), name the prism's faces and one of its listed kinds with fit_prism; the harness runs "
             "the ridge across the direction the DSM planes rise in. When "
             "every part of the roof is already a consistent prism, dismiss."]
    x0, y0, x1, y1 = frame.footprint.bounds
    if only is not None:
        if only >= len(groups) or not glines:
            return []
        grp = groups[only]
        if not S.kinds_for(g, groups[only]):
            return []
        if joined is not None:
            lines = [lines[0], "Roof surfaces of the mesh (heights above the ground):", *rows,
                     f"The faces {', '.join(grp)} are {len(members)} neighbouring prisms in the DSM "
                     f"({'; '.join(members)}). One terraced roof fitted over all of them has a lower BIC than the prisms "
                     "apart. A plane fit leaves a terrace like this, each face laid through the sloped strip and part of "
                     "the level roof behind it. Taken together (J below) they "
                     "were fitted as the terraced kinds: one level roof (flat), a level roof with a sloped strip along one "
                     "edge (terrace), level roofs in a row with a wall between them (stepped):", *glines, *gtext[-1:],
                     "This step is about these faces taken together. If the roof image shows one terrace here (a deck "
                     "with paving, planting, railings or equipment, with or without a band of sloped roofing along one "
                     "edge), name all the faces and that kind with fit_prism. If the mesh as it is has the lowest BIC, or "
                     "the image shows separately sloped roof surfaces, dismiss: the prisms then come one by one."]
            key = "joined" + _part_key(g, grp)[len("prism"):]
            return [Region(key=key, regime="parts", kind="prism", severity=1.0,
                           shape=S._shapely().union_all([g.polygon(n) for n in grp]),
                           title=f"Neighbouring prisms ({', '.join(grp)}): are they one terraced roof?",
                           lines=lines, targets=[n for n in grp if n in model.surfaces], actions=["fit_prism"],
                           labels={n: labels[n] for n in grp if n in labels}, bbox=(x0, y0, x1, y1),
                           data={"names": list(g.names), "group": list(grp), "joined": True, "part": key})]
        lines = [lines[0], "Roof surfaces of the mesh (heights above the ground):", *rows, *gtext[:1], *glines,
                 *gtext[-1:],
                 f"This step is about P{only + 1} alone ({', '.join(grp)}); the other prisms come in their own steps. "
                 f"Compare the roof image with the nadir view of the mesh. If P{only + 1} is not yet one whole prism of "
                 f"one roof kind, name all its faces and one of its listed kinds with fit_prism; when it already is the "
                 "right kind, dismiss."]
        return [Region(key=_part_key(g, grp), regime="parts", kind="prism", severity=1.0,
                       shape=S._shapely().union_all([g.polygon(n) for n in grp]),
                       title=f"Prism P{only + 1} ({', '.join(grp)}): is it one whole prism of the right roof kind?",
                       lines=lines, targets=[n for n in grp if n in model.surfaces], actions=["fit_prism"],
                       labels={n: labels[n] for n in grp if n in labels}, bbox=(x0, y0, x1, y1),
                       data={"names": list(g.names), "group": list(grp), "index": only, "part": _part_key(g, grp)})]
    return [Region(key=f"shape@{S._mesh_key(model)[:12]}", regime="shape", kind="shape_check", severity=1.0,
                   title="Shape consistency: are the roof's faces whole prisms (gable, hip, shed, box)?",
                   lines=lines, targets=[n for n in g.names if n in model.surfaces], actions=["fit_prism"],
                   labels=labels, bbox=(x0, y0, x1, y1), data={"names": list(g.names)})]


LOCALIZERS = {"topology": localize_topology, "position": localize_position, "geometry": localize_geometry,
              "walls": localize_walls, "regularity": localize_regularity, "face budget": localize_faces,
              "surfaces": localize_surfaces, "underfit": localize_underfit, "lines": localize_lines,
              "shape": localize_shape, "parts": localize_parts, "noise": localize_noise,
              "terraces": localize_terraces}


def localize(regime: str, model: SurfaceModel, building: dict, th: GateThresholds = GateThresholds(),
             fit: FitParams = FitParams()) -> list[Region]:
    return LOCALIZERS[regime](model, building, th, fit)
