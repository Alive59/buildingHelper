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
from .fit import FitParams, dsm_local_slopes, dsm_residuals, fit_position, outline_parts, pitchedness
from .surfaces import SurfaceModel, _azimuth, _sid_key, touched_surfaces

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
    shape: object = None                             # position regions: the area as a polygon (not logged)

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
SLOPE_DEFECT = 0.2        # a roof surface whose pitchedness differs from the DSM's by more than this is a region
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


def roof_slope_table(model: SurfaceModel, building: dict, fit: FitParams) -> dict[str, dict]:
    """Per roof surface: its slope and the slope of the DSM around the samples under it (the
    middle of the local slopes, so steps and roof equipment do not count)."""
    res = dsm_residuals(model.mesh, building)
    local = dsm_local_slopes(building, fit)
    if res is None or local is None:
        return {}
    face_sid = np.array([model.face_surface[f] if f >= 0 else None for f in res["face"]], dtype=object)
    ok = res["covered"] & np.isfinite(local[:, 0])
    table = {}
    for s in model.roofs():
        pick = ok & (face_sid == s.id)
        n = int(pick.sum())
        if n < MIN_ROOF_SAMPLES:
            continue
        mags = np.hypot(local[pick, 0], local[pick, 1])
        dsm = float(np.median(mags))
        mesh = math.tan(math.radians(min(s.pitch_deg, 89.0)))
        gx, gy = float(np.median(local[pick, 0])), float(np.median(local[pick, 1]))
        deg = lambda v: math.degrees(math.atan(v))
        table[s.id] = {"n": n, "mesh_deg": s.pitch_deg, "dsm_deg": deg(dsm), "low_deg": deg(float(np.percentile(mags, 25))),
                       "high_deg": deg(float(np.percentile(mags, 75))),
                       "rises_toward": _azimuth(gx, gy) if math.hypot(gx, gy) > fit.slope_tolerance else None,
                       "dsm_height": float(np.median(res["dsm"][pick])) - model.ground_z,
                       "defect": abs(pitchedness(mesh, fit.slope_tolerance) - pitchedness(dsm, fit.slope_tolerance))}
    return table


def _roof_edges(model: SurfaceModel, sid: str) -> list:
    feats = [f for f in model.features.values()
             if sid in f.surfaces and f.kind in ("ridge", "hip", "valley", "eave", "step_base")]
    return sorted(feats, key=lambda f: -f.length)


def localize_slope(model: SurfaceModel, building: dict, fit: FitParams, table: dict) -> list[Region]:
    total = sum(r["n"] for r in table.values())
    out = []
    for sid, r in table.items():
        if r["defect"] <= SLOPE_DEFECT or r["n"] < MIN_ERROR_SHARE * total:
            continue
        s = model.surfaces[sid]
        level = r["dsm_deg"] <= math.degrees(math.atan(fit.slope_tolerance))
        title = (f"{sid}: roof surface pitched {r['mesh_deg']:.1f} deg where the DSM is level" if level else
                 f"{sid}: roof surface at {r['mesh_deg']:.1f} deg where the DSM slopes {r['dsm_deg']:.0f} deg")
        lines = [model.describe_surface(sid),
                 f"{r['n']} DSM samples under it. Around each sample the DSM slopes {r['dsm_deg']:.1f} deg in the middle "
                 f"(half of the samples between {r['low_deg']:.1f} and {r['high_deg']:.1f} deg)"
                 + (f", rising toward {r['rises_toward']:.0f} deg" if r["rises_toward"] is not None else "")
                 + f"; the surface has {r['mesh_deg']:.1f} deg. A step or roof equipment under the surface is not a slope: "
                 "it does not show in these local slopes, but it tilts a plane fitted through all samples.",
                 f"Middle DSM height under it: {r['dsm_height']:.2f} m above ground."]
        feats = _roof_edges(model, sid)
        if feats:
            lines.append("Its edges:")
            lines += ["  " + model.describe_feature(f.id) for f in feats[:8]]
        out.append(Region(
            key=_key("roof_slope", s.centroid), regime="geometry", kind="roof_slope_off_dsm", severity=r["n"] * r["defect"],
            title=title, lines=lines,
            targets=[sid] + [f.id for f in feats[:8]] + [n for n in s.neighbors if n.startswith("R")],
            actions=["set_plane", "refit_plane", "set_edge_height"], faces=s.faces,
            edges=[e for f in feats[:8] for e in _ring_edges(f.vertices, f.closed)],
            labels={sid: s.centroid, **{f.id: tuple(model.V[f.vertices].mean(axis=0)) for f in feats[:4]}},
            bbox=_bbox(model.V[s.vertices])))
    return sorted(out, key=lambda r: -r.severity)


def localize_geometry(model: SurfaceModel, building: dict, th: GateThresholds, fit: FitParams) -> list[Region]:
    slopes = roof_slope_table(model, building, fit)
    slope_regions = localize_slope(model, building, fit, slopes)
    seen = sum(r["n"] for r in slopes.values())
    # The slope regions come first while the slope score itself fails (its defect above 1/9).
    slope_first = seen > 0 and sum(r["n"] * r["defect"] for r in slopes.values()) / seen > 1.0 / 9.0
    height_regions = _localize_height(model, building, th, fit, slopes)
    # One region per roof surface: where a surface is off in height too, its height region says both.
    both = {r.targets[0] for r in height_regions}
    regions = height_regions + [r for r in slope_regions if r.targets[0] not in both]
    if slope_first:
        weight = lambda r: slopes[r.targets[0]]["n"] * slopes[r.targets[0]]["defect"] if r.targets[0] in slopes else 0.0
        regions.sort(key=lambda r: -weight(r))          # stable: equal weights keep the height order
    return regions


def _localize_height(model: SurfaceModel, building: dict, th: GateThresholds, fit: FitParams, slopes: dict) -> list[Region]:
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
        if sid in slopes:
            sl = slopes[sid]
            if sl["defect"] > SLOPE_DEFECT:
                lines.append("Its slope is off too: a roof surface must be level where the DSM under it is level "
                             "and pitched where it slopes.")
            lines.append(f"Around each sample the DSM slopes {sl['dsm_deg']:.1f} deg in the middle (steps and roof equipment "
                         f"left out); the surface has {sl['mesh_deg']:.1f} deg.")
        feats = _roof_edges(model, sid)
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


LOCALIZERS = {"topology": localize_topology, "position": localize_position, "geometry": localize_geometry,
              "walls": localize_walls, "regularity": localize_regularity, "face budget": localize_faces}


def localize(regime: str, model: SurfaceModel, building: dict, th: GateThresholds = GateThresholds(),
             fit: FitParams = FitParams()) -> list[Region]:
    return LOCALIZERS[regime](model, building, th, fit)
