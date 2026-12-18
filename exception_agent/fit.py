"""GT-free fit of a mesh to its own inputs: the footprint (position) and the DSM (geometry).

BMQI's intrinsic sub-scores (q_topo, q_topoR, q_semantic, q_reg) say nothing about where the
building stands or how high its roof is: q_position, q_cubic and q_geoR need the reference
mesh. These two measures take BMQI's own formulas and put an input in the place of the
reference, so they sit on the same scale, q = (1 - d) / (1 + d) with d a defect share:

  q_fitP   position, mesh against the footprint polygon (BMQI q_position with the footprint as
           the reference outline). The lower of
             area      d = |P xor F| / (|P| + |F|), P the plan outline of the mesh
             boundary  d = largest distance from a part of one outline that lies outside the
                       other to the other outline / plan width of the footprint
                       (2 * area / perimeter of its convex hull), clipped at 1
  q_fitH   geometry, roof against the DSM, measured against a flat box:
             E = mean over the DSM samples the mesh covers of |mesh top - DSM|
             B = the same mean for a flat roof at the median DSM height (the error of a box that
                 knows the height of the building and nothing of its roof), at least
                 `min_flat_error_m`
             d = (E / B) / (9 * flat_share_pass), clipped at 1
           so the score is 0.8, the pass mark, when the mesh leaves `flat_share_pass` (65 %) of
           the error of the flat box, and a flat box on a roof with relief scores 0.69. On the
           12 Taito cases the GT meshes leave 11 to 51 %, the pipeline meshes 42 to 250 %.
           A height error divided by the building height, as in a first version, let a flat box
           pass on a tall building; RMS let a few samples at walls and roof equipment decide.
           A sample counts where the top face above it faces up; a face seen from behind
           (the floor through a hole, an inverted roof) is a topology defect, not a height.
           Before that, one vertical offset per building is removed (prefit_dsm): the DSM is
           a height above a ground estimate, the mesh stands on its own base, and a constant
           between the two is the terrain, not the roof. The repair loop fits it once, on the
           starting mesh, and keeps it for every later step, so all candidates of a building
           are scored against the same heights.
           `dsm_tolerance_m` (default 0) is taken off every difference first, in E and in B.
           Samples the mesh does not cover are left to q_fitP, as BMQI leaves missing roof to
           q_position.

Both are computed from inputs the LLM also sees. With predicted inputs they reward copying
the predictor's errors; that needs confidence weights and is not handled here.
"""
import math
from dataclasses import dataclass

import numpy as np

from .mesh import Mesh


@dataclass(frozen=True)
class FitParams:
    dsm_tolerance_m: float = 0.0   # height difference a DSM sample may have at no cost (after the offset pre-fit)
    flat_share_pass: float = 0.65  # q_fitH passes when the mesh leaves this share of a flat box's height error
    min_flat_error_m: float = 0.25 # floor of the flat box's error: DSM noise on a roof that is flat
    min_part_m2: float = 0.05      # outline parts below this area are rounding, not defects
    boundary_step_m: float = 0.25  # spacing of the points the boundary distance is measured at
    dsm_offset: str = "fit"        # "fit": remove one vertical offset per building first; "none": use the DSM as given
    min_offset_samples: int = 20   # fewer covered samples than this (or than a tenth of all): no offset is fitted


def score_from_defect(d: float) -> float:
    """BMQI's one map from a defect share to a score."""
    d = min(max(float(d), 0.0), 1.0)
    return (1.0 - d) / (1.0 + d)


def soft_min(values, beta: float = 30.0) -> float:
    """BMQI's index over sub-scores: the soft minimum (close to the worst one)."""
    q = [float(v) for v in values]
    low = min(q)
    return float(low - math.log(math.fsum(math.exp(-beta * (v - low)) for v in q) / len(q)) / beta)


# --- roof heights ---------------------------------------------------------------------------

def top_surface(mesh: Mesh, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Highest mesh surface above each (x, y): heights (NaN where the mesh does not cover the
    point) and the face that carries it (-1 there). Same rule as Mesh.top_z_at, vectorised."""
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    z = np.full(len(xy), np.nan)
    face = np.full(len(xy), -1)
    if not mesh.faces or not len(xy):
        return z, face
    V = np.asarray(mesh.vertices, dtype=float)
    F = np.asarray(mesh.faces, dtype=np.int64)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    det = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    ok = np.abs(det) > 1e-12                       # vertical or degenerate in plan view
    a, b, c, det, index = a[ok], b[ok], c[ok], det[ok], np.flatnonzero(ok)
    if not len(index):
        return z, face
    px, py = xy[:, 0][:, None], xy[:, 1][:, None]
    l1 = ((b[:, 1] - c[:, 1]) * (px - c[:, 0]) + (c[:, 0] - b[:, 0]) * (py - c[:, 1])) / det
    l2 = ((c[:, 1] - a[:, 1]) * (px - c[:, 0]) + (a[:, 0] - c[:, 0]) * (py - c[:, 1])) / det
    l3 = 1.0 - l1 - l2
    height = np.where((l1 >= -1e-9) & (l2 >= -1e-9) & (l3 >= -1e-9),
                      l1 * a[:, 2] + l2 * b[:, 2] + l3 * c[:, 2], -np.inf)
    best = height.argmax(axis=1)
    top = height[np.arange(len(xy)), best]
    hit = np.isfinite(top)
    z[hit], face[hit] = top[hit], index[best[hit]]
    return z, face


def dsm_residuals(mesh: Mesh, building: dict) -> dict | None:
    """Per DSM sample: mesh top minus DSM. None when the building has no DSM samples."""
    samples = np.asarray(building.get("dsm_samples") or [], dtype=float).reshape(-1, 3)
    if not len(samples):
        return None
    top, face = top_surface(mesh, samples[:, :2])
    # A top face seen from behind is the inside of the building showing through a hole, or an
    # inverted roof face: that is topology, not a roof height.
    V, F = np.asarray(mesh.vertices, dtype=float), np.asarray(mesh.faces, dtype=np.int64).reshape(-1, 3)
    up = np.zeros(len(F), dtype=bool)
    if len(F):
        a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        up = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]) > 0
    covered = np.isfinite(top) & np.where(face >= 0, up[np.clip(face, 0, None)] if len(F) else False, False)
    return {"xy": samples[:, :2], "dsm": samples[:, 2], "top": top, "face": face,
            "diff": top - samples[:, 2], "covered": covered}


def vertical_offset(mesh: Mesh, building: dict, params: "FitParams") -> tuple[float, dict]:
    """One vertical offset between a mesh and the DSM of its building: the median of
    (mesh top - DSM) over the samples the mesh covers. The DSM is a height above a ground
    estimate and the mesh stands on its own base, so the two can differ by a constant (the
    terrain offset) that is no roof defect. 0 when too few samples are covered to tell."""
    res = dsm_residuals(mesh, building)
    if res is None:
        return 0.0, {"offset_m": 0.0, "reason": "no DSM samples"}
    diff = res["diff"][res["covered"]]
    need = max(params.min_offset_samples, len(res["covered"]) // 10)
    if len(diff) < need:
        return 0.0, {"offset_m": 0.0, "covered": int(len(diff)), "reason": f"fewer than {need} covered samples"}
    off = float(np.median(diff))
    rest = diff - off
    return off, {"offset_m": round(off, 3), "covered": int(len(diff)),
                 "rmse_before_m": round(float(np.sqrt((diff ** 2).mean())), 3),
                 "rmse_after_m": round(float(np.sqrt((rest ** 2).mean())), 3)}


def prefit_dsm(mesh: Mesh | None, building: dict, params: "FitParams") -> tuple[dict, dict]:
    """The building with its DSM moved into the frame of `mesh`: every DSM height (and
    height_m) shifted by the vertical offset. Everything after this, the fit score, the
    localizer, refit_plane and the prompt, then reads the same shifted heights. The entry
    itself is not changed. With params.dsm_offset "none", or no mesh, nothing moves."""
    if mesh is None or params.dsm_offset != "fit" or "dsm_offset_m" in building:
        return building, {"offset_m": float(building.get("dsm_offset_m", 0.0)), "reason": "not fitted"}
    off, info = vertical_offset(mesh, building, params)
    out = dict(building)
    out["dsm_offset_m"] = round(off, 3)
    if off:
        out["dsm_samples"] = [[s[0], s[1], s[2] + off] for s in building.get("dsm_samples") or []]
        if isinstance(building.get("height_m"), (int, float)):
            out["height_m"] = round(building["height_m"] + off, 2)
    return out, info


def building_height(building: dict) -> float:
    """Height of the building in its DSM: 98th percentile above the ground, at least 1 m."""
    z = np.asarray([s[2] for s in building.get("dsm_samples") or []], dtype=float) - building["ground_z"]
    return max(float(np.percentile(z, 98)) if len(z) else 0.0, 1.0)


def fit_height(mesh: Mesh, building: dict, params: FitParams = FitParams()) -> tuple[float | None, dict]:
    res = dsm_residuals(mesh, building)
    if res is None:
        return None, {"reason": "no DSM samples"}
    diff = res["diff"][res["covered"]]
    data = {"samples": int(len(res["covered"])), "covered": int(res["covered"].sum()),
            "tolerance_m": params.dsm_tolerance_m, "offset_m": float(building.get("dsm_offset_m", 0.0)), "height_m": round(building_height(building), 2)}
    if not len(diff):
        return None, {**data, "reason": "no roof face above any DSM sample"}
    excess = np.maximum(np.abs(diff) - params.dsm_tolerance_m, 0.0)
    z = res["dsm"][res["covered"]]
    flat = max(float(np.maximum(np.abs(z - np.median(z)) - params.dsm_tolerance_m, 0.0).mean()), params.min_flat_error_m)
    share = float(excess.mean()) / flat
    data.update(mean_m=round(float(diff.mean()), 3), rmse_m=round(float(np.sqrt((diff ** 2).mean())), 3),
                excess_rms_m=round(float(np.sqrt((excess ** 2).mean())), 3), excess_mean_m=round(float(excess.mean()), 3),
                flat_box_m=round(flat, 3), share_of_flat_box=round(share, 3))
    return score_from_defect(share / (9.0 * params.flat_share_pass)), data


# --- roof type ----------------------------------------------------------------------------------

TYPE_TOLERANCE = 0.01     # rise over run up to which a roof face is level (BMQI's roof type tolerance)


def pitchedness(slope: float, tolerance: float = TYPE_TOLERANCE) -> float:
    """Share of a slope (rise over run) above the tolerance: 0 for a level face, toward 1 for a steep one."""
    return max(slope - tolerance, 0.0) / slope if slope > 0 else 0.0


def _pitched_at(mesh: Mesh, xy: np.ndarray):
    """Per point: pitchedness of the top face (NaN where no up-facing face covers it), its height, its face."""
    z, face = top_surface(mesh, xy)
    W, F = np.asarray(mesh.vertices, dtype=float), np.asarray(mesh.faces, dtype=np.int64).reshape(-1, 3)
    n = np.cross(W[F[:, 1]] - W[F[:, 0]], W[F[:, 2]] - W[F[:, 0]])
    slope = np.hypot(n[:, 0], n[:, 1]) / np.maximum(np.abs(n[:, 2]), 1e-12)
    p = np.where(slope > 0, np.maximum(slope - TYPE_TOLERANCE, 0.0) / np.maximum(slope, 1e-12), 0.0)
    f = np.clip(face, 0, None)
    ok = (face >= 0) & (n[f, 2] > 0)
    return np.where(ok, p[f], np.nan), z, np.where(ok, face, -1)


def roof_type_change(before: Mesh, after: Mesh, points: int = 2500) -> float:
    """Share of the roof whose type differs between two meshes: at grid points both cover, the
    mean difference in pitchedness of the top face (level against pitched, not the height)."""
    if not before.faces or not after.faces:
        return 0.0
    V = np.asarray(before.vertices, dtype=float)
    lo, hi = V[:, :2].min(axis=0), V[:, :2].max(axis=0)
    step = max(float(np.sqrt(max(float(np.prod(hi - lo)), 1e-9) / points)), 0.05)
    xs, ys = np.arange(lo[0] + step / 2, hi[0], step), np.arange(lo[1] + step / 2, hi[1], step)
    xy = np.array([(x, y) for x in xs for y in ys], dtype=float).reshape(-1, 2)
    a, b = _pitched_at(before, xy)[0], _pitched_at(after, xy)[0]
    both = np.isfinite(a) & np.isfinite(b)
    return float(np.abs(a[both] - b[both]).mean()) if both.any() else 0.0


MIN_EVIDENCE_SAMPLES = 6


def roof_type_evidence(before: Mesh, after: Mesh, building: dict) -> dict | None:
    """What the DSM says about a change of roof type: over the DSM samples where the top face
    turned from level to pitched or back, the mean height error before and after. A level
    surface is taken at its best height (the middle of its samples), so that a level roof which
    merely stood too low does not make any tilt look like a gain. None without enough samples."""
    samples = np.asarray(building.get("dsm_samples") or [], dtype=float).reshape(-1, 3)
    if len(samples) < MIN_EVIDENCE_SAMPLES or not before.faces or not after.faces:
        return None
    (pa, za, fa), (pb, zb, _) = _pitched_at(before, samples[:, :2]), _pitched_at(after, samples[:, :2])
    turned = np.isfinite(pa) & np.isfinite(pb) & (np.abs(pa - pb) > 0.2)
    if int(turned.sum()) < MIN_EVIDENCE_SAMPLES:
        return None
    z = samples[:, 2]
    err_before = np.abs(za - z)
    V, F = np.asarray(before.vertices, dtype=float), np.asarray(before.faces, dtype=np.int64).reshape(-1, 3)
    for key in {round(float(za[i]), 1) for i in np.flatnonzero(turned & (pa == 0.0))}:
        # one level surface of the mesh before: every turned sample under a level face at this height
        group = turned & (pa == 0.0) & (np.round(za, 1) == key)
        err_before[group] = np.minimum(err_before[group].mean(), np.abs(z[group] - np.median(z[group])).mean())
    return {"samples": int(turned.sum()), "before_m": float(err_before[turned].mean()),
            "after_m": float(np.abs(zb - z)[turned].mean())}


# --- plan position --------------------------------------------------------------------------

def _shapely():
    try:
        import shapely
    except ImportError as e:
        raise ImportError("the footprint fit needs shapely (a dependency of bmqi): pip install shapely") from e
    return shapely


def plan_outline(mesh: Mesh, grid: float = 1e-4):
    """Plan region the mesh covers seen from above: the union of its plan triangles."""
    shapely = _shapely()
    if not mesh.faces:
        return shapely.MultiPolygon()
    V = np.asarray(mesh.vertices, dtype=float)
    tri = shapely.polygons(np.round(V[np.asarray(mesh.faces, dtype=np.int64)][:, :, :2] / grid) * grid)
    tri = shapely.set_precision(tri[shapely.is_valid(tri)], grid)
    tri = tri[~shapely.is_empty(tri) & (shapely.get_type_id(tri) == shapely.GeometryType.POLYGON)]
    if not len(tri):
        return shapely.MultiPolygon()
    return shapely.union_all(tri, grid_size=grid)


def footprint_polygon(building: dict, grid: float = 1e-4):
    shapely = _shapely()
    ring = lambda pts: [(float(x), float(y)) for x, y in pts]
    holes = [ring(h) for h in building.get("footprint_holes") or [] if len(h) >= 3]     # courtyards
    poly = shapely.make_valid(shapely.Polygon(ring(building["footprint"]), holes))
    if poly.geom_type != "Polygon":       # make_valid split it: keep the largest piece
        poly = max((g for g in shapely.get_parts(poly) if g.geom_type == "Polygon"), key=lambda g: g.area)
    return shapely.set_precision(poly, grid)


def outline_parts(mesh: Mesh, building: dict, params: FitParams = FitParams()):
    """(plan outline, footprint, parts of the footprint the mesh does not cover, parts of the
    mesh outside the footprint), the parts as lists of polygons above the rounding area."""
    shapely = _shapely()
    plan, fp = plan_outline(mesh), footprint_polygon(building)

    def parts(a, b):
        diff = shapely.difference(a, b, grid_size=1e-4)
        return [p for p in shapely.get_parts(diff)
                if p.geom_type == "Polygon" and p.area > params.min_part_m2]

    return plan, fp, parts(fp, plan), parts(plan, fp)


def _farthest(part, other_boundary, step: float) -> float:
    shapely = _shapely()
    line = shapely.segmentize(part.boundary, step)
    pts = shapely.points(shapely.get_coordinates(line))
    return float(shapely.distance(pts, other_boundary).max()) if len(pts) else 0.0


def fit_position(mesh: Mesh, building: dict, params: FitParams = FitParams()) -> tuple[float, dict]:
    shapely = _shapely()
    plan, fp, missing, outside = outline_parts(mesh, building, params)
    data = {"footprint_m2": round(fp.area, 2), "mesh_plan_m2": round(plan.area, 2)}
    if not fp.area > 0:
        return 0.0, {**data, "reason": "footprint has no area"}
    if not plan.area > 0:
        return 0.0, data
    apart = shapely.symmetric_difference(plan, fp, grid_size=1e-4).area
    d_area = apart / (plan.area + fp.area)
    width = 2.0 * fp.area / fp.convex_hull.length
    far = max([_farthest(p, plan.boundary, params.boundary_step_m) for p in missing]
              + [_farthest(p, fp.boundary, params.boundary_step_m) for p in outside] + [0.0])
    d_boundary = min(far / width, 1.0)
    data.update(uncovered_m2=round(sum(p.area for p in missing), 2), outside_m2=round(sum(p.area for p in outside), 2),
                iou=round(1.0 - 2 * apart / (plan.area + fp.area + apart), 3) if plan.area + fp.area + apart > 0 else 0.0,
                boundary_m=round(far, 2), plan_width_m=round(width, 2),
                q_area=round(score_from_defect(d_area), 4), q_boundary=round(score_from_defect(d_boundary), 4))
    return min(score_from_defect(d_area), score_from_defect(d_boundary)), data
