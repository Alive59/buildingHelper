"""Convert gen-model case folders into queue entries.

    python -m exception_agent.import_cases <cases_dir> <queue_dir>

Each case folder holds meta.json, footprint.geojson, crop_model.png,
ndsm_pred.npy/.png, ship_gen.obj (the failed generation) and gt_lod2.obj.

Frames. Queue entries use metres, +x east, +y north, z up, origin at the centre
of the footprint bounding box. The OBJ files are y-up with z = +north and a
tile offset, recovered here by matching the GT bounding box to the footprint.
ndsm_pred is 128 x 128 with row 0 at the SOUTH edge (array order, not image
order), the longer bounding-box side spanning 122 px; its values in [-1, 1]
are read as (v + 1) / 2 * height_m. The height-map image given to the LLM is
re-drawn from it north up. Checked on the 12 reference cases against the
footprint, which is the only input in true orientation by construction: GT
plan IoU 0.96-1.00 and nDSM samples 96-100 % inside (2026-12-11). Before
337dee0+1 the meshes and the nDSM were both mirrored north-south.

By default GT is used only for the hidden scorer references the LLM never sees:
`_stub_reference` (height samples, placeholder scorer) and `_gt_mesh` (the GT
mesh in the local frame, BMQI). Pass --no-gt to leave both out.

--dsm gt is the GT-DSM arm: the LLM's height inputs (height samples, height
map image, building height) come from the GT roof surface instead of
ndsm_pred, sampled on the same pixel grid, and are labelled as ground truth.
The footprint and the roof image do not change.
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from .mesh import Mesh
from .render import write_gray_png

NDSM_SPAN_PX = 122.0
DSM_SOURCES = ("pred", "gt")


def top_heights(mesh: Mesh, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Highest surface z over each (x, y), NaN where the mesh does not cover it (vectorized top_z_at)."""
    v = np.asarray(mesh.vertices, dtype=float)
    best = np.full(xs.shape, -np.inf)
    for a, b, c in mesh.faces:
        (x1, y1, z1), (x2, y2, z2), (x3, y3, z3) = v[a], v[b], v[c]
        det = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3)
        if abs(det) < 1e-12:
            continue
        l1 = ((y2 - y3) * (xs - x3) + (x3 - x2) * (ys - y3)) / det
        l2 = ((y3 - y1) * (xs - x3) + (x1 - x3) * (ys - y3)) / det
        l3 = 1.0 - l1 - l2
        z = l1 * z1 + l2 * z2 + l3 * z3
        inside = (l1 >= -1e-9) & (l2 >= -1e-9) & (l3 >= -1e-9)
        best = np.where(inside & (z > best), z, best)
    return np.where(np.isfinite(best), best, np.nan)


def import_case(case_dir: Path, queue_dir: Path, use_gt: bool = True, step_px: int = 3,
                dsm: str = "pred") -> dict:
    if dsm not in DSM_SOURCES:
        raise ValueError(f"dsm must be one of {DSM_SOURCES}, got {dsm!r}")
    meta = json.loads((case_dir / "meta.json").read_text())
    name = meta.get("case", case_dir.name)
    rings = json.loads((case_dir / "footprint.geojson").read_text())[
        "features"][0]["geometry"]["coordinates"][0]
    ring = np.asarray(rings[0], dtype=float)[:, :2]
    lo, hi = ring.min(axis=0), ring.max(axis=0)
    centre = (lo + hi) / 2
    pts = [[round(float(x), 2), round(float(y), 2)] for x, y in ring - centre]
    while len(pts) > 1 and pts[0] == pts[-1]:
        pts.pop()
    footprint = [p for i, p in enumerate(pts) if p != pts[i - 1]]

    files = queue_dir / "files" / name
    files.mkdir(parents=True, exist_ok=True)
    gt = Mesh.read_obj(case_dir / "gt_lod2.obj")
    gv = np.asarray(gt.vertices)
    off_x, off_z = lo[0] - gv[:, 0].min(), lo[1] - gv[:, 2].min()

    def to_local(mesh: Mesh) -> Mesh:
        return Mesh([(x + off_x - centre[0], z + off_z - centre[1], y) for x, y, z in mesh.vertices],
                    [(a, c, b) for a, b, c in mesh.faces])  # (x, z, y) is a mirror: keep winding outward

    to_local(Mesh.read_obj(case_dir / "ship_gen.obj")).write_obj(files / "gen.obj")
    local_gt = to_local(gt)
    refs = {}
    if (case_dir / "crop_model.png").is_file():  # roof image, north up
        shutil.copy(case_dir / "crop_model.png", files / "crop_model.png")
        refs["roof_image"] = f"files/{name}/crop_model.png"

    # Sample points on the nDSM pixel grid, in the local frame (array row 0 = south).
    res = float((hi - lo).max()) / NDSM_SPAN_PX
    idx = np.arange(step_px // 2, 128, step_px)
    cols, rows = np.meshgrid(idx, idx)
    xs, ys = (cols + 0.5 - 64) * res, (rows + 0.5 - 64) * res

    if dsm == "gt":
        # GT roof surface on the full 128 px grid (image) and on the sample grid (text);
        # heights above the queue's ground_z = 0, the same frame the gate scores in.
        full = np.arange(128)
        gx, gy = np.meshgrid((full + 0.5 - 64) * res, (full + 0.5 - 64) * res)
        grid = top_heights(local_gt, gx, gy)
        height = float(np.nanmax(grid)) if np.isfinite(grid).any() else float(meta["height_m"])
        img = np.where(np.isnan(grid), 0.0, 40 + 215 * np.clip(np.nan_to_num(grid), 0, None) / max(height, 1e-6))
        write_gray_png(np.flipud(img), files / "dsm_gt.png")  # image row 0 = north
        refs["height_map_image"] = f"files/{name}/dsm_gt.png"
        vals = grid[rows, cols]
        inside = ~np.isnan(vals)
        height_source, dsm_label = "ground-truth model", "Ground-truth height map"
    else:
        height = float(meta["height_m"])
        ndsm = np.load(case_dir / "ndsm_pred.npy", allow_pickle=False)
        inside = ndsm[rows, cols] > -0.99
        vals = (ndsm[rows, cols] + 1) / 2 * height
        img = np.where(ndsm > -0.99, 40 + 215 * (np.clip(ndsm, -1, 1) + 1) / 2, 0.0)
        write_gray_png(np.flipud(img), files / "ndsm_pred_northup.png")
        refs["height_map_image"] = f"files/{name}/ndsm_pred_northup.png"
        height_source, dsm_label = "prediction", "Predicted height map"
    entry = {
        "id": name, "source_id": meta.get("id"), "footprint": footprint, "ground_z": 0.0,
        "height_m": round(height, 2), "height_source": height_source,
        "dsm_label": dsm_label + (" (not ground truth)" if dsm == "pred" else ""),
        "height_map_label": dsm_label, "dsm_source": dsm,
        "dsm_samples": [[round(float(x), 2), round(float(y), 2), round(float(z), 2)]
                        for x, y, z in zip(xs[inside], ys[inside], vals[inside])],
        "refs": refs,
        "attempts": [{"route": "AR", "mesh_path": f"files/{name}/gen.obj"}],
        "notes": {"footprint_vertices": len(footprint), "footprint_holes_dropped": len(rings) - 1},
    }
    if use_gt:
        tops = [(x, y, local_gt.top_z_at(float(x), float(y))) for x, y in zip(xs.ravel(), ys.ravel())]
        entry["_stub_reference"] = [[round(float(x), 2), round(float(y), 2), round(z, 2)]
                                    for x, y, z in tops if z is not None]
        local_gt.write_obj(files / "gt.obj")
        entry["_gt_mesh"] = f"files/{name}/gt.obj"
    (queue_dir / f"{name}.json").write_text(json.dumps(entry) + "\n")
    return entry


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("cases_dir", type=Path)
    p.add_argument("queue_dir", type=Path)
    p.add_argument("--no-gt", action="store_true", help="do not derive the hidden scorer reference from GT")
    p.add_argument("--dsm", choices=DSM_SOURCES, default="pred",
                   help="height inputs the LLM sees: pred (ndsm_pred) or gt (GT roof surface)")
    a = p.parse_args()
    cases = sorted(d for d in a.cases_dir.iterdir() if (d / "meta.json").is_file())
    for d in cases:
        e = import_case(d, a.queue_dir, use_gt=not a.no_gt, dsm=a.dsm)
        print(f"{e['id']}: {len(e['footprint'])} footprint vertices, {len(e['dsm_samples'])} height samples")
    print(f"{len(cases)} cases -> {a.queue_dir}")


if __name__ == "__main__":
    main()
