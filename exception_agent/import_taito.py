"""Convert Taito over-256 kit case folders (measured DSM) into queue entries.

    python -m exception_agent.import_taito <kit_dir> <queue_dir>

Each case folder holds meta.json, footprint_lod2_regularized.geojson (GT outline,
EPSG:6677), image.tif/.png (0.3 m ortho, north up), dsm.tif (0.05 m float32
GeoTIFF, absolute elevation, row 0 = north), gen_imageonly.obj (the mesh of the
GENERATIVE model, not of the plane-fitting pipeline) and gt_lod2.obj, both y-up
with EPSG x = obj x + off_e, EPSG y = obj z + off_n, height above the building
base = obj y (meta gt_obj_origin_epsg6677).

Starting mesh. The repair loop starts from the last entry of "attempts". By
default that is gen_imageonly.obj (route "AR"). With --start-meshes DIR it is
DIR/<case>.obj instead (route "PF", the plane-fitting pipeline): a z-up mesh in
metres, +x east, +y north, with DIR/origins.json = {"<case>": [e, n] or
[e, n, z0]}: vertex (x, y, z) stands at EPSG:6677 (e + x, n + y), z - z0 above
the building base (z0 = 0 when left out).

Frames. Queue entries use metres, +x east, +y north, z up, origin at the centre
of the footprint bounding box, ground_z 0 = the building base. (x, y, z)_obj ->
(x, z, y) is a mirror, so faces are reversed to keep the winding.

Heights the LLM sees come from the measured DSM: DSM - meta dsm_ground_m (the
kit's ground estimate), block-median to max(0.25 m, side / 256) like the kit's
convert.py, sampled on the same 128-px grid as import_cases. The DSM is not
shifted to fit the LoD2 model and sits about 1 m below the GT roof.
height_m is the GT model's height (this is the GT arm).

The DSM also goes to files/<case>/dsm_grid.npz at its native pixel size (z, row
0 = south; x0, y0 = the south-west corner in the queue frame; cell), heights
above the ground estimate. The validity test (valid.py) reads it: where a roof
surface ends is seen at 0.25 m and 0.05 m, not on the sample grid.

The footprint is the outer ring of the chosen outline (--footprint, default the
regularized GT outline). Courtyard rings go to "footprint_holes": the fit
measure and the position actions leave them open, the builder (rebuild_full)
ignores them. GT is used for the hidden scorer references only, as in
import_cases.
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from .import_cases import NDSM_SPAN_PX, top_heights
from .mesh import Mesh
from .render import write_gray_png

FOOTPRINTS = {"regularized": "footprint_lod2_regularized.geojson", "gt": "footprint_lod2.geojson",
              "extracted": "footprint_extracted.geojson"}
MIN_CELL_M, MAX_CELLS = 0.25, 256
GRID_MARGIN_M = 1.0     # the DSM grid file reaches this far beyond the footprint box
GRID_BLOCK_M = 0.25     # ... and starts on a block of this size (the validity test's coarse cell)


def _pil():
    try:
        from PIL import Image
    except ImportError as e:
        raise ImportError("the Taito importer needs Pillow: pip install pillow") from e
    return Image


def read_geotiff(path: Path):
    """Array with row 0 = north, west edge x, north edge y, pixel size (square)."""
    Image = _pil()
    im = Image.open(path)
    tie, scale = im.tag_v2[33922], im.tag_v2[33550]
    if abs(scale[0] - scale[1]) > 1e-9:
        raise ValueError(f"{path}: non-square pixels {scale[:2]}")
    return im, float(tie[3]), float(tie[4]), float(scale[0])


def inside_rings(rings: list[np.ndarray], x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Even-odd point-in-polygon over all rings (holes excluded)."""
    inside = np.zeros(x.shape, dtype=bool)
    for ring in rings:
        xa, ya = ring[:, 0], ring[:, 1]
        xb, yb = np.roll(xa, -1), np.roll(ya, -1)
        for x1, y1, x2, y2 in zip(xa, ya, xb, yb):
            if y1 == y2:
                continue
            cross = ((y1 > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1) / (y2 - y1) + x1)
            inside ^= cross
    return inside


def obj_to_local(path: Path, off_e: float, off_n: float, centre: np.ndarray) -> Mesh:
    m = Mesh.read_obj(path)
    return Mesh([(x + off_e - centre[0], z + off_n - centre[1], y) for x, y, z in m.vertices],
                [(a, c, b) for a, b, c in m.faces])  # mirror: reverse winding


def _ring(points) -> list[list[float]]:
    pts = [[round(float(x), 2), round(float(y), 2)] for x, y in points]
    while len(pts) > 1 and pts[0] == pts[-1]:
        pts.pop()
    return [p for i, p in enumerate(pts) if p != pts[i - 1]]


def start_mesh_to_local(start_dir: Path, name: str, centre: np.ndarray) -> Mesh:
    """DIR/<case>.obj (z up, metres) moved into the queue frame with DIR/origins.json."""
    path, origins = start_dir / f"{name}.obj", start_dir / "origins.json"
    if not path.is_file():
        raise FileNotFoundError(f"no starting mesh for {name}: {path}")
    if not origins.is_file():
        raise FileNotFoundError(f"{origins} is missing: it gives each mesh's origin in EPSG:6677")
    origin = json.loads(origins.read_text()).get(name)
    if origin is None or len(origin) not in (2, 3):
        raise ValueError(f"{origins} has no [e, n] or [e, n, z0] for {name}")
    e, n, z0 = float(origin[0]), float(origin[1]), float(origin[2]) if len(origin) == 3 else 0.0
    m = Mesh.read_obj(path)
    return Mesh([(x + e - centre[0], y + n - centre[1], z - z0) for x, y, z in m.vertices], list(m.faces))


def import_taito_case(case_dir: Path, queue_dir: Path, use_gt: bool = True, step_px: int = 3,
                      footprint: str = "regularized", start_meshes: Path | None = None) -> dict:
    meta = json.loads((case_dir / "meta.json").read_text())
    name = meta.get("case", case_dir.name)
    geom = json.loads((case_dir / FOOTPRINTS[footprint]).read_text())["features"][0]["geometry"]
    polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
    rings = max(polys, key=lambda p: len(p[0]))  # largest outer ring by vertex count
    rings = [np.asarray(r, dtype=float)[:, :2] for r in rings]
    outer = rings[0]
    lo, hi = outer.min(axis=0), outer.max(axis=0)
    centre = (lo + hi) / 2
    fp = _ring(outer - centre)
    holes = [h for h in (_ring(r - centre) for r in rings[1:]) if len(h) >= 3]

    files = queue_dir / "files" / name
    files.mkdir(parents=True, exist_ok=True)
    off_e, off_n = meta["gt_obj_origin_epsg6677"]
    if start_meshes is None:
        obj_to_local(case_dir / "gen_imageonly.obj", off_e, off_n, centre).write_obj(files / "gen.obj")
        attempt, start = {"route": "AR", "mesh_path": f"files/{name}/gen.obj"}, "generative model (gen_imageonly.obj)"
    else:
        start_mesh_to_local(Path(start_meshes), name, centre).write_obj(files / "start.obj")
        attempt, start = {"route": "PF", "mesh_path": f"files/{name}/start.obj"}, "plane-fitting pipeline"
    local_gt = obj_to_local(case_dir / "gt_lod2.obj", off_e, off_n, centre)

    # Same 128-px grid as import_cases, in array order (row 0 = south), local frame.
    res = float((hi - lo).max()) / NDSM_SPAN_PX
    full = (np.arange(128) + 0.5 - 64) * res
    gx, gy = np.meshgrid(full, full)
    ex, ny_ = gx + centre[0], gy + centre[1]  # EPSG:6677
    mask = inside_rings(rings, ex, ny_)

    # Measured DSM: block median like the kit's convert.py, then nearest block per grid point.
    im, west, north, px = read_geotiff(case_dir / "dsm.tif")
    dsm = np.asarray(im, dtype=np.float64)
    side = float((hi - lo).max())
    k = max(1, int(round(max(MIN_CELL_M, side / MAX_CELLS) / px)))
    nr, nc = dsm.shape[0] // k, dsm.shape[1] // k
    blocks = dsm[:nr * k, :nc * k].reshape(nr, k, nc, k).transpose(0, 2, 1, 3).reshape(nr, nc, k * k)
    h = np.nanmedian(blocks, axis=2) - float(meta["dsm_ground_m"])  # row 0 = north
    cell = k * px
    r = np.clip(((north - ny_) / cell).astype(int), 0, nr - 1)
    c = np.clip(((ex - west) / cell).astype(int), 0, nc - 1)
    covered = (ex >= west) & (ex < west + nc * cell) & (ny_ <= north) & (ny_ > north - nr * cell)
    grid = np.where(mask & covered, h[r, c], np.nan)

    # The DSM as a grid, for the validity test (valid.py): the native pixels over the footprint
    # box plus a margin, heights above the ground estimate, row 0 = south, local frame. The crop
    # starts on a GRID_BLOCK_M block counted from the raster's south-west corner, so the block
    # medians of the crop are the same cells as the plane-fitting pipeline's.
    kb = max(1, int(round(GRID_BLOCK_M / px)))
    up, south = dsm[::-1], north - dsm.shape[0] * px
    i0 = max(int(np.floor((lo[1] - GRID_MARGIN_M - south) / px)) // kb * kb, 0)
    j0 = max(int(np.floor((lo[0] - GRID_MARGIN_M - west) / px)) // kb * kb, 0)
    i1 = min(-(-int(np.ceil((hi[1] + GRID_MARGIN_M - south) / px)) // kb) * kb, dsm.shape[0] // kb * kb)
    j1 = min(-(-int(np.ceil((hi[0] + GRID_MARGIN_M - west) / px)) // kb) * kb, dsm.shape[1] // kb * kb)
    np.savez_compressed(files / "dsm_grid.npz", z=(up[i0:i1, j0:j1] - float(meta["dsm_ground_m"])).astype(np.float32),
                        cell=px, x0=west + j0 * px - centre[0], y0=south + i0 * px - centre[1])

    height = float(meta.get("gt_height_m", meta["height_m"]))
    img = np.where(np.isnan(grid), 0.0, 40 + 215 * np.clip(np.nan_to_num(grid), 0, height) / max(height, 1e-6))
    write_gray_png(np.flipud(img), files / "dsm_measured.png")  # image row 0 = north
    idx = np.arange(step_px // 2, 128, step_px)
    rows, cols = np.meshgrid(idx, idx)
    vals = grid[rows, cols]
    keep = ~np.isnan(vals)
    xs, ys = gx[rows, cols], gy[rows, cols]

    refs = {"height_map_image": f"files/{name}/dsm_measured.png"}
    # Roof image: the ortho cropped to the footprint bounding box + 15 %, north up.
    Image = _pil()
    ortho, owest, onorth, opx = read_geotiff(case_dir / "image.tif")
    m = 0.15 * side
    box = (int((lo[0] - m - owest) / opx), int((onorth - hi[1] - m) / opx),
           int(np.ceil((hi[0] + m - owest) / opx)), int(np.ceil((onorth - lo[1] + m) / opx)))
    box = (max(box[0], 0), max(box[1], 0), min(box[2], ortho.width), min(box[3], ortho.height))
    crop = ortho.convert("RGB").crop(box)
    crop.resize((crop.width * 3, crop.height * 3), Image.NEAREST).save(files / "roof.png")
    refs["roof_image"] = f"files/{name}/roof.png"
    # where that picture lies in the queue frame: x of its west edge, y of its north edge, metres per pixel
    refs["roof_image_frame"] = [round(owest + box[0] * opx - centre[0], 4), round(onorth - box[1] * opx - centre[1], 4),
                                round(opx / 3, 6)]

    entry = {
        "id": name, "source_id": meta.get("id"), "footprint": fp, "footprint_holes": holes, "ground_z": 0.0,
        "height_m": round(height, 2), "height_source": "ground-truth model",
        "dsm_label": "Measured DSM (height above estimated ground)",
        "height_map_label": "Measured DSM height map", "dsm_source": "measured",
        "dsm_samples": [[round(float(x), 2), round(float(y), 2), round(float(z), 2)]
                        for x, y, z in zip(xs[keep], ys[keep], vals[keep])],
        "refs": refs,
        "dsm_grid": f"files/{name}/dsm_grid.npz",
        "attempts": [attempt],
        "notes": {"kit": "taito_over256", "footprint": footprint, "footprint_vertices": len(fp),
                  "footprint_holes": len(holes), "start_mesh": start, "dsm_block_m": round(cell, 3)},
    }
    if use_gt:
        tops = top_heights(local_gt, xs, ys)
        entry["_stub_reference"] = [[round(float(x), 2), round(float(y), 2), round(float(z), 2)]
                                    for x, y, z in zip(xs.ravel(), ys.ravel(), tops.ravel()) if np.isfinite(z)]
        local_gt.write_obj(files / "gt.obj")
        entry["_gt_mesh"] = f"files/{name}/gt.obj"
    (queue_dir / f"{name}.json").write_text(json.dumps(entry) + "\n")
    return entry


def find_kit_cases(kit_dir: Path) -> list[Path]:
    return sorted(d for d in kit_dir.iterdir() if (d / "meta.json").is_file() and (d / "dsm.tif").is_file())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("kit_dir", type=Path)
    p.add_argument("queue_dir", type=Path)
    p.add_argument("--footprint", choices=list(FOOTPRINTS), default="regularized")
    p.add_argument("--start-meshes", type=Path,
                   help="directory of <case>.obj starting meshes + origins.json (plane-fitting pipeline)")
    p.add_argument("--no-gt", action="store_true")
    a = p.parse_args()
    cases = find_kit_cases(a.kit_dir)
    for d in cases:
        e = import_taito_case(d, a.queue_dir, use_gt=not a.no_gt, footprint=a.footprint,
                              start_meshes=a.start_meshes)
        print(f"{e['id']}: {len(e['footprint'])} footprint vertices, {len(e['dsm_samples'])} DSM samples, "
              f"{e['notes']['footprint_holes']} courtyards, start mesh: {e['notes']['start_mesh']}")
    print(f"{len(cases)} cases -> {a.queue_dir}")


if __name__ == "__main__":
    main()
