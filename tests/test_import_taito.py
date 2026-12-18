"""Taito over-256 kit importer on a synthetic L-shaped case with a measured DSM."""
import json
from pathlib import Path

import numpy as np
import pytest

PIL = pytest.importorskip("PIL")
from PIL import Image, TiffImagePlugin  # noqa: E402

from exception_agent.builder import build  # noqa: E402
from exception_agent.import_taito import import_taito_case  # noqa: E402
from exception_agent.mesh import Mesh  # noqa: E402

OFF = (-6349.0, -33800.0)
X0, Y0 = -5900.0, -30900.0  # EPSG:6677 SW corner of the L
L = [[0, 0], [20, 0], [20, 6], [6, 6], [6, 16], [0, 16]]


def geotiff(path: Path, arr: np.ndarray, west: float, north: float, px: float) -> None:
    ifd = TiffImagePlugin.ImageFileDirectory_v2()
    ifd[33922] = (0.0, 0.0, 0.0, west, north, 0.0)
    ifd.tagtype[33922] = 12
    ifd[33550] = (px, px, 0.0)
    ifd.tagtype[33550] = 12
    img = Image.fromarray(arr.astype(np.float32), "F") if arr.ndim == 2 else Image.fromarray(arr.astype(np.uint8), "RGB")
    img.save(path, tiffinfo=ifd)


def to_kit_obj(mesh: Mesh) -> Mesh:
    """EPSG (x, y, h) -> kit OBJ (x - off_e, h, y - off_n), faces reversed (mirror)."""
    return Mesh([(x - OFF[0], z, y - OFF[1]) for x, y, z in mesh.vertices], [(a, c, b) for a, b, c in mesh.faces])


@pytest.fixture
def kit(tmp_path):
    d = tmp_path / "kit" / "case01_test"
    d.mkdir(parents=True)
    world = [[x + X0, y + Y0] for x, y in L]
    flat = {"parts": [{"name": "main", "footprint": None, "eave_height": 8.0,
                       "roof": {"type": "flat", "rise": 0.0, "ridge_axis": None, "upslope_azimuth_deg": None}}]}
    gt = build(flat, world, 0.0)
    to_kit_obj(gt).write_obj(d / "gt_lod2.obj")
    to_kit_obj(gt).write_obj(d / "gen_imageonly.obj")
    (d / "meta.json").write_text(json.dumps({"case": "case01_test", "id": "1", "height_m": 8.0, "gt_height_m": 8.0,
                                             "dsm_ground_m": 10.0, "gt_obj_origin_epsg6677": list(OFF)}))
    (d / "footprint_lod2_regularized.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [world + [world[0]]]}}]}))
    # DSM window: L bbox + 5 m, 0.05 m pixels, row 0 = north; roof at ground + 7 m (DSM a bit low).
    px, west, north = 0.05, X0 - 5, Y0 + 16 + 5
    n_r, n_c = int(26 / px), int(30 / px)
    cx = west + (np.arange(n_c) + 0.5) * px - X0
    cy = north - (np.arange(n_r) + 0.5) * px - Y0
    gx, gy = np.meshgrid(cx, cy)
    inside = ((gx >= 0) & (gx <= 20) & (gy >= 0) & (gy <= 6)) | ((gx >= 0) & (gx <= 6) & (gy >= 0) & (gy <= 16))
    geotiff(d / "dsm.tif", np.where(inside, 17.0, 10.0), west, north, px)
    rgb = np.zeros((int(26 / 0.3), int(30 / 0.3), 3))
    rgb[..., 1] = 120
    geotiff(d / "image.tif", rgb, west, north, 0.3)
    return d


def test_taito_case_frames_and_heights(tmp_path, kit):
    e = import_taito_case(kit, tmp_path / "q")
    q = tmp_path / "q"
    assert e["dsm_source"] == "measured" and e["height_m"] == 8.0
    zs = [z for _, _, z in e["dsm_samples"]]
    assert zs and abs(np.median(zs) - 7.0) < 0.01  # DSM - ground
    # L in local frame (bbox centre (10, 8)): north-west arm covered, north-east empty.
    for ref in (e["_gt_mesh"], e["attempts"][0]["mesh_path"]):
        m = Mesh.read_obj(q / ref)
        v = np.asarray(m.vertices)
        assert sum(np.dot(v[a], np.cross(v[b], v[c])) for a, b, c in m.faces) > 0  # outward
        assert m.top_z_at(-7.0, 6.0) is not None and m.top_z_at(7.0, 6.0) is None
    assert all(not (x > -4 + 0.3 and y > -2 + 0.3) for x, y, _ in e["dsm_samples"])  # none in the empty NE
    for key in ("height_map_image", "roof_image"):
        assert (q / e["refs"][key]).read_bytes()[:4] == b"\x89PNG"


def test_taito_height_image_is_north_up(tmp_path, kit):
    e = import_taito_case(kit, tmp_path / "q")
    img = np.asarray(Image.open(tmp_path / "q" / e["refs"]["height_map_image"]))
    h, w = img.shape
    assert img[h // 5, w // 5] > 100      # north-west arm
    assert img[h // 5, 4 * w // 5] == 0   # north-east is empty
    assert img[4 * h // 5, 4 * w // 5] > 100  # south-east arm


def test_taito_start_mesh_from_the_plane_fitting_pipeline_replaces_the_generative_mesh(tmp_path, kit):
    start = tmp_path / "start"
    start.mkdir()
    flat = {"parts": [{"name": "main", "footprint": None, "eave_height": 9.0,
                       "roof": {"type": "flat", "rise": 0.0, "ridge_axis": None, "upslope_azimuth_deg": None}}]}
    local = build(flat, L, 0.0)                   # z up, origin at the SW corner of the L, base at z = 2
    Mesh([(x, y, z + 2.0) for x, y, z in local.vertices], local.faces).write_obj(start / "case01_test.obj")
    (start / "origins.json").write_text(json.dumps({"case01_test": [X0, Y0, 2.0]}))
    q = tmp_path / "q"
    e = import_taito_case(kit, q, start_meshes=start)
    assert e["attempts"] == [{"route": "PF", "mesh_path": "files/case01_test/start.obj"}]
    assert e["notes"]["start_mesh"] == "plane-fitting pipeline" and not (q / "files/case01_test/gen.obj").exists()
    m = Mesh.read_obj(q / e["attempts"][0]["mesh_path"])
    v = np.asarray(m.vertices)
    assert sum(np.dot(v[a], np.cross(v[b], v[c])) for a, b, c in m.faces) > 0           # outward, not mirrored
    assert m.top_z_at(-7.0, 6.0) == pytest.approx(9.0) and m.top_z_at(7.0, 6.0) is None  # same frame as the GT
    assert v[:, 2].min() == pytest.approx(0.0)
    with pytest.raises(FileNotFoundError):
        import_taito_case(kit, tmp_path / "q2", start_meshes=tmp_path / "nowhere")


def test_taito_courtyard_rings_are_kept_as_footprint_holes(tmp_path, kit):
    path = kit / "footprint_lod2_regularized.geojson"
    geo = json.loads(path.read_text())
    hole = [[X0 + 1, Y0 + 1], [X0 + 1, Y0 + 4], [X0 + 5, Y0 + 4], [X0 + 5, Y0 + 1], [X0 + 1, Y0 + 1]]
    geo["features"][0]["geometry"]["coordinates"].append(hole)
    path.write_text(json.dumps(geo))
    e = import_taito_case(kit, tmp_path / "q")
    assert e["notes"]["footprint_holes"] == 1 and len(e["footprint"]) == 6
    assert e["footprint_holes"] == [[[-9.0, -7.0], [-9.0, -4.0], [-5.0, -4.0], [-5.0, -7.0]]]
    assert not any(-9 < x < -5 and -7 < y < -4 for x, y, _ in e["dsm_samples"])      # no DSM sample in the courtyard


def test_the_dsm_grid_file_is_south_up_in_the_queue_frame(tmp_path, kit):
    e = import_taito_case(kit, tmp_path / "q")
    g = np.load(tmp_path / "q" / e["dsm_grid"])
    z, cell, x0, y0 = g["z"], float(g["cell"]), float(g["x0"]), float(g["y0"])
    assert cell == pytest.approx(0.05) and x0 == pytest.approx(-11.0, abs=0.06) and y0 == pytest.approx(-9.0, abs=0.06)

    def at(x, y):
        return float(z[int((y - y0) / cell), int((x - x0) / cell)])
    # local frame: the L's bounding box centre is the origin; the arm runs north along the west side
    assert at(-7.0, 6.0) == pytest.approx(7.0) and at(7.0, -6.0) == pytest.approx(7.0)
    assert at(7.0, 6.0) == pytest.approx(0.0)          # the empty north-east: ground


def test_the_roof_image_frame_places_the_picture_in_the_queue_frame(tmp_path, kit):
    e = import_taito_case(kit, tmp_path / "q")
    x_west, y_north, mpp = e["refs"]["roof_image_frame"]
    # the ortho starts 5 m west and north of the L's box; the crop keeps 3 m (15 %) of it, on whole 0.3 m pixels
    assert (x_west, y_north, mpp) == (pytest.approx(-13.2), pytest.approx(11.2), pytest.approx(0.1))
    with Image.open(tmp_path / "q" / e["refs"]["roof_image"]) as im:
        assert x_west + im.width * mpp == pytest.approx(13.2, abs=0.31)
