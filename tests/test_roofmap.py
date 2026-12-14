"""The 2.5D roof map: a mesh comes back as the same roof, and cut / replane give closed solids."""
import numpy as np
import pytest

from exception_agent.builder import build
from exception_agent.roofmap import RoofMap, RoofMapError, level
from exception_agent.surfaces import build_model

shapely = pytest.importorskip("shapely")

FP = [[0, 0], [10, 0], [10, 6], [0, 6]]
L_FP = [[0, 0], [20, 0], [20, 6], [6, 6], [6, 16], [0, 16]]


def spec(kind, rise=0.0, eave=5.0):
    return {"parts": [{"name": "a", "footprint": None, "eave_height": eave, "roof": {
        "type": kind, "rise": rise, "ridge_axis": "long" if kind in ("gable", "hip") else None,
        "upslope_azimuth_deg": None}}]}


def sound(mesh) -> None:
    m = build_model(mesh, 0.0)
    assert not m.holes and not m.nonmanifold_edges and not m.degenerate_faces
    assert not any(s.inverted_faces for s in m.surfaces.values())
    assert len(m.components) == 1


def tops(mesh, pts):
    return np.array([mesh.top_z_at(x, y) for x, y in pts])


@pytest.mark.parametrize("kind,rise", [("flat", 0.0), ("gable", 2.0), ("hip", 2.0), ("shed", 1.5)])
def test_a_builder_roof_comes_back_as_the_same_roof(kind, rise):
    src = build(spec(kind, rise), FP, 0.0)
    out = RoofMap.from_model(build_model(src, 0.0)).to_mesh()
    sound(out)
    pts = [(x, y) for x in np.linspace(0.2, 9.8, 25) for y in np.linspace(0.2, 5.8, 15)]
    assert np.abs(tops(out, pts) - tops(src, pts)).max() < 1e-3


def test_a_level_part_cut_across_a_ridge_stands_at_its_height_and_the_rest_keeps_its_planes():
    src = build(spec("gable", 2.0), FP, 0.0)
    rm = RoofMap.from_model(build_model(src, 0.0))
    new = rm.cut(shapely.box(2, 1, 5, 4.5), level(3.0), "T1")
    assert new.id == "T1" and new.polygon.area == pytest.approx(10.5, abs=1e-3)
    out = rm.to_mesh()
    sound(out)
    assert out.top_z_at(3, 2) == pytest.approx(3.0, abs=1e-3)
    outside = [(8, 2), (8, 4), (1, 3), (5.5, 3)]
    assert np.abs(tops(out, outside) - tops(src, outside)).max() < 1e-3


def test_a_sloped_part_through_the_outline_is_clipped_to_the_roof():
    src = build(spec("gable", 2.0), FP, 0.0)
    rm = RoofMap.from_model(build_model(src, 0.0))
    new = rm.cut(shapely.box(-1, -1, 3, 7), (0.0, 0.3, 4.0))
    assert new.polygon.area == pytest.approx(18.0, abs=1e-3)       # only the 3 x 6 m on the roof
    out = rm.to_mesh()
    sound(out)
    assert out.top_z_at(1, 5) == pytest.approx(5.5, abs=1e-3)
    assert rm.plan().area == pytest.approx(60.0, abs=1e-3)


def test_a_raised_block_and_a_new_plane_on_an_l_shaped_roof():
    src = build(spec("flat"), L_FP, 0.0)
    rm = RoofMap.from_model(build_model(src, 0.0))
    rm.cut(shapely.box(4, 4, 9, 9), level(7.5))
    first = next(c for c in rm.cells if c.source)
    rm.replane(first.source, (0.05, 0.0, 5.0))
    out = rm.to_mesh()
    sound(out)
    assert out.top_z_at(5, 5) == pytest.approx(7.5, abs=1e-3)
    assert out.top_z_at(18, 3) == pytest.approx(5.9, abs=1e-3)


def test_a_scrap_left_by_a_cut_goes_with_the_part():
    src = build(spec("flat"), FP, 0.0)
    rm = RoofMap.from_model(build_model(src, 0.0))
    new = rm.cut(shapely.box(0.02, 0, 4, 6), level(3.0))       # leaves a 2 cm strip along the west wall
    assert new.polygon.area == pytest.approx(24.0, abs=1e-3)
    sound(rm.to_mesh())


def test_a_part_off_the_roof_is_refused():
    rm = RoofMap.from_model(build_model(build(spec("flat"), FP, 0.0), 0.0))
    with pytest.raises(RoofMapError):
        rm.cut(shapely.box(20, 20, 22, 22), level(3.0))
    with pytest.raises(RoofMapError):
        rm.replane("R99", level(3.0))
