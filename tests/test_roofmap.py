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


def test_two_planes_that_meet_at_one_end_of_their_edge_within_a_height_step_get_their_wall():
    # case09 of the Taito set: R7 and R10 are 0.1 mm apart at the north end of their common edge
    from exception_agent.roofmap import Cell
    from exception_agent.gate import structure_defects
    from exception_agent.surfaces import weld
    a, b = (5.6656, 2.9545), (5.5106, 1.7795)
    k = (3.83578 - 3.10022) / (a[1] - b[1])
    rm = RoofMap([Cell("R7", shapely.Polygon([a, b, (3.5, 1.7795), (3.5, 2.9545)]), level(3.83567)),
                  Cell("R10", shapely.Polygon([a, (7.5, 2.9545), (7.5, 1.7795), b]), (0.0, k, 3.83578 - k * a[1]))])
    out = weld(rm.to_mesh())
    assert not sum(structure_defects(out).values())
    assert out.top_z_at(4.5, 2.0) == pytest.approx(3.83567, abs=1e-3) and out.top_z_at(6.5, 1.8) < 3.2


def test_a_hairline_gap_between_roof_surfaces_is_closed_and_a_courtyard_stays_open():
    from exception_agent.roofmap import Cell
    from exception_agent.gate import structure_defects
    from exception_agent.surfaces import weld
    gap = shapely.Polygon([(5, 2), (5.0008, 5), (5, 8)])                     # 0.8 mm wide, a shaft to the ground
    yard = shapely.box(7, 4, 8, 6)
    shaft = RoofMap([Cell("A", shapely.box(0, 0, 5, 10), level(5.0)),
                     Cell("B", shapely.box(5, 0, 10, 10).difference(gap).difference(yard), level(6.0))]).to_mesh()
    rm = RoofMap.from_model(build_model(weld(shaft), 0.0))
    holes = [shapely.Polygon(r) for r in rm.plan().interiors]
    assert len(holes) == 1 and holes[0].area == pytest.approx(2.0, abs=1e-3)
    out = weld(rm.to_mesh())
    assert not sum(structure_defects(out).values())
    assert out.top_z_at(4.9, 5) == pytest.approx(5.0) and out.top_z_at(5.1, 5) == pytest.approx(6.0)


def faces_on_ground(mesh):
    v = np.asarray(mesh.vertices)
    return [f for f in mesh.faces if np.abs(v[list(f)][:, 2]).max() < 1e-9]


def test_the_bottom_is_one_area_under_the_outline_however_many_cells_the_roof_has():
    rm = RoofMap.from_model(build_model(build(spec("flat"), FP, 0.0), 0.0))
    rm.cut(shapely.box(2, 1, 5, 4.5), level(3.0))
    rm.cut(shapely.box(6, 2, 8, 4), level(6.5))
    out = rm.to_mesh()
    sound(out)
    assert len(faces_on_ground(out)) == 2                 # a rectangle: two triangles, no vertex under the parts
    used = {i for f in out.faces for i in f}
    assert all(z > 0 or i in used for i, (_, _, z) in enumerate(out.vertices))


def test_a_courtyard_stays_open_in_the_one_bottom():
    from exception_agent.roofmap import Cell
    yard = shapely.box(4, 4, 6, 6)
    rm = RoofMap([Cell("A", shapely.box(0, 0, 5, 10).difference(yard), level(5.0)),
                  Cell("B", shapely.box(5, 0, 10, 10).difference(yard), level(6.0))])
    out = rm.to_mesh()
    sound(out)
    assert out.top_z_at(5, 5) is None and out.top_z_at(2, 5) == pytest.approx(5.0)
    ground = shapely.union_all([shapely.Polygon(np.asarray(out.vertices)[list(f)][:, :2]) for f in faces_on_ground(out)])
    assert ground.area == pytest.approx(96.0, abs=1e-6)


def test_corners_a_millimetre_apart_are_one_corner_and_leave_no_sliver():
    rm = RoofMap.from_model(build_model(build(spec("flat"), FP, 0.0), 0.0))
    rm.cut(shapely.box(2, 1, 5, 4.5), level(3.0), "a")
    rm.cut(shapely.box(5.001, 1.001, 7, 4.5), level(4.0), "b")      # 1 mm off the first part's corners
    out = rm.to_mesh()
    sound(out)
    v = np.asarray(out.vertices)
    shortest = min(np.linalg.norm(v[a] - v[b]) for f in out.faces for a, b in zip(f, f[1:] + f[:1]))
    assert shortest > 0.005


def test_heights_a_few_millimetres_apart_at_a_border_are_one_height_and_get_no_hairline_wall():
    from exception_agent.roofmap import Cell
    rm = RoofMap([Cell("A", shapely.box(0, 0, 5, 10), level(5.0)),
                  Cell("B", shapely.box(5, 0, 10, 10), (0.2, 0.0, 4.003))])        # 5.003 m along x = 5
    out = rm.to_mesh()
    sound(out)
    v = np.asarray(out.vertices)
    assert not [f for f in out.faces if np.abs(v[list(f)][:, 0] - 5.0).max() < 1e-9]      # no wall on the border
    assert out.top_z_at(7.5, 5) == pytest.approx(5.5, abs=0.01)


def test_a_needle_a_hair_wide_along_a_whole_border_does_not_join_the_part():
    # the opening leaves hair-wide strips along a slanted border; taken as needles they made the part two pieces
    from exception_agent.roofmap import Cell
    slant = [(5.0, 0.0), (5.0003, 10.0)]
    rm = RoofMap([Cell("A", shapely.Polygon([(0, 0), slant[0], slant[1], (0, 10)]), level(5.0)),
                  Cell("B", shapely.Polygon([slant[0], (10, 0), (10, 10), slant[1]]), (0.3, 0.0, 3.5))])
    rm.cut(shapely.Polygon([(3, 2), (5.2, 2), (5.2, 6), (3, 6)]), level(4.0), scrap_w=0.2)
    assert len(rm.last_cut) == 1
    sound(rm.to_mesh())
