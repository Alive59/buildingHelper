import math
from collections import Counter

import numpy as np
import pytest

from exception_agent.builder import build
from exception_agent.local_fix import LOCAL_ACTIONS, FixError, apply_local_fix, resolve
from exception_agent.mesh import Mesh
from exception_agent.surfaces import build_model

RECT = [[0, 0], [12, 0], [12, 8], [0, 8]]
L = [[0, 0], [10, 0], [10, 6], [4, 6], [4, 12], [0, 12]]
SPLIT = [[0, 0], [6, 0], [12, 0], [12, 8], [6, 8], [0, 8]]      # RECT with a vertex mid-way on two sides
PARAMS = ("by", "surface", "surfaces", "faces", "pitch_deg", "azimuth_deg", "height_m", "z_m",
          "footprint_edge", "tolerance_m", "bounds")


def solid(kind="flat", footprint=RECT, eave=5.0, rise=2.0) -> Mesh:
    roof = {"type": kind, "rise": 0.0 if kind == "flat" else rise, "ridge_axis": None, "upslope_azimuth_deg": None}
    return build({"parts": [{"name": "main", "footprint": None, "eave_height": eave, "roof": roof}]}, footprint, 0.0)


def act(name, target=None, **params) -> dict:
    assert set(params) <= set(PARAMS)
    return {"action": name, "target": target, "params": {k: params.get(k) for k in PARAMS}}


def fix(mesh, name, target=None, building=None, **params):
    building = building or {"footprint": RECT, "ground_z": 0.0}
    return apply_local_fix(build_model(mesh, building["ground_z"]), act(name, target, **params), building)


def edge_defects(mesh) -> tuple[int, int]:
    """(open edges, over-shared edges). A closed, consistently wound mesh has (0, 0): every edge
    is used by two faces, once in each direction."""
    directed, plain = Counter(), Counter()
    for a, b, c in mesh.faces:
        for u, v in ((a, b), (b, c), (c, a)):
            directed[(u, v)] += 1
            plain[(min(u, v), max(u, v))] += 1
    return (sum(1 for n in plain.values() if n == 1),
            sum(1 for n in plain.values() if n > 2) + sum(1 for n in directed.values() if n > 1))


def volume(mesh) -> float:
    v = np.asarray(mesh.vertices)
    return float(sum(np.dot(v[a], np.cross(v[b], v[c])) for a, b, c in mesh.faces) / 6.0)


def move(mesh, where, delta) -> Mesh:
    """Copy with every vertex that satisfies `where` shifted by `delta`."""
    return Mesh([tuple(np.add(v, delta)) if where(v) else v for v in mesh.vertices], list(mesh.faces))


def facing(model, kind, direction):
    """The surfaces of `kind` whose normal points along `direction`."""
    return [s for s in model.surfaces.values() if s.kind == kind and np.dot(s.normal, direction) > 0.9]


def off_plane(model, s) -> float:
    return float(np.abs(model.V[s.vertices] @ np.asarray(s.normal) - s.d).max())


def xy_set(mesh):
    return sorted({(round(x, 6), round(y, 6)) for x, y, _ in mesh.vertices})


def fan_roof(raise_east=0.0) -> Mesh:
    """Box on SPLIT whose roof is a west and an east piece that share the vertex (6, 4) on the
    line between them; the east eave is `raise_east` higher, which makes them two surfaces."""
    mesh = solid(footprint=SPLIT)
    del mesh.faces[-4:]                                    # the builder's roof
    mesh.vertices.append((6.0, 4.0, 5.0))                  # vertex 12, used by roof faces only
    mesh.faces += [(6, 7, 12), (6, 12, 11), (11, 12, 10), (7, 8, 12), (8, 9, 12), (9, 10, 12)]
    return move(mesh, lambda v: v[0] == 12 and v[2] > 1, (0, 0, raise_east))


# --- resolve -------------------------------------------------------------------------------

def test_resolve_follows_the_planes_around_each_vertex():
    mesh = fan_roof()
    assert edge_defects(mesh) == (0, 0)
    model = build_model(mesh, 0.0)
    roof, = model.roofs()
    p = math.radians(10.0)
    n = np.array([-math.sin(p), 0.0, math.cos(p)])         # rises toward east
    d = float(n @ roof.centroid)
    before = model.V.copy()
    V = resolve(model, {roof.id: (n, d)})
    assert np.array_equal(model.V, before)
    step = V - model.V
    assert np.abs(V[roof.vertices] @ n - d).max() < 1e-6
    for v in roof.vertices:
        x, y, _ = model.V[v]
        if (x, y) == (6, 4):                               # one plane: orthogonal projection
            assert np.linalg.norm(np.cross(step[v], n)) < 1e-6
        elif x == 6:                                       # roof + one wall: closest point of their line
            assert abs(step[v][1]) < 1e-6 and abs(step[v] @ np.cross(n, (0, 1, 0))) < 1e-6
        else:                                              # roof + two walls: x, y stay
            assert np.abs(step[v][:2]).max() < 1e-6
    assert np.abs(V[model.V[:, 2] < 1] - model.V[model.V[:, 2] < 1]).max() == 0


def test_result_is_plain_python_and_the_model_is_untouched():
    model = build_model(solid(), 0.0)
    v0, f0 = model.V.copy(), list(model.mesh.faces)
    out = apply_local_fix(model, act("set_plane", "R1", height_m=6.0), {"footprint": RECT, "ground_z": 0.0})
    assert np.array_equal(model.V, v0) and model.mesh.faces == f0
    assert all(type(c) is float for v in out.mesh.vertices for c in v)
    assert all(type(i) is int for f in out.mesh.faces for i in f)
    assert out.touched[0] == "R1" and {"W1", "W2", "W3", "W4"} <= set(out.touched)
    assert "4 vertices moved, largest move 1.000 m" in out.notes


# --- close_hole ----------------------------------------------------------------------------

def test_patch_closes_a_hole_with_consistent_winding():
    mesh = solid()
    del mesh.faces[-2:]                                    # the roof
    assert edge_defects(mesh) == (4, 0)
    out = fix(mesh, "close_hole", "H1", by="patch")
    assert edge_defects(out.mesh) == (0, 0) and len(out.mesh.faces) == 12
    assert volume(out.mesh) == pytest.approx(12 * 8 * 5)   # wound outward like the rest
    assert out.mesh.vertices == build_model(mesh).mesh.vertices
    assert "patched with 2 new faces, 96.00 m2" in out.notes[-1]


def test_patch_fills_a_concave_loop():
    mesh = solid(footprint=L)
    del mesh.faces[-4:]
    out = fix(mesh, "close_hole", "H1", by="patch")
    assert edge_defects(out.mesh) == (0, 0)
    assert volume(out.mesh) == pytest.approx((10 * 6 + 4 * 6) * 5)


@pytest.mark.parametrize("kind,gone", [
    ("gable", [(5, 9, 8), (7, 8, 9)]),      # one face of each roof plane: the loop bends over the ridge
    ("flat", [(2, 7, 6), (5, 6, 7)]),       # a wall face and a roof face: the loop bends over the eave
    ("flat", [(1, 0, 3), (1, 2, 6)]),       # a floor face and a wall face that meet in one vertex only
])
def test_patch_restores_the_solid_over_edges_and_pinches(kind, gone):
    whole = solid(kind)
    mesh = Mesh(list(whole.vertices), [f for f in whole.faces if f not in gone])
    assert len(mesh.faces) == len(whole.faces) - 2
    while build_model(mesh, 0.0).holes:         # holes that touch in one vertex are separate holes
        out = fix(mesh, "close_hole", "H1", by="patch")
        mesh = out.mesh
    assert edge_defects(out.mesh) == (0, 0) and len(out.mesh.faces) == len(whole.faces)
    assert volume(out.mesh) == pytest.approx(volume(whole))   # filled along the ridge or eave, not across it
    assert out.mesh.top_z_at(6, 4) == pytest.approx(whole.top_z_at(6, 4))


def test_stitch_closes_a_2cm_crack():
    mesh = solid()
    mesh.vertices += [(0.0, 0.0, 5.02), (12.0, 0.0, 5.02)]  # the roof lets go of the south wall top
    mesh.faces[-2:] = [tuple({4: 8, 5: 9}.get(i, i) for i in f) for f in mesh.faces[-2:]]
    model = build_model(mesh, 0.0)
    assert list(model.holes) == ["H1"] and len(model.holes["H1"].vertices) == 6
    out = fix(mesh, "close_hole", "H1", by="stitch", tolerance_m=0.05)
    assert edge_defects(out.mesh) == (0, 0) and len(out.mesh.vertices) == 8 and len(out.mesh.faces) == 12
    assert sorted(z for _, _, z in out.mesh.vertices)[-4:] == pytest.approx([5.0, 5.0, 5.01, 5.01])
    assert "4 loop vertices within 0.05 m merged into 2" in out.notes[0] and "0 open edges" in out.notes[0]
    with pytest.raises(FixError, match="closest pair is 0.020 m"):
        fix(mesh, "close_hole", "H1", by="stitch", tolerance_m=0.005)
    with pytest.raises(FixError, match=r"tolerance_m = 2 is outside \(0, 1\]"):
        fix(mesh, "close_hole", "H1", by="stitch", tolerance_m=2)
    with pytest.raises(FixError, match="tolerance_m is required"):
        fix(mesh, "close_hole", "H1", by="stitch")


def test_extend_puts_loop_vertices_on_the_plane_then_patches():
    mesh = solid()
    assert mesh.faces.pop() == (5, 6, 7)                   # half the roof; corner 6 now belongs to walls only
    mesh = move(mesh, lambda v: v == (12.0, 8.0, 5.0), (0, 0, -0.4))
    model = build_model(mesh, 0.0)
    assert "R1" in model.holes["H1"].surfaces
    out = fix(mesh, "close_hole", "H1", by="extend", surface="R1")
    assert edge_defects(out.mesh) == (0, 0)
    assert np.allclose(sorted(v for v in out.mesh.vertices if v[2] > 1),
                       [(0, 0, 5), (0, 8, 5), (12, 0, 5), (12, 8, 5)], atol=1e-6)
    assert "1 of 3 loop vertices moved toward the plane of R1, largest move 0.400 m; all lie on it" in out.notes[0]
    with pytest.raises(FixError, match="does not border H1"):
        fix(mesh, "close_hole", "H1", by="extend", surface="G1")
    with pytest.raises(FixError, match="params.surface is required"):
        fix(mesh, "close_hole", "H1", by="extend")
    with pytest.raises(FixError, match="params.by must be patch, extend or stitch"):
        fix(mesh, "close_hole", "H1", by="weld")


def test_close_hole_rejects_open_runs_and_bad_targets():
    mesh = solid()
    with pytest.raises(FixError, match=r"'H1' is not a hole of this mesh \(hole ids: none\)"):
        fix(mesh, "close_hole", "H1", by="patch")
    mesh.vertices.append((6.0, 0.0, 9.0))                  # a fin on an edge two faces already use
    mesh.faces.append((4, 5, 8))
    model = build_model(mesh, 0.0)
    assert not model.holes["H1"].closed
    with pytest.raises(FixError, match="open run"):
        fix(mesh, "close_hole", "H1", by="patch")


# --- roof planes ---------------------------------------------------------------------------

def shed_samples():
    """A shed roof seen by the DSM: z = 5 + 0.2 x, three samples on a chimney, one off the roof."""
    pts = [[x + 0.5, y + 0.5, 5.0 + 0.2 * (x + 0.5)] for x in range(12) for y in range(8)]
    for i in (10, 40, 77):
        pts[i][2] += 4.0
    return pts + [[20.0, 4.0, 50.0]]


def test_refit_plane_reproduces_the_measured_shed():
    mesh = solid()
    building = {"footprint": RECT, "ground_z": 0.0, "dsm_samples": shed_samples()}
    out = fix(mesh, "refit_plane", "R1", building=building)
    assert edge_defects(out.mesh) == (0, 0)
    assert xy_set(out.mesh) == xy_set(mesh)                # wall tops only change z
    for x, y, z in out.mesh.vertices:
        assert z == pytest.approx(5.0 + 0.2 * x if z > 1 else 0.0, abs=0.01)
    assert "fitted to 93 dsm_samples (96 inside R1, 3 left out as outliers)" in out.notes[0]
    assert "RMS of plane - samples 1.39 m before, 0.00 m after" in out.notes[0]
    assert "was: pitch 0.0 deg, 5.00 m above ground" in out.notes[1]
    assert "now: pitch 11.3 deg rising toward 90 deg, 6.20 m above ground" in out.notes[1]


def test_refit_plane_needs_enough_samples():
    mesh = solid()
    with pytest.raises(FixError, match="no dsm_samples"):
        fix(mesh, "refit_plane", "R1")
    building = {"footprint": RECT, "ground_z": 0.0, "dsm_samples": shed_samples()}
    with pytest.raises(FixError, match="found 4"):
        fix(mesh, "refit_plane", "R1", building=building, bounds=[0, 0, 2, 2])
    with pytest.raises(FixError, match="found 8 on one line"):
        fix(mesh, "refit_plane", "R1", building=building, bounds=[0, 0, 1, 8])
    with pytest.raises(FixError, match="xmin < xmax"):
        fix(mesh, "refit_plane", "R1", building=building, bounds=[2, 0, 0, 2])
    with pytest.raises(FixError, match="W1 is a wall surface"):
        fix(mesh, "refit_plane", "W1", building=building)
    flat = [[x + 0.5, y + 0.5, 5.0] for x in range(12) for y in range(8)]
    with pytest.raises(FixError, match="nothing to do"):
        fix(mesh, "refit_plane", "R1", building={"footprint": RECT, "ground_z": 0.0, "dsm_samples": flat})


def test_set_plane_height_moves_a_flat_roof():
    mesh = solid()
    out = fix(mesh, "set_plane", "R1", height_m=7.0)
    assert edge_defects(out.mesh) == (0, 0) and volume(out.mesh) == pytest.approx(12 * 8 * 7)
    assert xy_set(out.mesh) == xy_set(mesh)                # walls stay vertical
    assert sorted({z for _, _, z in out.mesh.vertices}) == pytest.approx([0.0, 7.0])


def test_set_plane_height_is_above_ground_z():
    mesh = move(solid(), lambda v: True, (0, 0, 30.0))
    out = fix(mesh, "set_plane", "R1", building={"footprint": RECT, "ground_z": 30.0}, height_m=7.0)
    assert max(z for _, _, z in out.mesh.vertices) == pytest.approx(37.0)


def test_set_plane_pitch_and_azimuth():
    out = fix(solid(), "set_plane", "R1", pitch_deg=10.0, azimuth_deg=90.0)
    rise = 6 * math.tan(math.radians(10.0))                # about the centroid, 6 m from either end
    assert out.mesh.top_z_at(11.999, 4) == pytest.approx(5 + rise, abs=1e-3)
    assert out.mesh.top_z_at(0.001, 2) == pytest.approx(5 - rise, abs=1e-3)
    assert edge_defects(out.mesh) == (0, 0)
    roof, = build_model(out.mesh, 0.0).roofs()
    assert roof.pitch_deg == pytest.approx(10.0) and roof.azimuth_deg == pytest.approx(90.0)
    back = fix(out.mesh, "set_plane", "R1", pitch_deg=0.0)  # only the pitch: height at the centroid stays
    assert sorted({round(z, 6) for _, _, z in back.mesh.vertices}) == [0.0, 5.0]


@pytest.mark.parametrize("target,params,message", [
    ("R1", {}, "at least one of"),
    ("R1", {"pitch_deg": 10.0}, "R1 is flat and has no azimuth"),
    ("R1", {"pitch_deg": 85.0, "azimuth_deg": 0.0}, r"pitch_deg = 85 is outside \[0, 80\]"),
    ("R1", {"pitch_deg": "steep"}, "pitch_deg must be a number"),
    ("R1", {"height_m": -1.0}, "height_m = -1 is outside"),
    ("R1", {"height_m": 400.0}, "do not meet near the current surface"),
    ("R1", {"height_m": 5.0}, "nothing to do"),
    ("W1", {"height_m": 6.0}, "W1 is a wall surface; this action takes a roof surface"),
    ("R7", {"height_m": 6.0}, "'R7' is not a surface of this mesh"),
    (None, {"height_m": 6.0}, "None is not a surface"),
])
def test_set_plane_rejections(target, params, message):
    with pytest.raises(FixError, match=message):
        fix(solid(), "set_plane", target, **params)


def test_set_edge_height_lowers_a_gable_ridge():
    mesh = solid("gable")
    model = build_model(mesh, 0.0)
    ridge, = [f for f in model.features.values() if f.kind == "ridge"]
    assert ridge.z_max == pytest.approx(7.0)
    out = fix(mesh, "set_edge_height", ridge.id, z_m=6.0)
    assert edge_defects(out.mesh) == (0, 0)
    after = build_model(out.mesh, 0.0)
    new_ridge, = [f for f in after.features.values() if f.kind == "ridge"]
    assert (new_ridge.z_min, new_ridge.z_max) == pytest.approx((6.0, 6.0))
    assert set(new_ridge.surfaces) == {"R1", "R2"} and len(after.roofs()) == 2
    assert max(off_plane(after, s) for s in after.roofs()) < 1e-6      # both planes still meet at the ridge
    assert sorted({round(z, 6) for _, _, z in out.mesh.vertices}) == [0.0, 5.0, 6.0]
    assert xy_set(out.mesh) == xy_set(mesh)
    assert out.notes[0] == f"{ridge.id} ridge: z 7.00-7.00 m set to 6.00 m; re-solved R1, R2"
    assert out.notes[1] == "2 vertices moved, largest move 1.000 m"


def test_set_edge_height_on_an_eave_tilts_the_roof():
    mesh = solid()
    model = build_model(mesh, 0.0)
    south, = facing(model, "wall", (0, -1, 0))
    eave, = [f for f in model.features.values() if f.kind == "eave" and south.id in f.surfaces]
    out = fix(mesh, "set_edge_height", eave.id, z_m=4.0)
    assert edge_defects(out.mesh) == (0, 0)
    assert sorted(z for x, y, z in out.mesh.vertices if z > 1) == pytest.approx([4.0, 4.0, 5.0, 5.0])
    roof, = build_model(out.mesh, 0.0).roofs()
    assert roof.azimuth_deg == pytest.approx(0.0) and roof.pitch_deg == pytest.approx(math.degrees(math.atan(1 / 8)))


def test_set_edge_height_rejections():
    mesh = solid("gable")
    model = build_model(mesh, 0.0)
    corner = next(f.id for f in model.features.values() if f.kind == "corner")
    ridge = next(f.id for f in model.features.values() if f.kind == "ridge")
    with pytest.raises(FixError, match="is a corner; set_edge_height takes"):
        fix(mesh, "set_edge_height", corner, z_m=6.0)
    with pytest.raises(FixError, match="z_m is required"):
        fix(mesh, "set_edge_height", ridge)
    with pytest.raises(FixError, match="not a feature"):
        fix(mesh, "set_edge_height", "R1", z_m=6.0)


# --- walls ---------------------------------------------------------------------------------

def test_snap_wall_puts_a_wall_on_a_footprint_edge():
    mesh = move(solid(footprint=L), lambda v: v[1] == 0, (0, 0.3, 0))   # south wall 0.3 m inside
    building = {"footprint": L, "ground_z": 0.0}
    wall, = facing(build_model(mesh, 0.0), "wall", (0, -1, 0))
    out = fix(mesh, "snap_wall", wall.id, building=building, footprint_edge=0)
    assert edge_defects(out.mesh) == (0, 0)
    assert xy_set(out.mesh) == sorted((float(x), float(y)) for x, y in L)
    assert volume(out.mesh) == pytest.approx(84 * 5)
    assert "mean horizontal move 0.30 m, turned 0.0 deg" in out.notes[-1]
    assert wall.id in out.touched
    with pytest.raises(FixError, match="integer from 0 to 5"):
        fix(mesh, "snap_wall", wall.id, building=building, footprint_edge=6)
    with pytest.raises(FixError, match="footprint_edge is required"):
        fix(mesh, "snap_wall", wall.id, building=building)
    with pytest.raises(FixError, match="differ in direction by 90 deg"):
        fix(mesh, "snap_wall", wall.id, building=building, footprint_edge=1)
    with pytest.raises(FixError, match="R1 is a roof surface"):
        fix(mesh, "snap_wall", "R1", building=building, footprint_edge=0)


def test_straighten_wall_zeroes_a_lean():
    mesh = move(solid(), lambda v: v[1] == 0 and v[2] > 1, (0, -0.4, 0))  # south wall top leans out
    model = build_model(mesh, 0.0)
    wall, = [s for s in model.walls() if abs(s.normal[2]) > 1e-3]
    out = fix(mesh, "straighten_wall", wall.id)
    assert edge_defects(out.mesh) == (0, 0)
    after = build_model(out.mesh, 0.0)
    assert max(abs(s.normal[2]) for s in after.walls()) < 1e-9
    assert sorted({round(y, 6) for _, y, _ in out.mesh.vertices}) == [-0.2, 8.0]  # through its centroid
    assert out.notes[0].startswith(f"{wall.id}: lean 4.57 deg set to 0")
    with pytest.raises(FixError, match="already vertical"):
        fix(out.mesh, "straighten_wall", facing(after, "wall", (0, -1, 0))[0].id)


# --- merge ---------------------------------------------------------------------------------

def test_merge_surfaces_reduces_faces_on_two_roof_pieces():
    mesh = fan_roof(raise_east=1.0)
    building = {"footprint": SPLIT, "ground_z": 0.0}
    model = build_model(mesh, 0.0)
    assert edge_defects(mesh) == (0, 0) and sorted(s.id for s in model.roofs()) == ["R1", "R2"]
    out = fix(mesh, "merge_surfaces", building=building, surfaces=["R1", "R2"])
    assert edge_defects(out.mesh) == (0, 0)
    assert len(out.mesh.faces) == len(mesh.faces) - 2 and len(out.mesh.vertices) == 12   # (6, 4) is gone
    after = build_model(out.mesh, 0.0)
    roof, = after.roofs()
    assert len(roof.faces) == 4 and off_plane(after, roof) < 1e-6 and not roof.inverted_faces
    assert "R1, R2 merged into one plane; faces 6 -> 4" in out.notes[-1]


def test_merge_surfaces_keeps_triangles_when_nothing_is_saved():
    out = fix(solid("gable"), "merge_surfaces", surfaces=["R1", "R2"])
    assert edge_defects(out.mesh) == (0, 0) and len(out.mesh.faces) == 16
    roof, = build_model(out.mesh, 0.0).roofs()
    assert roof.pitch_deg == pytest.approx(0.0, abs=1e-6)
    assert "faces 4 -> 4 (triangles kept)" in out.notes[-1]


def test_merge_walls_gives_one_vertical_plane():
    kinked = [[0, 0], [6, -1], [12, 0], [12, 8], [6, 8], [0, 8]]
    mesh = solid(footprint=kinked)
    model = build_model(mesh, 0.0)
    pair = sorted(s.id for s in model.walls() if s.normal[1] < -0.9)
    assert len(pair) == 2
    out = fix(mesh, "merge_surfaces", building={"footprint": kinked, "ground_z": 0.0}, surfaces=pair)
    assert edge_defects(out.mesh) == (0, 0)
    after = build_model(out.mesh, 0.0)
    wall, = facing(after, "wall", (0, -1, 0))
    assert len(wall.faces) == 4 and abs(wall.normal[2]) < 1e-9 and off_plane(after, wall) < 1e-6
    assert len({round(y, 6) for _, y, _ in out.mesh.vertices if y < 4}) == 1


def test_merge_surfaces_rejections():
    mesh = solid()
    model = build_model(mesh, 0.0)
    south, north = facing(model, "wall", (0, -1, 0))[0].id, facing(model, "wall", (0, 1, 0))[0].id
    for surfaces, message in [(None, "surfaces is required"), (["R1"], "at least 2 different"),
                              (["R1", south], "one kind, roof or wall"), (["G1", "G1"], "at least 2 different"),
                              ([south, north], "no shared edge leads from"), (["R1", "R5"], "'R5' is not a surface")]:
        with pytest.raises(FixError, match=message):
            fix(mesh, "merge_surfaces", surfaces=surfaces)


# --- faces ---------------------------------------------------------------------------------

def test_remove_part_deletes_a_small_component():
    mesh = solid()
    mesh.add(solid(footprint=[[20, 0], [22, 0], [22, 2], [20, 2]], eave=2.0))
    out = fix(mesh, "remove_part", "C2")
    assert len(out.mesh.faces) == 12 and len(out.mesh.vertices) == 8 and edge_defects(out.mesh) == (0, 0)
    assert max(x for x, _, _ in out.mesh.vertices) == 12
    assert out.notes == ["removed C2: 12 faces, 24.0 m2"]
    with pytest.raises(FixError, match="C1 is the largest component"):
        fix(mesh, "remove_part", "C1")
    with pytest.raises(FixError, match=r"'C3' is not a component of this mesh \(component ids: C1, C2\)"):
        fix(mesh, "remove_part", "C3")


def test_remove_faces():
    mesh = solid()
    out = fix(mesh, "remove_faces", faces=[10, 11, 11])
    assert len(out.mesh.faces) == 10 and edge_defects(out.mesh) == (4, 0) and out.touched == ["R1"]
    for faces, message in [(None, "faces is required"), ([], "non-empty list"), ([3, 12], "12 are not face indices"),
                           ([True], "True are not face indices"), (list(range(12)), "without faces")]:
        with pytest.raises(FixError, match=message):
            fix(mesh, "remove_faces", faces=faces)


def test_flip_faces_on_a_surface_and_on_a_component():
    mesh = solid(footprint=L)
    a, b, c = mesh.faces[-1]
    mesh.faces[-1] = (a, c, b)                             # one of the four roof faces wound inward
    model = build_model(mesh, 0.0)
    assert model.surfaces["R1"].inverted_faces == [19] and edge_defects(mesh)[1] > 0
    out = fix(mesh, "flip_faces", "R1", building={"footprint": L, "ground_z": 0.0})
    assert edge_defects(out.mesh) == (0, 0) and out.touched == ["R1"]
    assert "its 1 faces wound against the rest" in out.notes[0]

    mesh = solid()
    inside_out = Mesh(list(mesh.vertices), [(a, c, b) for a, b, c in mesh.faces])
    assert volume(inside_out) < 0
    assert volume(fix(inside_out, "flip_faces", "C1").mesh) == pytest.approx(480.0)
    roof_flipped = fix(solid(), "flip_faces", "R1").mesh   # nothing inverted: all its faces
    assert edge_defects(roof_flipped)[1] > 0
    with pytest.raises(FixError, match="'H1' is not a surface or component"):
        fix(mesh, "flip_faces", "H1")


def test_clean_removes_degenerate_and_duplicate_faces():
    mesh = solid()
    mesh.faces += [(0, 0, 1), mesh.faces[3], (4, 5, 4)]
    out = fix(mesh, "clean")
    assert out.mesh.faces == solid().faces and edge_defects(out.mesh) == (0, 0)
    assert out.notes[0].startswith("took out 2 faces with no area") and "1 duplicate faces; 15 faces before, 12 now" in out.notes[0]
    with pytest.raises(FixError, match="nothing to do"):
        fix(solid(), "clean")


def test_unknown_action():
    assert len(LOCAL_ACTIONS) == 11
    with pytest.raises(FixError, match="unknown action 'rebuild_full'"):
        fix(solid(), "rebuild_full")
