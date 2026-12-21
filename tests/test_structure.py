"""Underfit faces and shape consistency (structure.py) and their regimes in the repair loop, on a
synthetic 20 x 12 m building with a DSM grid."""
import json
import math

import numpy as np
import pytest

from exception_agent.builder import build
from exception_agent.config import RepairBudget
from exception_agent.fit import FitParams
from exception_agent.gate import make_gate, structure_defects
from exception_agent.llm import AcceptLLM, StubLLM
from exception_agent.mesh import Mesh
from exception_agent.repair_actions import parse_repair_action
from exception_agent.repair_loop import RepairHarness
from exception_agent.roofmap import Cell, RoofMap

shapely = pytest.importorskip("shapely")
pytest.importorskip("scipy")
from exception_agent import structure as S  # noqa: E402
from exception_agent import valid as V  # noqa: E402

FP = [[0, 0], [20, 0], [20, 12], [0, 12]]
PX, X0, Y0 = 0.05, -1.0, -1.0
XN, YN = np.meshgrid(X0 + PX / 2 + np.arange(440) * PX, Y0 + PX / 2 + np.arange(280) * PX)
T25 = math.tan(math.radians(25))
PARAMS = dict(by=None, surface=None, surfaces=None, faces=None, also=None, pitch_deg=None, azimuth_deg=None,
              height_m=None, z_m=None, footprint_edge=None, tolerance_m=None, bounds=None)


def act(action, target=None, diagnosis=None, **p):
    return dict(action=action, reason="r", target=target, params={**PARAMS, **p}, geometry=None, diagnosis=diagnosis)


def inside(x, y):
    return (x > 0) & (x < 20) & (y > 0) & (y < 12)


def gable(x, y):
    """A gable roof, ridge along x at y = 6, eaves at 5 m, 25 deg."""
    return np.where(inside(x, y), 5.0 + T25 * np.minimum(y, 12 - y), 0.0)


def two_levels(x, y):
    """A level roof at 5 m with its east part (x > 12) at 7 m."""
    return np.where(inside(x, y), np.where(x > 12, 7.0, 5.0), 0.0)


def grid(truth, noise=0.03):
    return truth(XN, YN) + np.random.default_rng(0).normal(0, noise, XN.shape)


def frame(truth):
    return V.Frame(grid(truth), PX, X0, Y0, shapely.Polygon(FP))


def flat(z):
    return RoofMap([Cell("R1", shapely.box(0, 0, 20, 12), (0.0, 0.0, z), "R1")], 0.0)


def lopsided():
    """The gable as the pipeline might leave it: the south side too gentle, the ridge 1 m off."""
    return RoofMap([Cell("R1", shapely.box(0, 0, 20, 7), (0.0, 0.40, 5.0), "R1"),
                    Cell("R2", shapely.box(0, 7, 20, 12), (0.0, -0.56, 5.0 + 0.40 * 7 + 0.56 * 7), "R2")], 0.0)


def rounded():
    """The gable with its ridge rounded into a level strip 2 m wide."""
    return RoofMap([Cell("R1", shapely.box(0, 0, 20, 5), (0.0, T25, 5.0), "R1"),
                    Cell("R2", shapely.box(0, 7, 20, 12), (0.0, -T25, 5.0 + 12 * T25), "R2"),
                    Cell("R3", shapely.box(0, 5, 20, 7), (0.0, 0.0, 5.0 + 5 * T25), "R3")], 0.0)


# --- the measures ----------------------------------------------------------------------------

def test_a_level_face_over_a_gable_is_split_along_the_fold_where_the_dsm_planes_meet():
    o, = S.find_underfit(flat(7.8), frame(gable))
    assert o.kind == "split" and o.how == "fold" and o.sid == "R1"
    assert o.before_m > 1.0 and o.after_m < 0.05
    (xa, ya), (xb, yb) = o.line
    assert ya == pytest.approx(6.0, abs=0.05) and yb == pytest.approx(6.0, abs=0.05) and abs(xb - xa) > 19
    assert sorted(round(V.pitch_of(p["plane"])) for p in o.pieces) == [25, 25]
    mesh = o.roofmap.to_mesh()
    assert mesh.top_z_at(10, 6) == pytest.approx(5 + 6 * T25, abs=0.05) and not sum(structure_defects(mesh).values())


def test_two_roof_levels_in_one_face_are_split_by_a_step_along_the_building():
    o, = S.find_underfit(flat(6.0), frame(two_levels))
    assert o.how == "step" and o.line[0][0] == pytest.approx(12.0, abs=0.3)
    mesh = o.roofmap.to_mesh()
    assert mesh.top_z_at(5, 6) == pytest.approx(5.0, abs=0.05) and mesh.top_z_at(16, 6) == pytest.approx(7.0, abs=0.05)


def test_a_face_that_follows_the_dsm_and_noise_on_it_are_not_underfit():
    assert S.find_underfit(flat(5.0), frame(lambda x, y: np.where(inside(x, y), 5.0, 0.0))) == []
    # a box of 1 x 1 m, 1.5 m high, on the roof: equipment, gone in the median over 1.25 m
    box = lambda x, y: np.where(inside(x, y), np.where((abs(x - 10) < 0.5) & (abs(y - 6) < 0.5), 6.5, 5.0), 0.0)
    assert S.find_underfit(flat(5.0), frame(box)) == []


def test_a_rounded_ridge_goes_to_the_two_faces_that_meet_there():
    offers = S.find_underfit(rounded(), frame(gable))
    o = next(o for o in offers if o.sid == "R3")
    assert o.kind == "rounded" and sorted(p["to"] for p in o.pieces) == ["R1", "R2"]
    assert o.after_m < 0.5 * o.before_m
    mesh = o.roofmap.to_mesh()
    assert mesh.top_z_at(10, 6) == pytest.approx(5 + 6 * T25, abs=0.05)


def test_a_gable_is_fitted_with_one_pitch_and_one_straight_ridge():
    f = frame(gable)
    p = S.fit_prism(lopsided(), f, ["R1", "R2"], "gable")
    assert p.after_m < 0.05 < p.before_m
    assert p.fitted["pitch"] == pytest.approx(25, abs=0.5) and p.fitted["ridge_height"] == pytest.approx(5 + 6 * T25, abs=0.05)
    assert p.fitted["ridge_deg"] == pytest.approx(90.0)
    assert len(p.roofmap.cells) == 2 and {round(c.pitch_deg) for c in p.roofmap.cells} == {25}
    mesh = p.roofmap.to_mesh()
    assert mesh.top_z_at(10, 6) == pytest.approx(5 + 6 * T25, abs=0.05) and not sum(structure_defects(mesh).values())
    assert S.fit_prism(lopsided(), f, ["R1", "R2"], "box").after_m > 0.5      # a box does not fit a gable
    assert S.why_not(p.before_m, p.after_m, "fit_prism") is None
    assert "worse" in S.why_not(0.10, 0.40, "fit_prism") and "worse" in S.why_not(0.10, 0.17, "fit_prism")


def test_a_hip_has_four_faces_of_one_pitch():
    hip = lambda x, y: np.where(inside(x, y), 5.0 + T25 * np.minimum.reduce([y, 12 - y, x, 20 - x]), 0.0)
    p = S.fit_prism(flat(6.0), frame(hip), ["R1"], "hip")
    assert len(p.pieces) == 4 and p.after_m < 0.05
    assert p.fitted["pitch"] == pytest.approx(25, abs=0.5) and p.fitted["ridge_deg"] == pytest.approx(90.0)
    assert not sum(structure_defects(p.roofmap.to_mesh()).values())


def test_a_gable_on_a_level_roof_is_refused_as_a_box():
    level = lambda x, y: np.where(inside(x, y), 6.0, 0.0)
    with pytest.raises(ValueError, match="level"):
        S.fit_prism(lopsided(), frame(level), ["R1", "R2"], "gable")
    assert S.fit_prism(lopsided(), frame(level), ["R1", "R2"], "box").after_m < 0.05


def test_a_prism_needs_one_connected_area_of_known_faces():
    f = frame(gable)
    rm = RoofMap([Cell("R1", shapely.box(0, 0, 8, 12), (0, 0, 6), "R1"), Cell("R2", shapely.box(8, 0, 12, 12), (0, 0, 7), "R2"),
                  Cell("R3", shapely.box(12, 0, 20, 12), (0, 0, 6), "R3")], 0.0)
    with pytest.raises(ValueError, match="connected"):
        S.fit_prism(rm, f, ["R1", "R3"], "box")
    with pytest.raises(ValueError, match="R9"):
        S.fit_prism(rm, f, ["R9"], "box")


def test_the_new_actions_parse_and_fit_prism_needs_its_faces_and_kind():
    a = parse_repair_action(json.dumps(act("fit_prism", surfaces=["R1", "R2"], by="gable")))
    assert a["params"]["by"] == "gable"
    with pytest.raises(Exception, match="fit_prism requires"):
        parse_repair_action(json.dumps(act("fit_prism", by="gable")))
    assert parse_repair_action(json.dumps(act("split_surface")))["action"] == "split_surface"


def test_the_nadir_view_colours_each_face_and_writes_a_picture(tmp_path):
    from exception_agent.region_render import nadir_view
    rm = lopsided()
    path = tmp_path / "n.png"
    assert nadir_view([(c.id, c.polygon, c.plane) for c in rm.cells], (0, 0, 20, 12), path,
                      footprint=shapely.Polygon(FP), labels={"R1": (10, 3), "R2": (10, 9)})
    assert path.stat().st_size > 1000


# --- in the loop -----------------------------------------------------------------------------

def run(tmp_path, truth, script, start, llm=None, **budget):
    queue, out = tmp_path / "queue", tmp_path / "out"
    (queue / "files" / "b").mkdir(parents=True)
    np.savez_compressed(queue / "files" / "b" / "dsm_grid.npz", z=grid(truth).astype(np.float32), cell=PX, x0=X0, y0=Y0)
    sx, sy = np.meshgrid(np.arange(0.4, 20, 0.8), np.arange(0.4, 12, 0.8))
    samples = [[float(x), float(y), float(truth(x, y))] for x, y in zip(sx.ravel(), sy.ravel())]
    start.to_mesh().write_obj(queue / "files" / "b.obj")
    refs = {}
    try:
        from PIL import Image
        Image.fromarray(np.full((140, 220, 3), 90, dtype=np.uint8)).save(queue / "files" / "b" / "roof.png")
        refs = {"roof_image": "files/b/roof.png", "roof_image_frame": [-1.0, 13.0, 0.1]}
    except ImportError:
        pass
    (queue / "b.json").write_text(json.dumps({
        "id": "b", "footprint": FP, "ground_z": 0.0, "dsm_samples": samples, "_stub_reference": samples, "refs": refs,
        "dsm_source": "measured", "dsm_grid": "files/b/dsm_grid.npz", "attempts": [{"route": "PF", "mesh_path": "files/b.obj"}]}))
    RepairHarness(llm or StubLLM({"b": script}), make_gate("stub", max_faces=0), out, RepairBudget(**budget),
                  fit=FitParams(dsm_offset="none")).run_queue(queue)
    steps = out / "b" / "steps.jsonl"
    return (json.loads((out / "b" / "outcome.json").read_text()),
            [json.loads(line) for line in steps.read_text().splitlines()] if steps.is_file() else [],
            Mesh.read_obj(out / "b" / "final.obj"))


def test_the_loop_splits_an_underfit_face_then_asks_about_the_shape(tmp_path):
    outcome, steps, final = run(tmp_path, gable, [act("split_surface"), act("dismiss", diagnosis="one whole gable")],
                                flat(7.8), refine_order="regimes")
    assert [s["regime"] for s in steps] == ["underfit", "shape"]
    assert [s["result"] for s in steps] == ["kept", "dismissed"]
    assert steps[0]["region"]["kind"] == "underfit_split" and steps[0]["structure"]["after_m_built"] < 0.05
    assert final.top_z_at(10, 6) == pytest.approx(5 + 6 * T25, abs=0.05)
    assert outcome["stopped_by"] == "every GT-free sub-score passes and no underfit or shape region is left"
    prompt = steps[0]["prompt"][1]["content"]
    assert "Regime this step: underfit" in prompt and "the fold where the two planes meet" in prompt
    assert any("DSM around the region" in label for label, _ in steps[0]["images"])
    shape = steps[1]["prompt"][1]["content"]
    assert "Regime this step: shape" in shape and "- fit_prism:" in shape and "Prisms the DSM shows" in shape
    assert any(label.startswith("Nadir view of the mesh") for label, _ in steps[1]["images"])
    assert "underfit regime" in steps[0]["prompt"][0]["content"]


def test_fit_prism_makes_a_lopsided_gable_whole_and_a_second_fit_changes_nothing(tmp_path):
    script = [act("dismiss", diagnosis="leave the ridge"), act("fit_prism", surfaces=["R1", "R2"], by="gable"),
              act("fit_prism", surfaces=["G1.1", "G1.2"], by="gable"), act("dismiss", diagnosis="one gable")]
    outcome, steps, final = run(tmp_path, gable, script, lopsided(), refine_order="regimes")
    assert steps[0]["regime"] == "lines" and steps[1]["regime"] == "shape" and steps[1]["result"] == "kept"
    assert final.top_z_at(10, 6) == pytest.approx(5 + 6 * T25, abs=0.05)
    assert final.top_z_at(10, 2) == pytest.approx(5 + 2 * T25, abs=0.05)


def test_a_kind_the_dsm_does_not_list_for_the_prism_is_refused(tmp_path):
    outcome, steps, final = run(tmp_path, gable, [act("dismiss", diagnosis="leave the ridge"), act("fit_prism", surfaces=["R1", "R2"], by="mansard")], lopsided())
    assert steps[1]["result"] == "rejected" and "not among the roof kinds" in str(steps[1])
    assert "2 face(s) in the mesh, 2 plane(s) in its DSM, so kinds of 1 to 3 faces" in steps[1]["prompt"][1]["content"]
    pics = [label for label, _ in steps[1]["images"] if label.startswith("Prism P1")]
    assert pics and "the mesh now; gable" in pics[0]
    assert "gable (切妻屋根, code 1)" in steps[1]["prompt"][1]["content"]
    assert final.top_z_at(10, 2) == pytest.approx(5 + 2 * 0.40, abs=0.05)


def test_a_prism_that_fits_the_dsm_much_worse_fails_the_keep_rule():
    assert S.why_not(0.09, 0.21, "fit_prism") is not None and S.why_not(0.09, 0.12, "fit_prism") is None


def test_the_accept_all_yardstick_builds_the_splits_and_dismisses_the_shape(tmp_path):
    outcome, steps, final = run(tmp_path, gable, [], flat(7.8), llm=AcceptLLM())
    assert [s["result"] for s in steps] == ["kept", "dismissed"]


def test_refine_surfaces_and_off_do_not_raise_the_new_regimes(tmp_path):
    outcome, steps, _ = run(tmp_path, gable, [], flat(7.8), refine="off")
    assert steps == [] or all(s["regime"] not in ("underfit", "shape") for s in steps)


# --- more than two planes, line positions, prisms the DSM contradicts ---------------------------

def hip(x, y):
    return np.where(inside(x, y), 5.0 + T25 * np.minimum.reduce([y, 12 - y, x, 20 - x]), 0.0)


def test_a_level_face_over_a_hip_is_split_into_its_four_planes_in_one_offer():
    o, = S.find_underfit(flat(6.5), frame(hip))
    assert o.how == "folds" and len(o.pieces) == 4 and o.after_m < 0.05
    assert {round(V.pitch_of(p["plane"])) for p in o.pieces} == {25}
    assert len(o.lines) >= 4 and not sum(structure_defects(o.roofmap.to_mesh()).values())


def test_a_ridge_off_the_dsm_ridge_is_offered_a_move_onto_it():
    o, = S.find_lines(lopsided(), frame(gable))
    assert o.how == "ridge" and sorted(o.names) == ["R1", "R2"] and o.notes[0].startswith("1.00 m")
    mesh = o.roofmap.to_mesh()
    assert mesh.top_z_at(10, 6) == pytest.approx(5 + 6 * T25, abs=0.05)


def skewed_hip():
    """The hip as the pipeline might leave it: the west hip lines turned about the eave corners, meeting
    at (3.5, 6) rather than (6, 6); the west face steeper so that the faces still meet."""
    return RoofMap([Cell("S", shapely.Polygon([(0, 0), (20, 0), (14, 6), (3.5, 6)]), (0.0, T25, 5.0), "S"),
                    Cell("N", shapely.Polygon([(0, 12), (3.5, 6), (14, 6), (20, 12)]), (0.0, -T25, 5.0 + 12 * T25), "N"),
                    Cell("W", shapely.Polygon([(0, 0), (3.5, 6), (0, 12)]), (6 * T25 / 3.5, 0.0, 5.0), "W"),
                    Cell("E", shapely.Polygon([(20, 0), (20, 12), (14, 6)]), (-T25, 0.0, 5.0 + 20 * T25), "E")], 0.0)


def test_hip_lines_turned_about_one_end_are_moved_onto_the_dsm_lines_one_after_the_other():
    f = frame(hip)
    report = []
    offers = S.find_lines(skewed_hip(), f, report)
    assert sorted(tuple(sorted(o.names)) for o in offers) == [("N", "W"), ("S", "W")]
    assert all(o.how == "ridge" and o.after_m < o.before_m - 0.1 for o in offers)
    assert {tuple(r["faces"]) for r in report} >= {("N", "W"), ("S", "W"), ("E", "S"), ("E", "N"), ("N", "S")}
    rm = offers[0].roofmap
    rm, = [o.roofmap for o in S.find_lines(rm, f)]
    assert S.find_lines(rm, f) == []
    mesh = rm.to_mesh()
    assert not sum(structure_defects(mesh).values())
    for x, y in ((5.0, 4.0), (5.0, 8.0), (3.0, 6.0), (10.0, 6.0)):
        assert mesh.top_z_at(x, y) == pytest.approx(float(hip(np.array(x), np.array(y))), abs=0.08)


def test_a_step_off_the_dsm_step_is_offered_a_move_onto_it():
    rm = RoofMap([Cell("R1", shapely.box(0, 0, 11, 12), (0, 0, 5.0), "R1"), Cell("R2", shapely.box(11, 0, 20, 12), (0, 0, 7.0), "R2")], 0.0)
    o, = S.find_lines(rm, frame(two_levels))
    assert o.how == "step line" and float(o.notes[0].split("drops ")[1].split(" m")[0]) == pytest.approx(1.0, abs=0.1)
    mesh = o.roofmap.to_mesh()
    assert mesh.top_z_at(11.5, 6) == pytest.approx(5.0, abs=0.01) and mesh.top_z_at(12.5, 6) == pytest.approx(7.0, abs=0.01)
    good = RoofMap([Cell("R1", shapely.box(0, 0, 12, 12), (0, 0, 5.0), "R1"), Cell("R2", shapely.box(12, 0, 20, 12), (0, 0, 7.0), "R2")], 0.0)
    assert S.find_lines(good, frame(two_levels)) == []


def stepped_end(x, y):
    """The gable with its west end standing 0.6 m lower: 5 m deep on the south side, 3 m on the north."""
    return gable(x, y) - np.where(inside(x, y) & (((x < 5) & (y < 6)) | ((x < 3) & (y >= 6))), 0.6, 0.0)


def smeared_end():
    """The pipeline's mesh of it: on the south side the lower part runs 1 m too far east and stands only
    0.4 m lower; on the north side it is a strip 0.6 m wide, tilted the wrong way."""
    return RoofMap([Cell("S", shapely.box(6, 0, 20, 6), (0.0, T25, 5.0), "S"),
                    Cell("SL", shapely.box(0, 0, 6, 6), (0.0, T25, 4.6), "SL"),
                    Cell("N", shapely.box(0.6, 6, 20, 12), (0.0, -T25, 5.0 + 12 * T25), "N"),
                    Cell("NL", shapely.box(0, 6, 0.6, 12), (0.3, -0.2, 6.0), "NL")], 0.0)


def test_steps_between_parallel_planes_are_moved_to_the_dsm_step_also_when_the_mesh_hardly_steps():
    f = frame(stepped_end)
    report = []
    offers = {tuple(sorted(o.names)): o for o in S.find_lines(smeared_end(), f, report)}
    by = {tuple(r["faces"]): r for r in report}
    assert by[("S", "SL")]["kind"].startswith("step in the DSM") and ("S", "SL") in offers
    assert abs(by[("S", "SL")]["off_m"]) == pytest.approx(1.0, abs=0.15)
    o = offers[("N", "NL")]
    assert o.how == "step line" and "too little DSM" in o.notes[-1]
    mesh = o.roofmap.to_mesh()
    assert not sum(structure_defects(mesh).values())
    for x, y in ((1.5, 9.0), (2.5, 8.0), (4.0, 9.0)):
        assert mesh.top_z_at(x, y) == pytest.approx(float(stepped_end(np.array(x), np.array(y))), abs=0.1)


def test_a_shed_over_two_opposite_slopes_and_a_gable_over_one_plane_are_refused():
    with pytest.raises(ValueError, match="slopes two ways"):
        S.fit_prism(lopsided(), frame(gable), ["R1", "R2"], "shed")
    shed = lambda x, y: np.where(inside(x, y), 5.0 + 0.3 * y, 0.0)
    with pytest.raises(ValueError, match="one plane"):
        S.fit_prism(lopsided(), frame(shed), ["R1", "R2"], "gable")
    assert "2 plane(s)" in S.fit_prism(lopsided(), frame(gable), ["R1", "R2"], "gable").fitted["dsm"]


def test_the_loop_moves_a_ridge_before_it_asks_about_the_shape(tmp_path):
    outcome, steps, final = run(tmp_path, gable, [act("move_line"), act("dismiss", diagnosis="one gable")], lopsided(),
                                refine_order="regimes")
    assert [s["regime"] for s in steps] == ["lines", "shape"] and steps[0]["result"] == "kept"
    assert steps[0]["region"]["kind"] == "ridge_offset" and "lines regime" in steps[0]["prompt"][0]["content"]
    assert final.top_z_at(10, 6) == pytest.approx(5 + 6 * T25, abs=0.05)


# --- prisms as the DSM shows them -------------------------------------------------------------

T50 = math.tan(math.radians(50))


def hip_and_box(x, y):
    """A hip over x < 14 (sides 25 deg, ends 50 deg, eaves 5 m) and a level roof at 4 m east of it."""
    hipz = 5.0 + np.minimum(T25 * np.minimum(y, 12 - y), T50 * np.clip(np.minimum(x, 14 - x), 0, None))
    return np.where(inside(x, y), np.where(x < 14, hipz, 4.0), 0.0)


def hip_mesh(end_pitch=50.0):
    te = math.tan(math.radians(end_pitch))
    xr = 6 * T25 / T50
    return RoofMap([Cell("R1", shapely.Polygon([(0, 0), (14, 0), (14 - xr, 6), (xr, 6)]), (0.0, T25, 5.0), "R1"),
                    Cell("R2", shapely.Polygon([(xr, 6), (14 - xr, 6), (14, 12), (0, 12)]), (0.0, -T25, 5.0 + 12 * T25), "R2"),
                    Cell("R3", shapely.Polygon([(0, 0), (xr, 6), (0, 12)]), (te, 0.0, 5.0), "R3"),
                    Cell("R4", shapely.Polygon([(14, 0), (14, 12), (14 - xr, 6)]), (-te, 0.0, 5.0 + 14 * te), "R4"),
                    Cell("R5", shapely.box(14, 0, 20, 12), (0.0, 0.0, 4.0), "R5")], 0.0)


def test_the_dsm_groups_a_hip_with_its_steep_ends_and_keeps_the_lower_roof_apart():
    groups, how = S.prism_groups(S.Grid(frame(hip_and_box), hip_mesh()))
    assert sorted(map(sorted, groups)) == [["R1", "R2", "R3", "R4"], ["R5"]]
    assert how[("R1", "R2")][0] == "ridge" and how[("R1", "R3")][0] == "ridge" and how[("R4", "R5")][0] == "step"


def test_fit_prism_refuses_faces_of_two_prisms_and_half_a_prism():
    rm, f = hip_mesh(), frame(hip_and_box)
    with pytest.raises(ValueError, match="more than one prism"):
        S.fit_prism(rm, f, ["R1", "R2", "R3", "R4", "R5"], "hip")
    with pytest.raises(ValueError, match="also holds R3, R4"):
        S.fit_prism(rm, f, ["R1", "R2"], "gable")


def test_a_hip_gets_its_own_end_pitch_and_its_ridge_across_the_dsm_slopes():
    fit = S.fit_prism(hip_mesh(35.0), frame(hip_and_box), ["R1", "R2", "R3", "R4"], "hip")
    assert fit.fitted["pitch"] == pytest.approx(25, abs=1.5) and fit.fitted["end_pitch"] == pytest.approx(50, abs=4)
    assert fit.fitted["ridge_deg"] == pytest.approx(90, abs=1) and fit.after_m < fit.before_m


def test_joins_do_not_chain_through_a_face_to_join_a_valley(monkeypatch):
    rm = RoofMap([Cell(n, shapely.box(k * 5, 0, k * 5 + 5, 12), (0.0, 0.0, 5.0), n) for k, n in enumerate(["R1", "R2", "R3"])], 0.0)
    kinds = {("R1", "R2"): ("ridge", 0.5), ("R2", "R3"): ("ridge", 1.0), ("R1", "R3"): ("valley", 0.9)}
    monkeypatch.setattr(S, "_joint", lambda g, a, b, Pa, Pb: kinds.get((a, b)))
    groups, how = S.prism_groups(S.Grid(frame(gable), rm))
    assert sorted(map(sorted, groups)) == [["R1"], ["R2", "R3"]]


@pytest.mark.parametrize("name,truth", [
    ("gable", lambda x, y: 5 + T25 * np.minimum(y, 12 - y)),
    ("half_hip", lambda x, y: np.minimum(5 + T25 * np.minimum(y, 12 - y), 6.0 + T50 * np.minimum(x, 20 - x))),
    ("gambrel", lambda x, y: np.where(np.minimum(y, 12 - y) < 3, 5 + T50 * np.minimum(y, 12 - y),
                                      5 + T50 * 3 + 0.25 * (np.minimum(y, 12 - y) - 3))),
    ("lean_to", lambda x, y: np.where(y < 7, 6 + 0.27 * y, 4 + 0.27 * (y - 7))),
    ("sawtooth", lambda x, y: 5 + 0.58 * (y % 4)),
    ("butterfly", lambda x, y: 7 - 0.18 * np.minimum(y, 12 - y)),
    ("irimoya", lambda x, y: np.where(np.minimum(x, 20 - x) < 3, np.minimum(5 + T25 * np.minimum(y, 12 - y),
                                                                          5 + 0.70 * np.minimum(x, 20 - x)),
                                      5 + T25 * np.minimum(y, 12 - y))),
    ("asym_gable", lambda x, y: np.minimum(5 + 0.36 * y, 5.5 + 0.84 * (12 - y))),
])
def test_the_roof_kinds_find_their_own_shape_first(name, truth):
    from exception_agent import roofkinds as K
    X, Y = np.meshgrid(np.arange(0.125, 20, 0.25), np.arange(0.125, 12, 0.25))
    z = truth(X.ravel(), Y.ravel()) + np.random.default_rng(1).normal(0, 0.03, X.size)
    ranked = K.rank(X.ravel(), Y.ravel(), z, shapely.box(0, 0, 20, 12), 0.0)
    assert ranked[0][0].name == name and ranked[0][3] < 0.04
    shape = ranked[0][1]
    assert sum(q.area for q, _ in shape.pieces(shapely.box(0, 0, 20, 12))) == pytest.approx(240, abs=0.01)


def test_the_code_list_is_the_plateau_one():
    from exception_agent import roofkinds as K
    codes = sorted([k.code for k in K.KINDS if k.name not in K.TERRACED] + list(K.LEFT_OUT))
    assert codes == list(range(1, 29)) + [9020]
    assert sorted(k.code for k in K.KINDS if k.name in K.TERRACED) == [101, 102]      # ours: terraces
    assert K.kind_of(7).jp == "入母屋屋根" and K.kind_of("box").name == "flat"


def test_kinds_are_matched_to_the_faces_the_prism_has():
    from exception_agent import roofkinds as K
    X, Y = np.meshgrid(np.arange(0.125, 20, 0.25), np.arange(0.125, 12, 0.25))
    x, y = X.ravel(), Y.ravel()
    z = 5 + 0.3 * y + np.random.default_rng(2).normal(0, 0.03, x.size)          # one sloped plane
    ranked = K.rank(x, y, z, shapely.box(0, 0, 20, 12), 0.0, faces=(1, 2))
    assert ranked[0][0].name == "shed" and all(info["faces"] <= 2 for _, _, info, _ in ranked)
    assert "hex_pyramid" not in [k.name for k, *_ in K.rank(x, y, z, shapely.box(0, 0, 20, 12), 0.0)]   # 4 corners


def test_one_prism_at_a_time_its_lines_then_its_kind_then_the_next_prism(tmp_path):
    script = [act("move_line"), act("fit_prism", surfaces=["R1", "R2"], by="gable"), act("dismiss", diagnosis="x"),
              act("dismiss", diagnosis="y")]
    outcome, steps, final = run(tmp_path, gable, script, lopsided())
    assert [s["regime"] for s in steps][:2] == ["parts", "parts"]
    assert steps[0]["region"]["kind"] == "ridge_offset" and steps[0]["region"]["title"].startswith("Prism P1 (R1, R2), its lines first")
    assert steps[1]["region"]["kind"] == "prism" and "already are this gable" in steps[1]["error"]
    assert "This step is about P1 alone" in steps[1]["prompt"][1]["content"]
    assert steps[2]["result"] == "dismissed" and len(steps) == 3      # the prism is done: nothing left
    assert final.top_z_at(10, 6) == pytest.approx(5 + 6 * T25, abs=0.05)


def test_the_next_prism_comes_only_after_the_first_is_done(tmp_path):
    outcome, steps, _ = run(tmp_path, hip_and_box, [], hip_mesh(35.0), llm=AcceptLLM())
    titles = [s["region"]["title"] for s in steps if s["region"]]
    p1 = [k for k, t in enumerate(titles) if t.startswith("Prism P1")]
    p2 = [k for k, t in enumerate(titles) if t.startswith("Prism P2")]
    assert p1 and (not p2 or max(p1) < min(p2))
    assert any(s["region"]["kind"] == "prism" for s in steps)


def test_a_roof_kind_with_a_face_steeper_than_a_roof_is_not_listed_or_built():
    from exception_agent import roofkinds as K
    x, y = np.meshgrid(np.linspace(0.1, 19.9, 60), np.linspace(0.1, 11.9, 40))
    x, y = x.ravel(), y.ravel()
    wall_end = K.Env([K.Plane(0.0, T25, 5.0), K.Plane(math.tan(math.radians(80)), 0.0, 5.0)])
    assert K.steepest(wall_end, x, y) == pytest.approx(80, abs=0.5)
    assert K.steepest(K.Plane(0.0, T25, 5.0), x, y) == pytest.approx(25, abs=0.5)
    assert K.MAX_ROOF_DEG < 78


def test_an_edit_whose_roof_would_not_read_back_whole_is_refused():
    rm = lopsided()
    building = {"footprint": FP, "ground_z": 0.0}
    model = __import__("exception_agent.surfaces", fromlist=["build_model"]).build_model(rm.to_mesh(), 0.0)
    f = frame(gable)
    steep = RoofMap([Cell("R1", shapely.box(0, 0, 20, 7), (0.0, 0.40, 5.0), "R1"),
                     Cell("R2", shapely.box(0, 7, 18, 12), (0.0, -0.56, 5.0 + 0.40 * 7 + 0.56 * 7), "R2"),
                     Cell("R3", shapely.box(18, 7, 20, 12), (-math.tan(math.radians(82)), 0.0, 5.0 + 20 * math.tan(math.radians(82))), "R3")], 0.0)
    import exception_agent.repair_loop as RL
    orig = RL.V.frame_of
    try:
        RL.V.frame_of = lambda b: f
        why = RepairHarness._lost_roof(model, steep.to_mesh(), building)
        same = RepairHarness._lost_roof(model, rm.to_mesh(), building)
    finally:
        RL.V.frame_of = orig
    assert why is not None and "no roof face" in why and same is None


def test_a_level_prism_stays_level_unless_its_dsm_rises_a_metre():
    from exception_agent import roofkinds as K_
    gentle = lambda x, y: np.where(inside(x, y), 5.0 + 0.06 * y, 0.0)       # 0.7 m over 12 m
    steep = lambda x, y: np.where(inside(x, y), 5.0 + 0.20 * y, 0.0)        # 2.4 m over 12 m
    for truth, pitched in ((gentle, False), (steep, True)):
        S._LAST.clear()
        g = S.Grid(frame(truth), flat(5.4))
        names = [k.name for k, _, _ in S.kinds_for(g, ["R1"])]
        assert names and (names == ["flat"]) != pitched, names
        assert all(K_.kind_of(n).tier == 1 for n in names)


def test_a_step_a_few_degrees_off_the_building_directions_is_turned_onto_them():
    rm = RoofMap([Cell("R1", shapely.Polygon([(0, 0), (11.5, 0), (12.5, 12), (0, 12)]), (0, 0, 5.0), "R1"),
                  Cell("R2", shapely.Polygon([(11.5, 0), (20, 0), (20, 12), (12.5, 12)]), (0, 0, 7.0), "R2")], 0.0)
    report = []
    o, = S.find_lines(rm, frame(two_levels), report)
    assert o.how == "direction" and o.notes[0].startswith("4.8 deg off the outline's direction") and o.after_m < o.before_m
    mesh = o.roofmap.to_mesh()
    assert mesh.top_z_at(11.7, 1.0) == pytest.approx(5.0, abs=0.01) and mesh.top_z_at(12.3, 11.0) == pytest.approx(7.0, abs=0.01)
    assert not sum(structure_defects(mesh).values())
    straight = RoofMap([Cell("R1", shapely.box(0, 0, 12, 12), (0, 0, 5.0), "R1"), Cell("R2", shapely.box(12, 0, 20, 12), (0, 0, 7.0), "R2")], 0.0)
    assert S.find_lines(straight, frame(two_levels)) == []
    assert S.why_not(0.10, 0.12, "move_line_direction") is None and S.why_not(0.10, 0.14, "move_line_direction")


def test_tiny_faces_slivers_and_spikes_are_offered_to_their_neighbours():
    g6 = 5.0 + 6 * T25
    rm = RoofMap([Cell("R1", shapely.box(0, 0, 20, 5.9), (0.0, T25, 5.0), "R1"),
                  Cell("R3", shapely.box(0, 5.9, 20, 6.1), (0.0, 0.0, g6), "R3"),            # a sliver 0.2 m wide
                  Cell("R2", shapely.Polygon([(0, 6.1), (20, 6.1), (20, 12), (0.7, 12), (0.7, 11.3), (0, 11.3)]),
                       (0.0, -T25, 5.0 + 12 * T25), "R2"),
                  Cell("R4", shapely.box(0, 11.3, 0.7, 12), (0.0, 0.0, 5.0), "R4")], 0.0)    # a face of 0.49 m2
    offers = {o.sid: o for o in S.find_noise(rm, frame(gable))}
    assert set(offers) == {"R3", "R4"}
    assert offers["R4"].notes[0].startswith("R4 is 0.49 m2") and offers["R4"].names == ["R4", "R2"]
    assert "narrower than 0.5 m" in offers["R3"].notes[0]
    mesh = offers["R3"].roofmap.to_mesh()
    assert not sum(structure_defects(mesh).values())
    assert S.find_noise(lopsided(), frame(gable)) == []


def test_the_loop_cleans_noise_first(tmp_path):
    rm = RoofMap([Cell("R1", shapely.box(0, 0, 20, 6), (0.0, T25, 5.0), "R1"),
                  Cell("R2", shapely.Polygon([(0, 6), (20, 6), (20, 12), (0.7, 12), (0.7, 11.3), (0, 11.3)]),
                       (0.0, -T25, 5.0 + 12 * T25), "R2"),
                  Cell("R4", shapely.box(0, 11.3, 0.7, 12), (0.0, 0.0, 5.2), "R4")], 0.0)
    outcome, steps, final = run(tmp_path, gable, [], rm, llm=AcceptLLM())
    assert steps[0]["regime"] == "noise" and steps[0]["result"] == "kept"
    assert "noise regime" in steps[0]["prompt"][0]["content"]


def test_a_small_face_at_a_junction_goes_to_the_neighbour_whose_plane_fits_its_dsm():
    # a 1.5 m2 wedge at the west end of the ridge, between the two sides and a level west part
    wedge = shapely.Polygon([(4, 6), (6, 5.25), (6, 6.75)])
    rm = RoofMap([Cell("R1", shapely.difference(shapely.box(4, 0, 20, 6), wedge), (0.0, T25, 5.0), "R1"),
                  Cell("R2", shapely.difference(shapely.box(4, 6, 20, 12), wedge), (0.0, -T25, 5.0 + 12 * T25), "R2"),
                  Cell("R3", wedge, (0.0, 0.0, 5.0 + 6 * T25 - 0.3), "R3"),
                  Cell("R4", shapely.box(0, 0, 4, 12), (0.0, 0.0, 5.0), "R4")], 0.0)
    truth = lambda x, y: np.where(inside(x, y), np.where(x < 4, 5.0, gable(x, y)), 0.0)
    o = {o.sid: o for o in S.find_noise(rm, frame(truth))}["R3"]
    assert o.notes[0].startswith("R3 is 1.50 m2") and o.names[1] in ("R1", "R2") and o.after_m <= o.before_m + 0.03


def test_a_pointed_arm_where_faces_meet_is_a_spike():
    # R2 reaches into R1 with an arm 0.8 m wide that runs to a point
    arm = shapely.Polygon([(10, 6), (10.8, 6), (10.4, 3.5)])
    rm = RoofMap([Cell("R1", shapely.difference(shapely.box(0, 0, 20, 6), arm), (0.0, T25, 5.0), "R1"),
                  Cell("R2", shapely.union(shapely.box(0, 6, 20, 12), arm), (0.0, -T25, 5.0 + 12 * T25), "R2")], 0.0)
    o = {o.sid: o for o in S.find_noise(rm, frame(gable))}["R2"]
    assert o.names[1] == "R1" and o.pieces[0]["polygon"].area == pytest.approx(arm.area, rel=0.2)
    one = S.all_noise(rm, frame(gable))
    assert one is not None and one.after_m < one.before_m
    assert "pointed arm(s) of R2 under 1 m wide" in o.notes[0]


def test_noise_once_moved_is_not_moved_back_in_a_later_step():
    arm = shapely.Polygon([(10, 6), (10.8, 6), (10.4, 3.5)])
    rm = RoofMap([Cell("R1", shapely.difference(shapely.box(0, 0, 20, 6), arm), (0.0, T25, 5.0), "R1"),
                  Cell("R2", shapely.union(shapely.box(0, 6, 20, 12), arm), (0.0, -T25, 5.0 + 12 * T25), "R2")], 0.0)
    one = S.all_noise(rm, frame(gable))
    assert one is not None
    p, = one.pieces
    # had an earlier step moved this place off R1's plane, giving it back to R1 is refused
    back = [{"polygon": p["polygon"], "from_plane": p["plane"]}]
    assert S.all_noise(rm, frame(gable), back) is None
    # an earlier move elsewhere, or onto another plane, does not block it
    assert S.all_noise(rm, frame(gable), [{"polygon": p["polygon"], "from_plane": (9.0, 9.0, 9.0)}]) is not None
    assert S.all_noise(rm, frame(gable), [{"polygon": shapely.box(0, 0, 1, 1), "from_plane": p["plane"]}]) is not None


def test_a_long_edge_slightly_off_the_outline_is_turned_and_a_short_one_is_not():
    # a step 12 m long, 1.4 deg off the outline (0.3 m over its length): turned
    rm = RoofMap([Cell("R1", shapely.Polygon([(0, 0), (11.85, 0), (12.15, 12), (0, 12)]), (0, 0, 5.0), "R1"),
                  Cell("R2", shapely.Polygon([(11.85, 0), (20, 0), (20, 12), (12.15, 12)]), (0, 0, 7.0), "R2")], 0.0)
    o, = S.find_lines(rm, frame(two_levels))
    assert o.how == "direction" and o.notes[0].startswith("1.4 deg")
    # under 1 deg (0.5 deg here): left as it is
    rm = RoofMap([Cell("R1", shapely.Polygon([(0, 0), (11.95, 0), (12.05, 12), (0, 12)]), (0, 0, 5.0), "R1"),
                  Cell("R2", shapely.Polygon([(11.95, 0), (20, 0), (20, 12), (12.05, 12)]), (0, 0, 7.0), "R2")], 0.0)
    assert [o for o in S.find_lines(rm, frame(two_levels)) if o.how == "direction"] == []
    # a short step (1.5 m) 5 deg off is not turned
    f = frame(two_levels)
    g = S.Grid(f, rm)
    why = {}
    seg = (np.array([12.0, 5.0]), np.array([math.sin(math.radians(5)), math.cos(math.radians(5))]), -0.75, 0.75, 1.5)
    assert S._direction_offer(g, "R1", "R2", seg, why) is None and "under 2 m" in why["direction_dropped"]


def test_hip_lines_are_made_to_run_into_the_nearest_corner_of_the_outline():
    from exception_agent import roofkinds as K
    # the outline's two west corners lie 0.6 m and 0.4 m in from the rectangle around it
    area = shapely.Polygon([(0.6, 0), (20, 0), (20, 12), (0.4, 12)])
    X, Y = np.meshgrid(np.arange(0.125, 20, 0.25), np.arange(0.125, 12, 0.25))
    x, y = X.ravel(), Y.ravel()
    inn = shapely.contains_xy(area, x, y)
    x, y = x[inn], y[inn]
    z = np.minimum(5 + T25 * np.minimum(y, 12 - y), 5 + 0.70 * np.minimum(x, 20 - x))
    shape, info = K.fit_kind(K.kind_of("hip"), x, y, z, area, 0.0)
    assert info.get("hips_to_corners_m")
    for cx, cy in ((0.6, 0), (0.4, 12), (20, 0), (20, 12)):
        zs = sorted(q.eval(cx, cy) for q in K._planes_of(shape))
        assert zs[1] - zs[0] < 0.01, (cx, cy, zs)          # two planes meet there: a hip runs into the corner


def test_an_outline_edge_within_a_degree_of_the_building_direction_counts_as_it():
    f = frame(gable)
    f.theta = math.radians(0.6)            # the mean direction, 0.6 deg off the box's edges
    if hasattr(f, "_outline_dirs"):
        del f._outline_dirs
    dirs = S.outline_dirs(f)
    assert all(min(abs((d - t + math.pi / 2) % math.pi - math.pi / 2)
                   for t in (f.theta, f.theta + math.pi / 2)) < 1e-9 for d in dirs)


def test_evidence_mode_widens_the_nets_and_lets_the_llm_pick_noise_pieces():
    from exception_agent import roofkinds as K
    before = (S.NOISE_M2, S.DIR_SLACK_M, S.SHAPE_SLACK_M, K.COMPLEX_RATIO)
    try:
        S.set_agent("evidence", "loose")
        assert (S.NOISE_M2, S.DIR_SLACK_M, S.SHAPE_SLACK_M, K.COMPLEX_RATIO) == (4.0, S.FIT_CAP_M, S.FIT_CAP_M, 1.0)
        # one cap for every structure action, gains no longer asked
        assert S.why_not(0.20, 0.24, "split_surface", 0.10) is None
        assert "at most 0.05 m worse" in S.why_not(0.20, 0.26, "fit_prism")
        # a 3 m2 face (not noise under the thresholds) is listed, with its measurements
        rm = RoofMap([Cell("R1", shapely.box(0, 0, 20, 6), (0.0, T25, 5.0), "R1"),
                      Cell("R2", shapely.box(0, 6, 20, 12), (0.0, -T25, 5.0 + 12 * T25), "R2"),
                      Cell("R3", shapely.box(8, 4.5, 10, 6), (0.0, T25, 5.0), "R3")], 0.0)
        rm.cells[0].polygon = shapely.difference(rm.cells[0].polygon, shapely.box(8, 4.5, 10, 6))
        one = S.all_noise(rm, frame(gable))
        assert one is not None and any(p["from"] == "R3" and p["whole"] for p in one.pieces)
        k = next(i for i, p in enumerate(one.pieces) if p["from"] == "R3") + 1
        assert "a whole face of R3, 3.00 m2" in S._piece_text(one.pieces[k - 1])
        sub = S.noise_subset(rm, frame(gable), one, [k])
        assert len(sub.pieces) == 1 and sub.pieces[0]["from"] == "R3"
        with pytest.raises(ValueError):
            S.noise_subset(rm, frame(gable), one, [len(one.pieces) + 1])
    finally:
        S.set_agent("off")
    assert (S.NOISE_M2, S.DIR_SLACK_M, S.SHAPE_SLACK_M, K.COMPLEX_RATIO) == before


def test_evidence_mode_prompt_has_rough_guidance_only_when_loose():
    from exception_agent.repair_loop import repair_system_prompt
    try:
        for guidance, rough in (("none", False), ("loose", True)):
            S.set_agent("evidence", guidance)
            text = repair_system_prompt(0.8, 10 ** 9, 0.0, surfaces="follow-dsm", refine="structure")
            assert "it does not decide which are defects" in text and "params.faces" in text
            assert ("Rough guide" in text) is rough
            assert "a roof face under 2 m2" not in text
    finally:
        S.set_agent("off")
    assert "a roof face under 2 m2" in repair_system_prompt(0.8, 10 ** 9, 0.0, surfaces="follow-dsm", refine="structure")


def test_clean_noise_piece_numbers_are_checked_against_the_pieces_listed():
    from types import SimpleNamespace
    from exception_agent.actions import RejectedOutput
    from exception_agent.localize import Region
    from exception_agent.repair_actions import _EMPTY_PARAMS, check_in_region
    region = Region("noise@1", "noise", "noise", 1.0, "t", [], ["R1", "R2"], ["clean_noise"], faces=[40, 41],
                    data={"offer": SimpleNamespace(pieces=[{}, {}, {}])})
    act = lambda faces: {"action": "clean_noise", "reason": "r", "target": None, "geometry": None, "diagnosis": None,
                         "params": {**_EMPTY_PARAMS, "faces": faces}}
    check_in_region(act([1, 3]), region)          # piece numbers, not mesh faces
    check_in_region(act(None), region)
    with pytest.raises(RejectedOutput, match="pieces 1 to 3"):
        check_in_region(act([4]), region)


def test_best_pick_offers_the_one_kind_with_the_lowest_bic_and_nothing_when_the_mesh_is_best():
    from exception_agent import roofkinds as K
    assert K.n_params(K.fit_kind(K.kind_of("flat"), np.array([0.0, 1, 2]), np.array([0.0, 1, 0]),
                                 np.array([5.0, 5, 5]), shapely.box(0, 0, 2, 1), 0.0, refined=False)[0]) == 1
    try:
        S.set_prism_pick("best")
        # the pipeline's lopsided gable over a gable DSM: gable alone is offered
        out = S.kinds_for(S.Grid(frame(gable), lopsided()), ["R1", "R2"])
        assert [k.name for k, _, _ in out] == ["gable"] and out[0][1]["bic"] < out[0][1]["mesh_bic"]
        table = next(iter(S._LAST["bic_tables"].values()))
        assert table[0][0] == "gable" and len(table) > 1
        # a hip mesh that already is the DSM's hip: no kind beats it, the prism is not offered
        g = S.Grid(frame(hip_and_box), hip_mesh())
        assert S.kinds_for(g, ["R1", "R2", "R3", "R4"]) == []
    finally:
        S.set_prism_pick("list")


def test_rule_pick_lists_every_candidate_with_its_bic_and_states_the_rule():
    try:
        S.set_prism_pick("rule")
        g = S.Grid(frame(gable), lopsided())
        out = S.kinds_for(g, ["R1", "R2"])
        assert len(S.listed_kinds(out)) == len(out) > 3 and out[0][0].name == "gable"
        assert [i["bic"] for _, i, _ in out] == sorted(i["bic"] for _, i, _ in out)
        # the mesh that already is the DSM's hip is still listed, the mesh row among them
        S._LAST.clear()
        assert S.kinds_for(S.Grid(frame(hip_and_box), hip_mesh()), ["R1", "R2", "R3", "R4"])
    finally:
        S.set_prism_pick("list")
