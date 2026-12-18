"""Valid surfaces in the DSM: the per-surface test, the finder, the keep rule, and the surfaces
regime of the repair loop (build_part, replane_surface) on a synthetic roof with a DSM grid."""
import json

import numpy as np
import pytest

from exception_agent.builder import build
from exception_agent.config import RepairBudget
from exception_agent.fit import FitParams
from exception_agent.gate import make_gate, structure_defects
from exception_agent.llm import StubLLM
from exception_agent.mesh import Mesh
from exception_agent.region_render import dsm_closeup
from exception_agent.repair_actions import parse_repair_action
from exception_agent.repair_loop import RepairHarness
from exception_agent.roofmap import RoofMap, level
from exception_agent.surfaces import build_model, weld

shapely = pytest.importorskip("shapely")
pytest.importorskip("scipy")
from exception_agent import valid as V  # noqa: E402



@pytest.fixture(autouse=True)
def fine_detail():
    """These tests were written for every valid part of 2 m2 with the cells' outline; the tests of
    the primary-structure rules set what they need."""
    V.configure(**V.DETAIL["fine"])
    yield
    V.configure(**V.DETAIL["primary"])


FP = [[0, 0], [20, 0], [20, 12], [0, 12]]
PARAMS = dict(by=None, surface=None, surfaces=None, faces=None, also=None, pitch_deg=None, azimuth_deg=None,
              height_m=None, z_m=None, footprint_edge=None, tolerance_m=None, bounds=None)
PX, X0, Y0 = 0.05, -1.0, -1.0
XN, YN = np.meshgrid(X0 + PX / 2 + np.arange(440) * PX, Y0 + PX / 2 + np.arange(280) * PX)
FLAT = build({"parts": [{"name": "a", "footprint": None, "eave_height": 5.0, "roof": {
    "type": "flat", "rise": 0.0, "ridge_axis": None, "upslope_azimuth_deg": None}}]}, FP, 0.0)


def act(action, target=None, diagnosis=None, **p):
    return dict(action=action, reason="r", target=target, params={**PARAMS, **p}, geometry=None, diagnosis=diagnosis)


def roof(x, y):
    return np.where((x > 0) & (x < 20) & (y > 0) & (y < 12), 5.0, 0.0)


def terrace_and_skirt(x, y):
    """A level roof at 5 m with a terrace at 3.6 m on the south wall and a 20 deg skirt at the east end."""
    z = np.where((x > 3) & (x < 9) & (y > 0) & (y < 3), 3.6, roof(x, y))
    return np.where((x > 17) & (x < 20) & (y > 2) & (y < 10), 5.0 - (x - 17) * np.tan(np.radians(20)), z)


def gentle(x, y):
    """A level roof at 5 m with a part 2.5 m wide at the east end, 0.8 m lower and 6 deg steep."""
    return np.where((x > 17.5) & (x < 20) & (y > 2) & (y < 10), 4.2 - (x - 18.75) * np.tan(np.radians(6)), roof(x, y))


def grid(truth, noise=0.03):
    return truth(XN, YN) + np.random.default_rng(0).normal(0, noise, XN.shape)


def frame(truth):
    return V.Frame(grid(truth), PX, X0, Y0, shapely.Polygon(FP))


def roofmap(mesh=FLAT):
    return RoofMap.from_model(build_model(mesh, 0.0))


def stepped(east=6.0):
    """The level roof with its east half (x > 10) at another height."""
    rm = roofmap()
    rm.cut(shapely.box(10, 0, 20, 12), level(east))
    return weld(rm.to_mesh())


# --- the test itself -------------------------------------------------------------------------

def test_a_roof_that_follows_the_dsm_is_valid_and_nothing_is_proposed():
    a = V.assess(roofmap(), frame(roof))
    s = a.val.summary()
    assert s["surfaces"] == 1 and s["valid"] == 1 and s["q_valid"] > 0.99
    assert a.proposals == []


def test_the_finder_proposes_the_terrace_and_the_skirt_on_their_dsm_planes():
    a = V.assess(roofmap(), frame(terrace_and_skirt), "follow-dsm")
    assert [p.kind for p in a.proposals] == ["part", "part"]
    terrace, skirt = a.proposals
    assert list(terrace.options) == ["level"] and terrace.options["level"][2] == pytest.approx(3.6, abs=0.02)
    assert terrace.stats["area"] == pytest.approx(18.0, abs=0.5) and terrace.sign == "below"
    assert list(skirt.options) == ["plane"] and V.pitch_of(skirt.options["plane"]) == pytest.approx(20.0, abs=1.0)
    assert V.azimuth_of(skirt.options["plane"]) == pytest.approx(270.0, abs=3.0)      # it rises toward the west
    assert all(j["keep"] and j["dq_common"] > 0 for p in a.proposals for j in p.judged.values())


def test_a_surface_over_two_dsm_levels_is_not_one_plane_and_the_average_plane_is_refused():
    two = lambda x, y: np.where((x > 10) & (x < 20) & (y > 0) & (y < 12), 5.6, roof(x, y))
    val = V.Val.of(frame(two), roofmap())
    row = val.table()[0]
    assert row["state"] == "not one DSM plane" and row["valid"] is False
    j = val.judge([("refit", row["sid"], [0.0, 0.0, 5.3], None)])
    assert not j["keep"] and "not a valid surface on the new plane" in val.why_not(j)


def test_a_surface_whose_dsm_is_one_plane_off_the_mesh_plane_is_offered_that_plane():
    east = lambda x, y: np.where((x > 10) & (x < 20) & (y > 0) & (y < 12), 6.4, roof(x, y))
    a = V.assess(roofmap(stepped(6.0)), frame(east))
    states = sorted(r["state"] for r in a.val.table())
    assert states == ["one DSM plane, mesh plane off it", "valid"]
    (p,) = a.proposals
    assert p.kind == "replane" and list(p.options) == ["level"] and p.options["level"][2] == pytest.approx(6.4, abs=0.02)


def test_a_part_that_is_its_whole_surface_is_offered_as_a_replane_only():
    east = lambda x, y: np.where((x > 10) & (x < 20) & (y > 0) & (y < 12), 6.9, roof(x, y))
    a = V.assess(roofmap(stepped(6.0)), frame(east))
    assert [p.kind for p in a.proposals] == ["replane"]
    assert a.skipped.get("part that is most of its surface: offered as a re-plane") == 1


def test_keep_type_builds_a_gentle_slope_level_and_follow_dsm_builds_it_as_the_dsm_has_it():
    f = frame(gentle)
    (kept,) = V.assess(roofmap(), f, "keep-type").proposals
    (followed,) = V.assess(roofmap(), f, "follow-dsm").proposals
    assert list(kept.options) == ["level"] and kept.options["level"][2] == pytest.approx(4.2, abs=0.05)
    assert "the roof type is kept" in kept.notes[0]
    assert list(followed.options) == ["plane"] and V.pitch_of(followed.options["plane"]) == pytest.approx(6.0, abs=1.0)


def test_the_mode_follows_the_dsm_only_when_it_is_measured_or_ground_truth():
    b = {"dsm_grid": "files/b/dsm_grid.npz"}
    assert V.mode_for({**b, "dsm_source": "measured"}) == "follow-dsm" and V.mode_for({**b, "dsm_source": "gt"}) == "follow-dsm"
    assert V.mode_for({**b, "dsm_source": "predicted"}) == "keep-type" and V.mode_for(b) == "keep-type"
    assert V.mode_for({**b, "dsm_source": "measured"}, "keep-type") == "keep-type"
    assert V.mode_for({**b, "dsm_source": "measured"}, "off") is None and V.mode_for({"dsm_source": "measured"}) is None


def test_the_dsm_closeup_is_a_picture_of_the_heights_around_the_box(tmp_path):
    seen = dsm_closeup(grid(terrace_and_skirt), X0, Y0, PX, (3, 0, 9, 3), tmp_path / "d.png", [[(3, 0), (9, 0), (9, 3)]])
    assert (tmp_path / "d.png").read_bytes()[:4] == b"\x89PNG" and seen[0] < 3.6 < 5.0 < seen[1]
    assert dsm_closeup(grid(roof), X0, Y0, PX, (100, 100, 101, 101), tmp_path / "e.png") is None


def test_the_surface_actions_parse_and_need_what_they_act_on():
    assert parse_repair_action(json.dumps(act("build_part", by="level")))["params"]["by"] == "level"
    with pytest.raises(Exception, match="requires target"):
        parse_repair_action(json.dumps(act("replane_surface", by="plane")))


# --- the surfaces regime of the loop ---------------------------------------------------------

def run(tmp_path, truth, script, mesh=FLAT, source="measured", **budget):
    queue, out = tmp_path / "queue", tmp_path / "out"
    (queue / "files" / "b").mkdir(parents=True)
    np.savez_compressed(queue / "files" / "b" / "dsm_grid.npz", z=grid(truth).astype(np.float32), cell=PX, x0=X0, y0=Y0)
    sx, sy = np.meshgrid(np.arange(0.4, 20, 0.8), np.arange(0.4, 12, 0.8))
    samples = [[float(x), float(y), float(truth(x, y))] for x, y in zip(sx.ravel(), sy.ravel())]
    mesh.write_obj(queue / "files" / "b.obj")
    refs = {}
    try:
        from PIL import Image
        Image.fromarray(np.full((140, 220, 3), 90, dtype=np.uint8)).save(queue / "files" / "b" / "roof.png")
        refs = {"roof_image": "files/b/roof.png", "roof_image_frame": [-1.0, 13.0, 0.1]}
    except ImportError:
        pass
    (queue / "b.json").write_text(json.dumps({
        "id": "b", "footprint": FP, "ground_z": 0.0, "dsm_samples": samples, "_stub_reference": samples, "refs": refs,
        "dsm_source": source, "dsm_grid": "files/b/dsm_grid.npz", "attempts": [{"route": "PF", "mesh_path": "files/b.obj"}]}))
    RepairHarness(StubLLM({"b": script}), make_gate("stub", max_faces=0), out, RepairBudget(**{"refine": "surfaces", **budget}),
                  fit=FitParams(dsm_offset="none")).run_queue(queue)
    steps = out / "b" / "steps.jsonl"
    return (json.loads((out / "b" / "outcome.json").read_text()),
            [json.loads(line) for line in steps.read_text().splitlines()] if steps.is_file() else [],
            Mesh.read_obj(out / "b" / "final.obj"))


def test_the_loop_builds_the_parts_the_llm_asks_for_and_stops_when_no_region_is_left(tmp_path):
    outcome, steps, final = run(tmp_path, terrace_and_skirt, [act("build_part", by="level"), act("build_part", by="plane")])
    assert outcome["stopped_by"] == "every GT-free sub-score passes and no surface region is left"
    assert [s["regime"] for s in steps] == ["surfaces", "surfaces"] and [s["result"] for s in steps] == ["kept", "kept"]
    assert [s["region"]["kind"] for s in steps] == ["missing_part", "missing_part"]
    assert final.top_z_at(5, 1.5) == pytest.approx(3.6, abs=0.02)             # the terrace
    assert final.top_z_at(19, 6) == pytest.approx(5.0 - 2 * np.tan(np.radians(20)), abs=0.05)   # on the skirt
    assert final.top_z_at(10, 6) == pytest.approx(5.0, abs=1e-3)               # the rest keeps its plane
    assert not sum(structure_defects(final).values())
    start, end = outcome["intrinsic_start"]["data"]["valid"], outcome["intrinsic_end"]["data"]["valid"]
    assert end["q_valid"] > start["q_valid"] + 0.08 and end["surfaces"] == 3 and end["valid"] == 3
    assert steps[0]["validity"]["keep"] and steps[0]["validity"]["new"][0]["valid"]
    prompt = steps[0]["prompt"][1]["content"]
    assert "Regime this step: surfaces" in prompt and 'by "level": level at 3.60 m' in prompt
    assert any("DSM around the region" in label for label, _ in steps[0]["images"])
    pytest.importorskip("PIL")
    assert any("Roof image around the region" in label and "outline is the part" in label for label, _ in steps[0]["images"])
    assert "the DSM is followed, level or sloped" in steps[0]["prompt"][0]["content"]


def test_a_dismissed_part_is_not_built_and_not_shown_again(tmp_path):
    outcome, steps, final = run(tmp_path, terrace_and_skirt, [act("dismiss", diagnosis="equipment"),
                                                              act("dismiss", diagnosis="a tree")])
    assert [s["result"] for s in steps] == ["dismissed", "dismissed"] and len(outcome["dismissed"]) == 2
    assert final.top_z_at(5, 1.5) == pytest.approx(5.0) and len(final.faces) == len(FLAT.faces)


def test_an_option_the_region_does_not_offer_is_rejected_and_another_height_is_judged_by_the_dsm(tmp_path):
    outcome, steps, final = run(tmp_path, terrace_and_skirt, [
        act("build_part", by="plane"), act("build_part", by="level", height_m=4.4), act("build_part", by="level")])
    assert steps[0]["result"] == "rejected" and "params.by must be 'level'" in steps[0]["error"]
    assert steps[1]["result"] == "rolled_back" and not steps[1]["validity"]["keep"]      # 4.4 m is not where the DSM is
    assert steps[2]["result"] == "kept" and final.top_z_at(5, 1.5) == pytest.approx(3.6, abs=0.02)


def test_replane_surface_moves_a_surface_onto_its_dsm_plane(tmp_path):
    east = lambda x, y: np.where((x > 10) & (x < 20) & (y > 0) & (y < 12), 6.4, roof(x, y))
    mesh = stepped(6.0)
    target = next(s.id for s in build_model(mesh, 0.0).roofs() if s.centroid[0] > 10)
    outcome, steps, final = run(tmp_path, east, [act("replane_surface", target=target, by="level")], mesh=mesh)
    assert steps[0]["region"]["kind"] == "plane_off_dsm" and steps[0]["result"] == "kept"
    assert any("outline is the surface" in label for label, _ in steps[0]["images"])
    assert final.top_z_at(15, 6) == pytest.approx(6.4, abs=0.02) and final.top_z_at(5, 6) == pytest.approx(5.0, abs=1e-3)
    assert not sum(structure_defects(final).values())


def test_a_predicted_dsm_keeps_the_roof_type_and_off_never_raises_the_regime(tmp_path):
    outcome, steps, final = run(tmp_path / "p", gentle, [act("build_part", by="level")], source="predicted")
    assert steps[0]["result"] == "kept" and "by \"level\"" in steps[0]["prompt"][1]["content"]
    assert final.top_z_at(19, 6) == pytest.approx(4.2, abs=0.05) and final.top_z_at(18, 6) == pytest.approx(4.2, abs=0.05)
    outcome, steps, final = run(tmp_path / "o", terrace_and_skirt, [act("build_part", by="level")], surfaces="off")
    assert steps == [] and outcome["stopped_by"] == "every GT-free sub-score passes"


def test_the_accept_all_yardstick_builds_every_offer_and_then_stops(tmp_path):
    from exception_agent.llm import AcceptLLM
    queue, out = tmp_path / "queue", tmp_path / "out"
    (queue / "files" / "b").mkdir(parents=True)
    np.savez_compressed(queue / "files" / "b" / "dsm_grid.npz", z=grid(terrace_and_skirt).astype(np.float32), cell=PX, x0=X0, y0=Y0)
    FLAT.write_obj(queue / "files" / "b.obj")
    (queue / "b.json").write_text(json.dumps({
        "id": "b", "footprint": FP, "ground_z": 0.0, "dsm_samples": [[5.0, 5.0, 5.0]], "dsm_source": "measured",
        "dsm_grid": "files/b/dsm_grid.npz", "attempts": [{"route": "PF", "mesh_path": "files/b.obj"}]}))
    RepairHarness(AcceptLLM(), make_gate("stub", max_faces=0), out, RepairBudget(refine="surfaces"),
                  fit=FitParams(dsm_offset="none")).run_queue(queue)
    outcome = json.loads((out / "b" / "outcome.json").read_text())
    assert outcome["step_results"] == {"kept": 2} and outcome["intrinsic_end"]["data"]["valid"]["valid"] == 3


def test_the_roof_image_closeup_shows_the_same_window_as_the_dsm_closeup(tmp_path):
    PIL = pytest.importorskip("PIL")
    from PIL import Image
    from exception_agent.region_render import image_closeup
    rgb = np.zeros((140, 220, 3), dtype=np.uint8)          # 0.1 m pixels, west edge x = -1, north edge y = 13
    rgb[100:130, 40:100] = (200, 60, 60)                   # the terrace: x 3 to 9, y 0 to 3
    Image.fromarray(rgb).save(tmp_path / "roof.png")
    assert image_closeup(tmp_path / "roof.png", (-1.0, 13.0, 0.1), (3, 0, 9, 3), tmp_path / "c.png", [[(3, 0), (9, 0)]])
    shot = np.asarray(Image.open(tmp_path / "c.png").convert("RGB"))
    assert shot.shape == (448, 448, 3) and tuple(shot[224, 224]) == (200, 60, 60) and shot[20, 224].max() < 30
    assert not image_closeup(tmp_path / "roof.png", (-1.0, 13.0, 0.1), (300, 300, 301, 301), tmp_path / "d.png")


def test_a_dismissal_answers_for_its_place_whatever_offer_comes_back_there(tmp_path):
    """case03: the terrace strip dismissed as a part came back as a re-plane of the surface under it."""
    from exception_agent.localize import Region
    box = lambda x0, y0, x1, y1: shapely.box(x0, y0, x1, y1)
    region = lambda key, shape: Region(key=key, regime="surfaces", kind="plane_off_dsm", severity=1.0, title=key,
                                       lines=[], targets=["R1"], actions=["replane_surface"], shape=shape)
    h = RepairHarness(StubLLM({}), make_gate("stub", max_faces=0), tmp_path)
    h._dismissed_places = [(1, box(3, 0, 9, 3), "ground beside the eave")]
    dismissed = {}
    same = region("strip", box(3.5, 0, 9, 2.5))            # the strip itself, now a surface of its own
    assert h._same_place(same, dismissed) and dismissed["strip"]["follows_step"] == 1
    under = region("under", box(0, 0, 20, 6))              # the large surface the part lay on
    assert not h._same_place(under, dismissed) and "under" not in dismissed
    assert "At step 1 you dismissed a place of 18.0 m2 that covers 18.0 m2 of this region" in under.lines[-1]
    away = region("away", box(12, 6, 18, 11))
    assert not h._same_place(away, dismissed) and not away.lines


def test_a_dismissed_surfaces_region_leaves_its_place_with_the_loop(tmp_path):
    seen = []
    keep = RepairHarness._same_place
    try:
        RepairHarness._same_place = lambda self, r, d: seen.append(self) or keep(self, r, d)
        run(tmp_path, terrace_and_skirt, [act("dismiss", diagnosis="equipment"), act("dismiss", diagnosis="a tree")])
    finally:
        RepairHarness._same_place = keep
    places = seen[0]._dismissed_places
    assert [step for step, _, _ in places] == [1, 2] and places[0][1].area > 2 and places[1][2] == "a tree"


def test_the_closeups_show_the_building_outline_and_the_dsm_scale_leaves_the_ground_out(tmp_path):
    """case03: the terrace was the darkest grey of its close-up and was read as ground."""
    PIL = pytest.importorskip("PIL")
    from PIL import Image
    from exception_agent.region_render import image_closeup
    fp, box = shapely.Polygon(FP), (3, 0, 9, 3)             # window: x 1 to 11, y -3.5 to 6.5
    seen = dsm_closeup(grid(terrace_and_skirt), X0, Y0, PX, box, tmp_path / "d.png", footprint=fp)
    assert 3.0 < seen[0] < 3.6                              # the ground at 0 m beside the wall is not in the scale
    shot = np.asarray(Image.open(tmp_path / "d.png").convert("RGB")).astype(int)
    px = lambda x, y: shot[int((6.5 - y) / 10 * 448), int((x - 1) / 10 * 448)]
    ground, terrace, roof_ = px(6, -0.6), px(6, 1.5), px(6, 5)
    assert ground[2] > ground[0] + 40                       # outside the building: blue
    assert abs(terrace[0] - terrace[2]) < 3 and abs(roof_[0] - roof_[2]) < 3 and roof_[0] > terrace[0] + 60
    assert tuple(px(6, 0.0)) == (0, 200, 255)               # the outline along the south wall: cyan
    Image.fromarray(np.full((140, 220, 3), 90, dtype=np.uint8)).save(tmp_path / "roof.png")
    assert image_closeup(tmp_path / "roof.png", (-1.0, 13.0, 0.1), box, tmp_path / "c.png", footprint=fp)
    roof_shot = np.asarray(Image.open(tmp_path / "c.png").convert("RGB"))
    assert tuple(roof_shot[int(6.5 / 10 * 448), 224]) == (0, 200, 255) and tuple(roof_shot[100, 224]) == (90, 90, 90)


def test_a_part_at_a_wall_is_said_to_lie_inside_the_building(tmp_path):
    outcome, steps, final = run(tmp_path, terrace_and_skirt, [act("build_part", by="level"), act("build_part", by="plane")])
    prompt = steps[0]["prompt"][1]["content"]
    assert "lies inside the building and runs along the building outline for 6.1 m" in prompt
    assert "Its centre is 3.6 m above the ground" in prompt


# --- primary structures only (LIAO, 2026-12-15: "noises are reconstructed into faces") -------------

@pytest.fixture
def settings():
    before = V.configure()
    yield V.configure
    V.configure(**before)


def turned(deg=25.0):
    """A level roof at 5 m on a 20 x 12 m building turned by `deg`, with a terrace (18 m2) at a wall,
    a penthouse (8.8 m2), a round tank (5.3 m2) with a pipe run 0.5 m wide and a box of 2.6 m2 on it."""
    a = np.radians(deg)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    fp = (np.array(FP, float) @ rot.T).tolist()
    (x0, y0), (x1, y1) = np.min(fp, axis=0) - 1.0, np.max(fp, axis=0) + 1.0
    nx, ny = int((x1 - x0) / PX) // 5 * 5, int((y1 - y0) / PX) // 5 * 5
    xn, yn = np.meshgrid(x0 + PX / 2 + np.arange(nx) * PX, y0 + PX / 2 + np.arange(ny) * PX)
    u, v = xn * np.cos(a) + yn * np.sin(a), -xn * np.sin(a) + yn * np.cos(a)
    z = np.where((u > 0) & (u < 20) & (v > 0) & (v < 12), 5.0, 0.0)
    z = np.where((u > 3) & (u < 9) & (v > 0) & (v < 3), 3.6, z)
    z = np.where((u > 15) & (u < 19) & (v > 9) & (v < 11.2), 5.7, z)
    z = np.where(np.hypot(u - 6, v - 8) < 1.3, 5.8, z)
    z = np.where((u > 7) & (u < 11) & (np.abs(v - 8) < 0.25), 5.8, z)
    z = np.where((u > 12) & (u < 13.6) & (v > 6) & (v < 7.6), 5.9, z)
    z = z + np.random.default_rng(0).normal(0, 0.03, z.shape)
    flat = build({"parts": [{"name": "a", "footprint": None, "eave_height": 5.0, "roof": {
        "type": "flat", "rise": 0.0, "ridge_axis": None, "upslope_azimuth_deg": None}}]}, fp, 0.0)
    return V.Frame(z, PX, float(x0), float(y0), shapely.Polygon(fp)), roofmap(flat)


def corners(p):
    return len(p.polygon.exterior.coords) - 1


def test_the_settings_are_set_by_name_and_an_unknown_one_is_refused(settings):
    assert settings()["denoise"] == 0.0 and settings()["outline"] == "raw"
    got = settings(denoise=1.25, min_area=6, min_share=0.02, outline="regular")
    assert got == {"min_area": 6.0, "min_width": 0.75, "min_share": 0.02, "min_step": 0.0, "min_rise": 0.0,
                   "denoise": 1.25, "outline": "regular"}
    assert V.MIN_PART_M2 == 6.0 and settings(min_area=None)["min_area"] == 6.0
    with pytest.raises(ValueError):
        settings(outline="round")
    with pytest.raises(ValueError):
        settings(smooth=1)


def test_the_frame_knows_the_direction_of_its_building():
    f, _ = turned(25.0)
    assert np.degrees(f.theta) == pytest.approx(25.0, abs=0.1) and f.roof_m2 == pytest.approx(240.0, abs=2.0)


def test_regular_outlines_are_rectangles_along_the_building_and_denoising_drops_the_pipe_run(settings):
    f, rm = turned()
    raw = V.assess(rm, f, "follow-dsm").proposals
    assert len(raw) == 4 and max(corners(p) for p in raw) > 6          # staircases, the tank with its pipe run
    settings(denoise=1.25, outline="regular")
    reg = V.assess(rm, f, "follow-dsm").proposals
    terrace, penthouse = reg[0], reg[1]
    assert corners(terrace) == 4 and terrace.stats["area"] == pytest.approx(18.0, abs=1.0) and terrace.sign == "below"
    assert corners(penthouse) == 4 and penthouse.stats["area"] == pytest.approx(8.8, abs=1.1)
    side = np.asarray(terrace.polygon.exterior.coords)
    angles = np.degrees(np.arctan2(*np.diff(side, axis=0).T[::-1])) % 90
    assert np.allclose((angles - 25.0 + 45) % 90 - 45, 0.0, atol=0.5)       # every side along the building
    tank = next(p for p in reg if abs(p.stats["area"] - 5.3) < 1.5 and p is not penthouse)
    assert tank.polygon.bounds[2] - tank.polygon.bounds[0] < 4.5      # without the 4 m pipe run


def test_only_primary_structures_are_offered_when_the_floor_is_raised(settings):
    f, rm = turned()
    settings(denoise=1.75, min_area=6, min_width=1.5, min_share=0.02, outline="regular")
    assert V.part_floor(f) == pytest.approx(6.0)
    a = V.assess(rm, f, "follow-dsm")
    assert [round(p.stats["area"]) for p in a.proposals] in ([17, 7], [17, 8], [18, 8], [17, 9], [18, 9])
    settings(min_share=0.05)                                         # 5 % of 240 m2 = 12 m2: the terrace only
    assert V.part_floor(f) == pytest.approx(12.0, abs=0.2)
    assert len(V.assess(rm, f, "follow-dsm").proposals) == 1


def test_the_largest_rectangle_of_a_mask():
    m = np.zeros((6, 8), bool)
    m[1:5, 1:4] = True          # 4 x 3
    m[2:4, 1:8] = True          # 2 x 7, crossing it
    assert V.largest_rectangle(m) == (2, 4, 1, 8)
    assert V.largest_rectangle(np.zeros((3, 3), bool)) == (0, 0, 0, 0)


def test_rectangle_outlines_give_every_part_four_corners_and_the_step_floor_drops_low_ones(settings):
    f, rm = turned()
    settings(denoise=1.25, min_area=4, min_width=1.0, outline="rectangle")
    parts = V.assess(rm, f, "follow-dsm").proposals
    assert len(parts) == 3 and all(corners(p) == 4 for p in parts)       # terrace, penthouse, the tank as a box
    assert sorted(round(p.step_m, 1) for p in parts) == [0.7, 0.8, 1.4]
    settings(min_step=0.75)                                              # the penthouse stands 0.7 m off the roof
    parts = V.assess(rm, f, "follow-dsm").proposals
    assert sorted(round(p.step_m, 1) for p in parts) == [0.8, 1.4]


def test_primary_structures_are_the_default_and_fine_detail_is_a_choice(tmp_path):
    import argparse
    p = argparse.ArgumentParser()
    V.add_arguments(p)
    assert V.configure_from(p.parse_args([])) == V.DETAIL["primary"]
    assert V.OUTLINE == "rectangle" and V.PRIMARY_STEP_M == 0.8 and V.MIN_PART_M2 == 4.0
    got = V.configure_from(p.parse_args(["--surfaces-detail", "fine", "--surfaces-min-step", "0.6"]))
    assert got == {**V.DETAIL["fine"], "min_step": 0.6}
    f, rm = turned()
    V.configure(**V.DETAIL["primary"])
    parts = V.assess(rm, f, "follow-dsm").proposals
    assert parts and all(corners(p) == 4 and p.step_m >= 0.8 and p.stats["area"] >= 4.0 for p in parts)
    assert parts[0].sign == "below" and parts[0].stats["area"] == pytest.approx(18.0, abs=1.0)     # the terrace


def test_a_level_surface_takes_a_slight_tilt_only_above_the_rise_floor(settings):
    """A level roof 10 m long whose DSM is tilted 5.1 deg rises 0.9 m: followed as it is, left level under a 1 m floor."""
    tilt = lambda x, y: np.where((x > 0) & (x < 20) & (y > 0) & (y < 12), np.where(x > 10, 6.0 + (x - 15) * 0.09, 5.0), 0.0)
    mesh = stepped(6.0)
    a = V.assess(roofmap(mesh), frame(tilt), "follow-dsm")
    (p,) = [q for q in a.proposals if q.kind == "replane"]
    rise = 10 * np.tan(np.radians(V.pitch_of(p.options["plane"])))
    assert list(p.options) == ["plane"] and rise == pytest.approx(0.9, abs=0.05)
    settings(min_rise=1.0)
    a = V.assess(roofmap(mesh), frame(tilt), "follow-dsm")
    assert not [q for q in a.proposals if q.kind == "replane"]
    assert a.skipped.get("level surface whose DSM plane rises less than 1 m over it: left level") == 1
    settings(min_rise=0.5)
    assert [q.kind for q in V.assess(roofmap(mesh), frame(tilt), "follow-dsm").proposals if q.kind == "replane"]
