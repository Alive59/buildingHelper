"""The repair loop: fit measures, regime selection, localizers, rollback, rebuild as last resort,
and the final gate hidden from the LLM."""
import json

import numpy as np
import pytest

from exception_agent.builder import build
from exception_agent.config import GateThresholds, RepairBudget
from exception_agent.fit import FitParams, fit_height, fit_position, prefit_dsm, soft_min, vertical_offset
from exception_agent.gate import make_gate
from exception_agent.intrinsic import IntrinsicScorer
from exception_agent.llm import StubLLM
from exception_agent.localize import localize
from exception_agent.mesh import Mesh
from exception_agent.repair_actions import REPAIR_SCHEMA, check_in_region, parse_repair_action
from exception_agent.repair_loop import RepairHarness
from exception_agent.actions import RejectedOutput
from exception_agent.surfaces import build_model

pytest.importorskip("shapely")

FP = [[0, 0], [10, 0], [10, 6], [0, 6]]
PARAMS = dict(by=None, surface=None, surfaces=None, faces=None, also=None, pitch_deg=None, azimuth_deg=None,
              height_m=None, z_m=None, footprint_edge=None, tolerance_m=None, bounds=None)


def spec(kind, rise=0.0, eave=5.0):
    return {"parts": [{"name": "a", "footprint": None, "eave_height": eave, "roof": {
        "type": kind, "rise": rise, "ridge_axis": "long" if kind in ("gable", "hip") else None,
        "upslope_azimuth_deg": None}}]}


def act(action, target=None, geometry=None, diagnosis=None, **p):
    return dict(action=action, reason="r", target=target, params={**PARAMS, **p}, geometry=geometry, diagnosis=diagnosis)


GABLE = build(spec("gable", 2.0), FP, 0.0)
XS, YS = np.meshgrid(np.arange(0.25, 10, 0.5), np.arange(0.25, 6, 0.5))
DSM = [[float(x), float(y), GABLE.top_z_at(x, y)] for x, y in zip(XS.ravel(), YS.ravel())]


def building(bid="b"):
    return {"id": bid, "footprint": FP, "ground_z": 0.0, "dsm_samples": DSM, "_stub_reference": DSM}


def holed():
    return Mesh(list(GABLE.vertices), GABLE.faces[:-2])     # one roof plane gone


def run(tmp_path, meshes: dict, script: dict, fit=FitParams(dsm_offset="none"), entry_of=None, **budget):
    """The loop tests use the DSM as given: a roof 3 m too high everywhere is their geometry defect,
    and the vertical pre-fit would take it for the terrain offset. The pre-fit has its own tests."""
    queue = tmp_path / "queue"
    (queue / "files").mkdir(parents=True)
    for bid, mesh in meshes.items():
        entry = (entry_of or building)(bid)
        if mesh is not None:
            mesh.write_obj(queue / "files" / f"{bid}.obj")
            entry["attempts"] = [{"route": "AR", "mesh_path": f"files/{bid}.obj"}]
        (queue / f"{bid}.json").write_text(json.dumps(entry))
    out = tmp_path / "out"
    RepairHarness(StubLLM(script), make_gate("stub"), out, RepairBudget(**budget), fit=fit).run_queue(queue)
    read = lambda bid: (json.loads((out / bid / "outcome.json").read_text()),
                        [json.loads(l) for l in (out / bid / "steps.jsonl").read_text().splitlines()]
                        if (out / bid / "steps.jsonl").is_file() else [])
    return {bid: read(bid) for bid in meshes}


# --- fit measures and regime selection -------------------------------------------------------

def test_fit_measures_are_one_for_a_mesh_that_matches_its_inputs():
    b = building()
    assert fit_position(GABLE, b)[0] == pytest.approx(1.0)
    assert fit_height(GABLE, b)[0] == pytest.approx(1.0)
    assert soft_min([1.0, 1.0]) == 1.0 and 0.5 <= soft_min([0.5, 1.0]) < 0.53


def test_fit_height_measures_the_roof_against_a_flat_box():
    b = building()
    flat6 = build(spec("flat", 0, 6.0), FP, 0.0)           # the flat box at the median DSM height
    q6, data = fit_height(flat6, b)
    assert data["share_of_flat_box"] == pytest.approx(1.0, abs=0.01) and q6 == pytest.approx(0.708, abs=0.01)
    assert q6 < 0.8 < fit_height(GABLE, b)[0]              # a box fails on a gabled roof, the gable passes
    assert fit_height(flat6, b, FitParams(dsm_tolerance_m=1.0))[0] == pytest.approx(1.0)
    q9, data = fit_height(build(spec("flat", 0, 9.0), FP, 0.0), b)
    assert q9 < q6 and data["mean_m"] == pytest.approx(3.0, abs=0.01)
    assert fit_height(GABLE, {**b, "dsm_samples": []})[0] is None
    level = {**b, "dsm_samples": [[x, y, 6.0 + 0.1 * ((i % 3) - 1)] for i, (x, y, _) in enumerate(DSM)]}
    assert fit_height(flat6, level)[0] > 0.9               # a flat roof with DSM noise: the box is right


def test_fit_height_leaves_the_floor_seen_through_a_hole_to_topology():
    q, data = fit_height(holed(), building())
    assert q == pytest.approx(1.0) and data["covered"] < data["samples"]


def test_fit_position_drops_when_the_mesh_leaves_the_footprint():
    narrow = Mesh([(x * 0.7, y, z) for x, y, z in GABLE.vertices], GABLE.faces)
    q, data = fit_position(narrow, building())
    assert q < 0.5 and data["uncovered_m2"] == pytest.approx(18.0, abs=0.1) and data["outside_m2"] == 0
    shifted = Mesh([(x + 2, y, z) for x, y, z in GABLE.vertices], GABLE.faces)
    assert fit_position(shifted, building())[1]["outside_m2"] == pytest.approx(12.0, abs=0.1)


def test_lowest_failing_subscore_picks_the_regime():
    scorer, b = IntrinsicScorer(), building()
    assert scorer(GABLE, b).passed and scorer(GABLE, b).regime_order() == []
    assert scorer(holed(), b).regime_order() == ["topology"]
    high_and_narrow = Mesh([(x * 0.7, y, z + (4 if z > 0 else 0)) for x, y, z in GABLE.vertices], GABLE.faces)
    r = scorer(high_and_narrow, b)
    from exception_agent.intrinsic import REGIME_OF
    assert set(r.regime_order()) == {"position", "geometry"} and r.regime_order()[0] == REGIME_OF[r.failing()[0][0]]
    over = IntrinsicScorer(GateThresholds(max_faces=8))(GABLE, b)
    assert over.subscores["q_faces"] == 0.5 and "face budget" in over.regime_order()


# --- localizers ------------------------------------------------------------------------------

def test_topology_localizer_names_the_hole_and_its_surfaces():
    regions = localize("topology", build_model(holed(), 0.0), building())
    assert [r.kind for r in regions] == ["hole"]
    r = regions[0]
    assert r.targets[0] == "H1" and "close_hole" in r.actions and len(r.edges) == 4 and r.bbox is not None


def two_cracked_boxes():
    """Two boxes side by side; on each the roof has let go of the south wall by 2 cm."""
    part = lambda name, x0, x1: {"name": name, "footprint": [[x0, 0], [x1, 0], [x1, 6], [x0, 6]], "eave_height": 5.0,
                                 "roof": {"type": "flat", "rise": 0, "ridge_axis": None, "upslope_azimuth_deg": None}}
    mesh = build({"parts": [part("a", 0, 4), part("b", 6, 10)]}, FP, 0.0)
    for off in (0, 8):
        n = len(mesh.vertices)
        mesh.vertices += [(*mesh.vertices[off + 4][:2], 5.02), (*mesh.vertices[off + 5][:2], 5.02)]
        lifted = {off + 4: n, off + 5: n + 1}
        base = 12 * (off // 8)
        mesh.faces[base + 10:base + 12] = [tuple(lifted.get(i, i) for i in f) for f in mesh.faces[base + 10:base + 12]]
    return mesh


def test_cracks_list_their_siblings_for_also():
    regions = localize("topology", build_model(two_cracked_boxes(), 0.0), building())
    cracks = [r for r in regions if r.kind == "crack"]
    assert len(cracks) == 2 and cracks[0].similar == [cracks[1].targets[0]]
    assert [r.kind for r in regions if r.kind != "crack"] == ["separate_part"]


def test_geometry_localizer_ranks_the_roof_surface_that_is_off():
    mesh = build(spec("flat", 0, 9.0), FP, 0.0)
    (r,) = localize("geometry", build_model(mesh, 0.0), building())
    assert r.kind == "roof_off_dsm" and r.targets[0] == "R1" and "3.00 m above the DSM" in "\n".join(r.lines)
    assert localize("geometry", build_model(GABLE, 0.0), building()) == []


def test_position_localizer_reports_the_uncovered_footprint_with_its_edges_and_walls():
    narrow = Mesh([(x * 0.7, y, z) for x, y, z in GABLE.vertices], GABLE.faces)
    (r,) = localize("position", build_model(narrow, 0.0), building())
    assert r.kind == "uncovered_footprint" and r.actions == ["extend_to_footprint", "snap_wall"]
    assert "footprint edge 1" in "\n".join(r.lines) and any(t.startswith("W") for t in r.targets)


def test_wall_localizer_finds_a_lean():
    leaning = Mesh([(x + (0.5 if z > 0 and x > 5 else 0), y, z) for x, y, z in build(spec("flat"), FP, 0.0).vertices],
                   build(spec("flat"), FP, 0.0).faces)
    regions = localize("walls", build_model(leaning, 0.0), building())
    assert [r.kind for r in regions] == ["leaning_wall"] and "straighten_wall" in regions[0].actions


# --- the answer schema -----------------------------------------------------------------------

def test_answers_must_stay_inside_the_region():
    (region,) = localize("topology", build_model(holed(), 0.0), building())
    check_in_region(parse_repair_action(json.dumps(act("close_hole", "H1", by="patch"))), region)
    for bad, msg in ((act("close_hole", "H9", by="patch"), "not part of this region"),
                     (act("refit_plane", "R1"), "not an action for this region"),
                     (act("close_hole", "H1", by="extend", surface="R7"), "params.surface"),
                     (act("remove_faces", faces=[999]), "outside this region"),
                     (act("close_hole", "H1", by="patch", also=["H2"]), "params.also")):
        with pytest.raises(RejectedOutput, match=msg):
            check_in_region(parse_repair_action(json.dumps(bad)), region)
    with pytest.raises(RejectedOutput, match="diagnosis"):
        parse_repair_action(json.dumps(act("dismiss")))
    assert set(REPAIR_SCHEMA["required"]) == {"action", "reason", "target", "params", "geometry", "diagnosis"}


# --- the loop --------------------------------------------------------------------------------

def test_local_fix_is_kept_and_the_final_gate_stays_hidden(tmp_path):
    (outcome, steps), = run(tmp_path, {"a": holed()}, {"a": [act("close_hole", "H1", by="patch")]}).values()
    assert outcome["outcome"] == "accepted" and outcome["provenance"] == "agent_local"
    assert outcome["stopped_by"] == "every GT-free sub-score passes" and outcome["steps"] == 1
    assert steps[0]["result"] == "kept" and steps[0]["regime"] == "topology"
    assert steps[0]["intrinsic_after"]["index"] > steps[0]["intrinsic_before"]["index"]
    assert outcome["final_gate"]["passed"]
    seen = json.dumps(steps[0]["prompt"])
    for hidden in ("BRICE", "BMQI", "_stub_reference", "final_gate", "similarity"):
        assert hidden not in seen
    assert "REGION: H1" in steps[0]["prompt"][1]["content"] and len(steps[0]["images"]) >= 2


def test_a_passing_pipeline_mesh_goes_straight_to_the_final_gate(tmp_path):
    (outcome, steps), = run(tmp_path, {"a": GABLE}, {}).values()
    assert outcome["outcome"] == "accepted" and outcome["provenance"] == "pipeline"
    assert outcome["steps"] == 0 and steps == []


def test_an_edit_that_lowers_the_index_is_rolled_back_and_the_region_returns(tmp_path):
    mesh = build(spec("flat", 0, 9.0), FP, 0.0)
    script = {"a": [act("set_plane", "R1", height_m=14.0), act("refit_plane", "R1")]}
    (outcome, steps), = run(tmp_path, {"a": mesh}, script).values()
    assert [s["result"] for s in steps[:2]] == ["rolled_back", "kept"]
    assert steps[0]["intrinsic_after"]["data"]["q_fitH"]["excess_mean_m"] > steps[0]["intrinsic_before"]["data"]["q_fitH"]["excess_mean_m"]
    assert steps[1]["intrinsic_before"] == steps[0]["intrinsic_before"]           # the mesh is as before
    assert "Earlier tries on this region" in steps[1]["prompt"][1]["content"]
    assert "ROLLED BACK" in steps[1]["prompt"][1]["content"]
    assert outcome["step_results"] == {"rolled_back": 1, "kept": 1}
    assert outcome["intrinsic_end"]["failing"] == ["q_fitH"]      # one flat plane under a gabled DSM still fails


def test_rebuild_is_refused_while_a_region_is_open(tmp_path):
    mesh = build(spec("flat", 0, 9.0), FP, 0.0)
    script = {"a": [act("rebuild_full", geometry=spec("gable", 2.0)), act("refit_plane", "R1")]}
    (outcome, steps), = run(tmp_path, {"a": mesh}, script).values()
    assert steps[0]["result"] == "rejected" and "only when no region is left" in steps[0]["error"]
    assert steps[1]["result"] == "kept" and outcome["provenance"] == "agent_local"


def test_dismissed_region_is_not_raised_again_and_rebuild_must_beat_the_pipeline_mesh(tmp_path):
    mesh = build(spec("flat", 0, 9.0), FP, 0.0)
    script = {"a": [act("dismiss", diagnosis="roof equipment"),
                    act("rebuild_full", geometry=spec("flat", 0, 12.0)),      # worse than the pipeline mesh
                    act("rebuild_full", geometry=spec("gable", 2.0))]}        # better
    (kept_type, steps), = run(tmp_path / "keep", {"a": mesh}, script, roof_type="keep").values()
    assert [s["result"] for s in steps] == ["dismissed", "discarded", "discarded"]     # level to pitched: not while the type is kept
    assert kept_type["provenance"] == "pipeline"
    (outcome, steps), = run(tmp_path / "evidence", {"a": mesh}, script).values()      # the DSM is a clean gable: strong evidence
    assert [s["result"] for s in steps] == ["dismissed", "discarded", "kept"]
    assert steps[1]["region"] is None and "No region is open" in steps[1]["prompt"][1]["content"]
    assert outcome["dismissed"][0]["diagnosis"] == "roof equipment"
    assert outcome["provenance"] == "agent_rebuild" and outcome["outcome"] == "accepted"


def test_rebuilds_are_capped_and_a_failed_final_gate_goes_to_human_review(tmp_path):
    mesh = build(spec("flat", 0, 9.0), FP, 0.0)
    worse = act("rebuild_full", geometry=spec("flat", 0, 12.0))
    script = {"a": [act("dismiss", diagnosis="x"), worse, worse, worse]}
    (outcome, steps), = run(tmp_path, {"a": mesh}, script).values()
    assert [s["result"] for s in steps] == ["dismissed", "discarded", "discarded"]
    assert outcome["stopped_by"] == "no region left and the rebuild tries are used"
    assert outcome["outcome"] == "human_review" and outcome["provenance"] == "pipeline"
    assert not outcome["final_gate"]["passed"] and outcome["human_agrees"] is None


def test_a_region_is_set_aside_after_its_tries(tmp_path):
    mesh = build(spec("flat", 0, 9.0), FP, 0.0)
    bad = act("set_plane", "R1", height_m=14.0)
    (outcome, steps), = run(tmp_path, {"a": mesh}, {"a": [bad, bad, bad]}, max_steps=4).values()
    assert [s["result"] for s in steps[:2]] == ["rolled_back", "rolled_back"]
    assert steps[2]["region"] is None and outcome["set_aside"]          # third step: no region left


def test_give_up_stops_with_the_current_mesh_and_no_pipeline_mesh_opens_rebuild(tmp_path):
    res = run(tmp_path, {"a": holed(), "b": None},
              {"a": [act("give_up", diagnosis="inputs disagree")], "b": [act("rebuild_full", geometry=spec("gable", 2.0))]})
    outcome, steps = res["a"]
    assert outcome["stopped_by"] == "give_up" and outcome["diagnosis"] == "inputs disagree"
    assert outcome["outcome"] == "human_review" and steps[0]["result"] == "give_up"
    outcome, steps = res["b"]
    assert steps[0]["result"] == "kept" and outcome["provenance"] == "agent_rebuild" and outcome["outcome"] == "accepted"


def test_also_closes_the_other_cracks_in_one_step(tmp_path):
    mesh = two_cracked_boxes()
    script = {"a": [act("dismiss", diagnosis="two buildings on one lot"),
                    act("close_hole", "H1", by="stitch", tolerance_m=0.05, also=["H2"])]}
    (outcome, steps), = run(tmp_path, {"a": mesh}, script).values()
    assert [s["result"] for s in steps[:2]] == ["dismissed", "kept"]
    assert "same action carried out on 1 of 1 other holes" in steps[1]["notes"][-1]
    final = build_model(Mesh.read_obj(outcome["mesh_path"]), 0.0)
    assert not final.holes and len(final.components) == 2      # both cracks closed, both boxes kept


def test_server_run_and_analyze_with_the_repair_loop(tmp_path):
    from exception_agent import analyze, server_run
    from tests.test_server_run import make_case
    cases = tmp_path / "cases"
    make_case(cases / "case_A", "case_A")
    server_run.main(["--cases", str(cases), "--queue", str(tmp_path / "q"), "--out", str(tmp_path / "run"),
                     "--llm", "stub", "--scorer", "stub", "--steps", "2", "--rebuilds", "0"])
    info = json.loads((tmp_path / "run/run_info.json").read_text())
    assert info["budget"]["rebuilds"] == 0 and info["fit"]["dsm_offset"] == "fit"
    assert info["loop"] == "repair" and info["budget"]["steps"] == 2 and info["fit"]["dsm_tolerance_m"] == 0.0
    result = analyze.analyze(tmp_path / "run")
    (case,) = result["cases"]
    assert case["start_index"] is not None and case["final_gate"] and analyze.is_repair(result)
    assert "final_gate" in analyze.report_markdown(result)


def test_topology_passes_only_when_exactly_closed():
    from exception_agent.intrinsic import IntrinsicReport
    subs = {"q_topo": 0.95, "q_topoR": 0.95, "q_semantic": 0.9, "q_reg": 0.9, "q_fitP": 0.9,
            "q_fitH": 0.9, "q_faces": 1.0}
    report = IntrinsicReport(subscores=subs, index=0.9, faces=80, max_faces=256, threshold=0.8,
                             mode="builtin", data={})
    assert [name for name, _ in report.failing()] == ["q_topo"]
    assert not report.passed
    assert report.regime_order()[0] == "topology"
    report.subscores["q_topo"] = 1.0
    assert report.passed


# --- vertical offset pre-fit -----------------------------------------------------------------

def lifted(bid="b", lift=2.5, dsm=DSM):
    """The same building with a DSM that sits `lift` metres higher: a terrain offset."""
    return {**building(bid), "dsm_samples": [[x, y, z + lift] for x, y, z in dsm], "height_m": 9.5}


def test_prefit_removes_a_constant_offset_and_leaves_the_entry_alone():
    b = lifted()
    assert fit_height(GABLE, b)[0] < 0.8                      # the DSM as given: 2.5 m off everywhere
    off, info = vertical_offset(GABLE, b, FitParams())
    assert off == pytest.approx(-2.5) and info["rmse_before_m"] == pytest.approx(2.5) and info["rmse_after_m"] < 1e-6
    fitted, _ = prefit_dsm(GABLE, b, FitParams())
    q, data = fit_height(GABLE, fitted)
    assert q == pytest.approx(1.0) and data["offset_m"] == pytest.approx(-2.5)
    assert fitted["height_m"] == pytest.approx(7.0) and b["dsm_samples"][0][2] == DSM[0][2] + 2.5
    assert prefit_dsm(GABLE, b, FitParams(dsm_offset="none"))[0] is b
    assert prefit_dsm(GABLE, fitted, FitParams())[0] is fitted  # fitted once, then kept


def test_prefit_needs_enough_covered_samples():
    b = {**building(), "dsm_samples": [[x, y, z + 2.5] for x, y, z in DSM[:5]]}
    assert vertical_offset(GABLE, b, FitParams())[0] == 0.0


def test_loop_fits_the_offset_once_on_the_pipeline_mesh(tmp_path):
    (outcome, steps), = run(tmp_path, {"a": GABLE}, {}, fit=FitParams(), entry_of=lifted).values()
    assert outcome["steps"] == 0 and outcome["dsm_offset_m"] == pytest.approx(-2.5)
    assert outcome["intrinsic_start"]["subscores"]["q_fitH"] == pytest.approx(1.0)
    (outcome, steps), = run(tmp_path / "raw", {"a": GABLE}, {"a": [act("give_up", diagnosis="d")]},
                            entry_of=lifted).values()
    assert steps[0]["regime"] == "geometry" and outcome["dsm_offset_m"] == 0.0


def test_a_wrong_roof_shape_still_fails_after_the_prefit(tmp_path):
    steep = build(spec("gable", 6.0), FP, 0.0)
    dsm = [[x, y, steep.top_z_at(x, y)] for x, y, _ in DSM]
    flat = build(spec("flat", 0, 5.0), FP, 0.0)
    (outcome, steps), = run(tmp_path, {"a": flat}, {"a": [act("give_up", diagnosis="d")]}, fit=FitParams(),
                            entry_of=lambda bid: lifted(bid, 2.5, dsm)).values()
    assert steps[0]["regime"] == "geometry" and outcome["dsm_offset_m"] < -2.5
    assert "already shifted by" in steps[0]["prompt"][1]["content"]


# --- what counts as a gain, valid snap pairs, removal with a patch ----------------------------

def _report(**subs):
    from exception_agent.intrinsic import IntrinsicReport
    base = {"q_topo": 1.0, "q_topoR": 1.0, "q_semantic": 0.9, "q_reg": 0.9, "q_fitP": 0.6, "q_fitH": 0.9, "q_faces": 1.0}
    base.update(subs)
    return IntrinsicReport(subscores=base, index=soft_min(base.values()), faces=80, max_faces=256, threshold=0.8,
                           mode="builtin", data={})


def test_an_edit_is_kept_only_when_it_gains_something():
    from exception_agent.repair_loop import _no_gain
    whole, open_ = build_model(GABLE, 0.0), build_model(holed(), 0.0)
    assert "no sub-score rose" in _no_gain(_report(), _report(), whole, whole)
    assert _no_gain(_report(), _report(q_fitP=0.7), whole, whole) is None
    assert _no_gain(_report(), _report(), open_, whole) is None                  # a hole went away
    assert "index dropped" in _no_gain(_report(), _report(q_fitP=0.5), whole, whole)
    assert "q_semantic fell below" in _no_gain(_report(), _report(q_fitH=0.95, q_semantic=0.7), whole, whole)
    assert _no_gain(_report(), _report(q_fitP=0.75, q_faces=0.95), whole, whole) is None   # a clear gain outweighs it


def test_a_gain_in_a_term_of_q_fitP_is_kept_only_when_it_outweighs_what_other_scores_lose():
    from exception_agent.repair_loop import _no_gain
    whole = build_model(GABLE, 0.0)

    def rep(q_area, **subs):
        r = _report(**subs)
        r.data["q_fitP"] = {"q_area": q_area, "q_boundary": 0.6}
        return r
    assert _no_gain(rep(0.70), rep(0.75), whole, whole) is None
    assert _no_gain(rep(0.70), rep(0.75, q_fitH=0.88), whole, whole) is None        # +0.05 against -0.02
    why = _no_gain(rep(0.70), rep(0.703, q_semantic=0.895), whole, whole)           # +0.003 against -0.005
    assert "q_semantic fell" in why and "closer to the footprint" in why
    assert "no closer to the footprint" in _no_gain(rep(0.70), rep(0.7004), whole, whole)


def test_the_farthest_position_piece_comes_first_when_the_distance_holds_the_score():
    from exception_agent.fit import fit_position
    from exception_agent.localize import localize
    # a 10 x 8 box whose plan has a long thin overhang (far, small) and a wide shallow one (near, large)
    fp = [[0, 0], [10, 0], [10, 8], [0, 8]]
    plan = [[0, -1], [10, -1], [10, 3.5], [14, 3.5], [14, 4.5], [10, 4.5], [10, 8], [0, 8]]
    mesh = build(spec("flat", 0.0), plan, 0.0)
    building = {"id": "b", "footprint": fp, "ground_z": 0.0}
    _, data = fit_position(mesh, building)
    assert data["q_boundary"] < data["q_area"]
    regions = localize("position", build_model(mesh, 0.0), building, GateThresholds(), FitParams())
    assert regions[0].bbox[2] > 13.9 and "farthest piece" in regions[0].lines[0]
    assert regions[1].bbox[1] < -0.9 and "farthest piece" not in regions[1].lines[0]


def test_position_region_lists_the_wall_and_edge_pairs_snap_wall_takes():
    narrow = build(spec("gable", 2.0), [[0, 0], [8, 0], [8, 6], [0, 6]], 0.0)
    (r,) = localize("position", build_model(narrow, 0.0), building())
    text = "\n".join(r.lines)
    pairs = [l for l in r.lines if "-> footprint edge" in l]
    assert "snap_wall takes only these pairs here" in text and pairs and "snap_wall" in r.actions
    assert all("footprint edge 1" in l for l in pairs if "0 deg apart" in l and "2.00 m" in l)
    assert any("footprint edge 1: 0 deg apart, the wall would move 2.00 m" in l for l in pairs)


def test_remove_faces_can_patch_the_gap_it_leaves():
    from exception_agent.local_fix import apply_local_fix
    model = build_model(GABLE, 0.0)
    faces = list(model.surfaces["R1"].faces)
    action = act("remove_faces", faces=faces, by="patch")
    removed = apply_local_fix(model, action, building())
    assert build_model(removed.mesh, 0.0).holes
    mesh, notes = RepairHarness._patch_gap(model, removed.mesh, action, building(), [])
    assert not build_model(mesh, 0.0).holes and "patched 1 loop" in notes[-1]


# --- footprint actions -----------------------------------------------------------------------

def test_clip_and_extend_bring_a_shifted_mesh_back_to_its_footprint(tmp_path):
    from exception_agent.footprint_fix import clip_to_footprint, extend_to_footprint
    shifted = Mesh([(x + 2, y, z) for x, y, z in GABLE.vertices], GABLE.faces)
    b = building()
    model = build_model(shifted, 0.0)
    outside = next(r for r in localize("position", model, b) if r.kind == "outside_footprint")
    assert outside.actions[0] == "clip_to_footprint" and outside.shape.area == pytest.approx(12.0, abs=0.1)
    clipped, notes = clip_to_footprint(model, b, outside.shape)
    assert fit_position(clipped, b)[1]["outside_m2"] == pytest.approx(0.0, abs=0.01) and "pulled onto" in notes[0]
    model = build_model(clipped, 0.0)
    assert not model.holes and not model.degenerate_faces          # still one closed solid
    missing = next(r for r in localize("position", model, b) if r.kind == "uncovered_footprint")
    extended, _ = extend_to_footprint(model, b, missing.shape)
    q, data = fit_position(extended, b)
    assert q > 0.99 and data["uncovered_m2"] == pytest.approx(0.0, abs=0.01)
    model = build_model(extended, 0.0)
    assert not model.holes and not model.degenerate_faces and IntrinsicScorer()(extended, b).passed
    script = {"a": [act("extend_to_footprint"), act("clip_to_footprint")]}     # the uncovered area comes first
    (outcome, steps), = run(tmp_path, {"a": shifted}, script).values()
    assert [s["result"] for s in steps] == ["kept", "kept"] and outcome["outcome"] == "accepted"


def test_collapse_degenerate_restitches_the_neighbours():
    from exception_agent.local_fix import collapse_degenerate
    V = np.array([[0, 0, 0], [2, 0, 0], [1, 0, 0], [1, 1, 0], [1, -1, 0]], dtype=float)
    # the flat face (0, 2, 1) sits on the edge (0, 1) of the face below; above, the edge is already split
    F = [(0, 2, 3), (2, 1, 3), (0, 1, 2), (0, 4, 1)]
    faces, gone = collapse_degenerate(V, F)
    assert gone == 1 and len(faces) == 4
    edges = {}
    for f in faces:
        for i in range(3):
            edges[frozenset((f[i], f[(i + 1) % 3]))] = edges.get(frozenset((f[i], f[(i + 1) % 3])), 0) + 1
    assert edges[frozenset((0, 2))] == 2 and edges[frozenset((2, 1))] == 2 and frozenset((0, 1)) not in edges


def test_clip_and_extend_cut_an_edge_where_no_vertex_stands_in_the_area():
    from exception_agent.footprint_fix import clip_to_footprint, extend_to_footprint
    from exception_agent.repair_loop import defect_count
    # the mesh outline runs straight across a concave corner of the footprint: 2 m2 outside, no vertex in it
    fp = [[0, 0], [10, 0], [10, 10], [5, 10], [5, 5], [0, 5]]
    mesh = build(spec("flat", 0.0), [[0, 0], [10, 0], [10, 10], [5, 10], [5, 7], [3, 5], [0, 5]], 0.0)
    building = {"id": "b", "footprint": fp, "ground_z": 0.0}
    before, data = fit_position(mesh, building)
    region = next(r for r in localize("position", build_model(mesh, 0.0), building, GateThresholds(), FitParams())
                  if r.kind == "outside_footprint")
    out, notes = clip_to_footprint(build_model(mesh, 0.0), building, region.shape)
    after, data2 = fit_position(out, building)
    assert "got a new vertex" in notes[0] and after > 0.95 and data2["outside_m2"] < 0.1 < data["outside_m2"]
    assert defect_count(build_model(out, 0.0)) == 0
    # and across a convex corner: 2 m2 of the footprint not covered, no vertex to push out
    fp = [[0, 0], [10, 0], [10, 10], [0, 10]]
    mesh = build(spec("flat", 0.0), [[0, 0], [10, 0], [10, 8], [8, 10], [0, 10]], 0.0)
    building = {"id": "b", "footprint": fp, "ground_z": 0.0}
    before, data = fit_position(mesh, building)
    region = next(r for r in localize("position", build_model(mesh, 0.0), building, GateThresholds(), FitParams())
                  if r.kind == "uncovered_footprint")
    out, notes = extend_to_footprint(build_model(mesh, 0.0), building, region.shape)
    after, data2 = fit_position(out, building)
    assert "got a new vertex" in notes[0] and after > 0.95 and data2["uncovered_m2"] < 0.1
    assert defect_count(build_model(out, 0.0)) == 0


def test_q_topo_stays_below_one_while_the_gate_would_count_a_structure_defect():
    b = {"id": "b", "footprint": FP, "ground_z": 0.0, "dsm_samples": DSM}
    sound = IntrinsicScorer(GateThresholds())(GABLE, b)
    assert sum(sound.data["q_topo"].values()) == 0
    faces = list(GABLE.faces)
    a, c, d = faces[0]
    flipped = Mesh(GABLE.vertices, [(a, d, c)] + faces[1:])            # one face wound against its neighbours
    rep = IntrinsicScorer(GateThresholds())(flipped, b)
    assert rep.data["q_topo"]["inconsistent_edges"] > 0 and rep.subscores["q_topo"] < 1.0
    assert "q_topo" in [k for k, _ in rep.failing()]
    assert make_gate("stub").evaluate(flipped, b).passed is False


def test_an_edit_outside_topology_may_not_leave_new_structure_defects():
    from exception_agent.repair_loop import _no_gain
    whole = build_model(GABLE, 0.0)

    def rep(n, **subs):
        r = _report(**subs)
        r.data["q_topo"] = {"open_edges": n, "non_manifold_edges": 0, "degenerate_faces": 0, "inconsistent_edges": 0}
        return r
    why = _no_gain(rep(0), rep(3, q_fitP=0.75), whole, whole, "position")
    assert "3 more open" in why
    assert _no_gain(rep(0), rep(3, q_fitP=0.75), whole, whole, "topology") is None
    assert _no_gain(rep(3), rep(3, q_fitP=0.75), whole, whole, "position") is None


def test_only_a_topology_edit_may_take_the_mesh_over_the_face_limit():
    from exception_agent.repair_loop import _no_gain
    whole = build_model(GABLE, 0.0)
    before, after = _report(), _report(q_fitP=0.75, q_faces=0.95)
    after.faces = 270
    assert "over the limit of 256" in _no_gain(before, after, whole, whole, "position")
    assert _no_gain(before, after, whole, whole, "topology") is None


def test_a_rebuild_may_not_score_below_the_pipeline_mesh_or_the_current_mesh_on_any_sub_score():
    from types import SimpleNamespace as NS
    from exception_agent.repair_loop import _below
    pipeline = NS(subscores={"q_fitP": 0.60, "q_fitH": 0.41, "q_semantic": 0.90})
    current = NS(subscores={"q_fitP": 0.85, "q_fitH": 0.70, "q_semantic": 0.90})
    flat_box = NS(subscores={"q_fitP": 1.00, "q_fitH": 0.55, "q_semantic": 1.00})
    assert _below(flat_box, pipeline) == []                    # the old rule let this one through
    assert _below(flat_box, pipeline, current) == ["q_fitH"]
    assert _below(flat_box, None, current) == ["q_fitH"] and _below(flat_box, None, None) == []


def test_no_edit_may_add_over_shared_edges_or_faces_wound_against_their_neighbour():
    from exception_agent.repair_loop import _no_gain
    whole = build_model(GABLE, 0.0)

    def rep(wound, opened=0, **subs):
        r = _report(**subs)
        r.data["q_topo"] = {"open_edges": opened, "non_manifold_edges": 0, "degenerate_faces": 0,
                            "inconsistent_edges": wound}
        return r
    assert "wound against their neighbour" in _no_gain(rep(0), rep(4, q_fitP=0.75), whole, whole, "topology")
    assert _no_gain(rep(0), rep(0, 3, q_fitP=0.75), whole, whole, "topology") is None    # opening is allowed there
    assert _no_gain(rep(8), rep(0), whole, whole, "topology") is None                     # mending them is a gain


def test_a_surface_wound_against_its_neighbours_is_a_region_and_a_flip_mends_it(tmp_path):
    from exception_agent.gate import structure_defects
    from exception_agent.local_fix import apply_local_fix
    good = build_model(GABLE, 0.0)
    wall = next(s for s in good.walls())
    faces = [tuple(f) for f in good.F.tolist()]
    for f in wall.faces:
        a, b, c = faces[f]
        faces[f] = (a, c, b)
    bad = Mesh([tuple(v) for v in good.V.tolist()], faces)
    assert structure_defects(bad)["inconsistent_edges"] > 0
    model = build_model(bad, 0.0)
    regions = [r for r in localize("topology", model, building()) if r.kind == "wound_against_neighbours"]
    assert len(regions) == 1 and regions[0].actions == ["flip_faces"]
    fixed = apply_local_fix(model, {"action": "flip_faces", "target": regions[0].targets[0], "params": {}}, building())
    assert sum(structure_defects(fixed.mesh).values()) == 0
    assert not [r for r in localize("topology", build_model(GABLE, 0.0), building()) if r.kind == "wound_against_neighbours"]


SHED = {"parts": [{"name": "a", "footprint": None, "eave_height": 8.3, "roof": {
    "type": "shed", "rise": 2.0, "ridge_axis": None, "upslope_azimuth_deg": 90.0}}]}


def _block_on_a_level_roof():
    """A level roof at 9 m with a 3 m high block on its east quarter, 10 cm of noise: the
    least-squares plane through it is tilted, and lies closer to it than the level roof."""
    rng = np.random.default_rng(0)
    return [[x, y, 9.0 + (3.0 if x > 7.5 else 0.0) + float(rng.normal(0, 0.1))] for x, y, _ in DSM]


def test_roof_type_change_is_the_share_of_the_roof_that_turns_level_or_pitched():
    from exception_agent.fit import roof_type_change
    flat, higher, shed = build(spec("flat", 0, 9.0), FP, 0.0), build(spec("flat", 0, 11.0), FP, 0.0), build(SHED, FP, 0.0)
    assert roof_type_change(flat, higher) == 0.0                   # a height change is not a type change
    assert roof_type_change(flat, shed) > 0.9 and roof_type_change(shed, flat) > 0.9
    assert roof_type_change(GABLE, build(spec("gable", 2.5), FP, 0.0)) < 0.02     # steeper, still pitched


def test_an_edit_that_tilts_a_level_roof_is_rolled_back_and_refit_keeps_it_level(tmp_path):
    flat = build(spec("flat", 0, 8.0), FP, 0.0)
    entry = lambda bid: {**building(bid), "dsm_samples": _block_on_a_level_roof(), "_stub_reference": DSM}
    script = {"a": [act("set_plane", "R1", pitch_deg=12.0, azimuth_deg=90.0, height_m=9.75), act("refit_plane", "R1")]}
    for mode in ("evidence", "keep"):
        (outcome, steps), = run(tmp_path / mode, {"a": flat}, script, entry_of=entry, max_steps=2, roof_type=mode).values()
        assert steps[0]["result"] == "rolled_back" and "from level to pitched" in steps[1]["prompt"][1]["content"]
        assert ("does not show that clearly" in steps[1]["prompt"][1]["content"]) == (mode == "evidence")
        assert steps[0]["intrinsic_after"]["subscores"]["q_fitH"] > steps[0]["intrinsic_before"]["subscores"]["q_fitH"]
        assert steps[1]["result"] == "kept" and "only its height was fitted" in " ".join(steps[1]["notes"])
        final = build_model(Mesh.read_obj(outcome["mesh_path"]), 0.0)
        assert all(r.pitch_deg < 0.5 for r in final.roofs())


def test_a_level_roof_turns_pitched_when_the_dsm_shows_the_slope_clearly(tmp_path):
    from exception_agent.fit import roof_type_evidence
    flat, shed = build(spec("flat", 0, 9.3), FP, 0.0), build(SHED, FP, 0.0)
    sloping = [[x, y, shed.top_z_at(x, y)] for x, y, _ in DSM]
    entry = lambda bid: {**building(bid), "dsm_samples": sloping, "_stub_reference": sloping}
    ev = roof_type_evidence(flat, shed, entry("a"))
    assert ev["after_m"] < 0.05 and ev["before_m"] > 0.4             # level at its best height is still far off
    (outcome, steps), = run(tmp_path, {"a": flat}, {"a": [act("refit_plane", "R1")]}, entry_of=entry, max_steps=1).values()
    assert steps[0]["result"] == "kept"
    assert any(r.pitch_deg > 5 for r in build_model(Mesh.read_obj(outcome["mesh_path"]), 0.0).roofs())


def test_with_roof_type_free_the_scores_alone_decide(tmp_path):
    flat = build(spec("flat", 0, 8.0), FP, 0.0)
    entry = lambda bid: {**building(bid), "dsm_samples": _block_on_a_level_roof(), "_stub_reference": DSM}
    (outcome, steps), = run(tmp_path, {"a": flat}, {"a": [act("refit_plane", "R1")]}, entry_of=entry,
                            max_steps=1, roof_type="free").values()
    assert steps[0]["result"] == "kept"
    assert any(r.pitch_deg > 5 for r in build_model(Mesh.read_obj(outcome["mesh_path"]), 0.0).roofs())


def test_a_courtyard_in_the_footprint_stays_open():
    from exception_agent.footprint_fix import clip_to_footprint
    fp = [[0, 0], [20, 0], [20, 20], [0, 20]]
    court = [[6, 6], [14, 6], [14, 14], [6, 14]]
    box = build(spec("flat"), fp, 0.0)                         # the roof covers the courtyard too
    plain = {"id": "c", "footprint": fp, "ground_z": 0.0}
    b = {**plain, "footprint_holes": [court]}
    assert fit_position(box, plain)[0] > 0.99
    q, data = fit_position(box, b)
    assert q < 0.9 and data["outside_m2"] == pytest.approx(64.0, abs=0.1)
    region = next(r for r in localize("position", build_model(box, 0.0), b) if r.kind == "outside_footprint")
    assert region.shape.area == pytest.approx(64.0, abs=0.1)
    # a ring of four blocks around the courtyard fits; a clip elsewhere finds the courtyard's edges too
    ring = {"parts": [{"name": f"p{i}", "footprint": part, "eave_height": 5.0, "roof": spec("flat")["parts"][0]["roof"]}
                      for i, part in enumerate([[[0, 0], [20, 0], [20, 6], [0, 6]], [[0, 14], [20, 14], [20, 20], [0, 20]],
                                                [[0, 6], [6, 6], [6, 14], [0, 14]], [[14, 6], [20, 6], [20, 14], [14, 14]]])]}
    assert fit_position(build(ring, fp, 0.0), b)[0] > 0.99
    # a block with a 1.5 m wedge into the courtyard is pulled back onto the courtyard's edge
    over = {"parts": [{**p, "footprint": [[0, 6], [6, 6], [7.5, 10], [6, 14], [0, 14]]} if p["name"] == "p2" else p
                      for p in ring["parts"]]}
    mesh = build(over, fp, 0.0)
    assert fit_position(mesh, b)[1]["outside_m2"] == pytest.approx(6.0, abs=0.1)
    model = build_model(mesh, 0.0)
    region = next(r for r in localize("position", model, b) if r.kind == "outside_footprint")
    clipped, _ = clip_to_footprint(model, b, region.shape)
    assert fit_position(clipped, b)[1]["outside_m2"] == pytest.approx(0.0, abs=0.05)
    assert np.asarray(clipped.vertices)[:, 0].max() == pytest.approx(20.0)      # nothing went to the outer ring


def test_the_face_limit_can_be_switched_off():
    from exception_agent.config import NO_FACE_LIMIT
    from exception_agent.gate import pass_conditions
    from exception_agent.repair_loop import repair_system_prompt
    assert make_gate("stub").thresholds.max_faces == 256 and make_gate("stub", max_faces=400).thresholds.max_faces == 400
    th = make_gate("stub", max_faces=0).thresholds
    assert th.max_faces == NO_FACE_LIMIT
    assert not any("triangle faces" in line for line in pass_conditions(th, "brice"))
    assert any("at most 256 triangle faces" in line for line in pass_conditions(GateThresholds(), "brice"))
    assert "face count" not in repair_system_prompt(0.8, th.max_faces, 0.0) and "face count at most 256" in repair_system_prompt(0.8, 256, 0.0)
    # a 12-face box is over a limit of 8 and fine without a limit
    box, b = build(spec("flat"), FP, 0.0), building()
    from dataclasses import replace
    assert IntrinsicScorer(replace(GateThresholds(), max_faces=8))(box, b).subscores["q_faces"] < 1.0
    report = IntrinsicScorer(th)(box, b)
    assert report.subscores["q_faces"] == 1.0 and "no limit" in " ".join(report.lines())


def test_a_higher_pass_mark_keeps_the_loop_working_on_a_mesh_that_passes_0_8(tmp_path):
    assert make_gate("stub", intrinsic_min=0.95).thresholds.intrinsic_min == 0.95
    with pytest.raises(ValueError):
        make_gate("stub", intrinsic_min=1.5)
    low = build(spec("gable", 2.0, eave=4.8), FP, 0.0)          # 0.2 m under the DSM everywhere
    q = IntrinsicScorer(GateThresholds(), FitParams(dsm_offset="none"))(low, building()).subscores["q_fitH"]
    assert 0.8 < q < 0.99
    report = IntrinsicScorer(make_gate("stub", intrinsic_min=0.99).thresholds, FitParams(dsm_offset="none"))(low, building())
    assert not report.passed and report.regime_order() == ["geometry"]
