"""Terraces through the prism matching: the kinds "terrace" and "stepped" (roofkinds.py), listed and ranked
with the other kinds, and neighbouring prisms taken together where one terraced roof over them has the lower
BIC (structure.joined_groups)."""
import numpy as np
import pytest

shapely = pytest.importorskip("shapely")
pytest.importorskip("scipy")

from exception_agent import roofkinds as K
from exception_agent import structure as S
from exception_agent.llm import RuleLLM
from exception_agent.roofmap import Cell, RoofMap
from test_structure import act, frame, gable, hip_and_box, hip_mesh, run, two_levels
from test_terraces import as_fitted, stairs


def ranked(truth, box):
    fr = frame(truth)
    m = fr.inside & ~fr.edge & shapely.contains_xy(box.buffer(-0.3), fr.X, fr.Y)
    x, y = fr.X[m], fr.Y[m]
    return K.pick(x, y, truth(x, y), box, fr.theta)


def test_a_terrace_is_a_level_roof_with_a_strip_and_has_three_numbers():
    k, shape, info, d = ranked(stairs, shapely.box(0, 4, 20, 8))[0]
    assert k.name == "terrace" and info["params"] == 3 and d < 0.01
    assert info["level"] == pytest.approx(9.0, abs=0.02) and info["pitch"] == pytest.approx(21.8, abs=0.5)
    assert info["strip_width_m"] == pytest.approx(1.5, abs=0.1)
    assert float(shape.eval(np.array([10.0]), np.array([5.0]))[0]) == pytest.approx(9.0, abs=0.02)
    assert float(shape.eval(np.array([10.0]), np.array([7.5]))[0]) == pytest.approx(8.6, abs=0.03)


def test_stepped_terraces_find_their_count_their_walls_and_their_strips():
    k, shape, info, d = ranked(stairs, shapely.box(0, 0, 20, 12))[0]
    assert k.name == "stepped" and d < 0.01
    assert info["levels"] == pytest.approx([6.0, 9.0, 12.0], abs=0.02) and info["strips"] == 2
    assert info["params"] == 9                                        # three levels, two walls, two strips of two numbers
    for (x, y), z in (((10, 2), 12.0), ((10, 5), 9.0), ((10, 7.5), 8.6), ((10, 9), 6.0), ((10, 11.5), 5.6)):
        assert float(shape.eval(np.array([float(x)]), np.array([float(y)]))[0]) == pytest.approx(z, abs=0.03)
    k, shape, info, d = next(r for r in ranked(two_levels, shapely.box(0, 0, 20, 12)) if r[0].name == "stepped")
    assert info["levels"] == pytest.approx([5.0, 7.0], abs=0.02) and info["strips"] == 0 and info["params"] == 3


def test_a_gable_stays_a_gable_with_the_terraced_kinds_in_the_list():
    rows = ranked(gable, shapely.box(0, 0, 20, 12))
    assert rows[0][0].name == "gable"
    bics = {k.name: info["bic"] for k, _, info, _ in rows}
    assert all(bics[n] > bics["gable"] + 10 for n in K.TERRACED if n in bics)


@pytest.fixture
def rule():
    S.set_prism_pick("rule")
    yield
    S.set_prism_pick("list")


def test_a_level_face_over_a_tread_and_its_strip_lists_the_terrace_first(rule):
    g = S.Grid(frame(stairs), as_fitted())
    rows = S.kinds_for(g, ["R2"])                                     # level in the mesh: the terraced kinds stay listed
    assert rows[0][0].name == "terrace" and rows[0][1]["bic"] < rows[0][1]["mesh_bic"] - 10
    flat = next(i for k, i, _ in rows if k.name == "flat")
    assert rows[0][1]["bic"] < flat["bic"] - 10
    rows = S.kinds_for(g, ["R1"])                                     # a level roof that is level: flat stays first
    assert rows[0][0].name == "flat"


def test_the_loop_fits_a_terrace_picked_from_the_prism_list(tmp_path):
    outcome, steps, final = run(tmp_path, stairs, [], as_fitted(), llm=RuleLLM(), prism_pick="rule")
    step = next(s for s in steps if s["action"]["action"] == "fit_prism" and s["action"]["params"]["by"] == "terrace")
    assert len(step["action"]["params"]["surfaces"]) == 1         # the level face over the lower tread and its strip
    assert step["result"] == "kept" and "terrace (" in step["prompt"][1]["content"]
    assert final.top_z_at(15, 9.0) == pytest.approx(6.0, abs=0.05) and final.top_z_at(15, 11.5) == pytest.approx(5.6, abs=0.1)


def cut_in_two_prisms():
    """The upper terrace as two columns: a tilted face through tread and strip, and a level face with a pitched one."""
    return RoofMap([Cell("R1", shapely.box(0, 0, 20, 4), (0, 0, 12.0), "R1"),
                    Cell("R3", shapely.box(0, 4, 10, 8), (0.0, -0.2, 10.4), "R3"),
                    Cell("R4", shapely.box(10, 4, 20, 5.5), (0.0, 0.0, 9.0), "R4"),
                    Cell("R5", shapely.box(10, 5.5, 20, 8), (0.0, -0.27, 10.6), "R5"),
                    Cell("R2", shapely.box(0, 8, 20, 12), (0, 0, 5.85), "R2")], 0.0)


@pytest.fixture
def bends(monkeypatch):
    """R3 meets R4 and R5 at bends (as tilted faces of one terrace do on a real DSM): two prisms, [R3] and [R4, R5]."""
    orig = S.prism_groups

    def bent(g, min_area=1.0):
        groups, how = orig(g, min_area)
        if {"R3", "R4", "R5"} <= set(g.names):
            how = {**how, **{pair: ("bend", 0.3) for pair in (("R3", "R5"), ("R5", "R3"), ("R3", "R4"), ("R4", "R3"))}}
            groups = [grp for grp in groups if not set(grp) & {"R3", "R4", "R5"}] + [["R3"], ["R4", "R5"]]
            groups.sort(key=lambda v: -sum(g.polygon(n).area for n in v))
        return groups, how
    monkeypatch.setattr(S, "prism_groups", bent)


def test_two_prisms_of_one_terrace_are_matched_together_as_terraced_kinds(bends, rule):
    g = S.Grid(frame(stairs), cut_in_two_prisms())
    assert S.joined_groups(g) == [["R3", "R4", "R5"]]
    rows = S.kinds_for(g, ["R3", "R4", "R5"])
    assert [k.name for k, _, _ in rows][0] == "terrace" and {k.name for k, _, _ in rows} <= set(K.JOINED)
    with pytest.raises(ValueError, match="more than one prism"):
        S.fit_prism(cut_in_two_prisms(), frame(stairs), ["R3", "R4"], "flat")       # not all of the joined faces


def test_the_loop_asks_about_joined_prisms_first_and_then_one_by_one(bends, tmp_path):
    script = [act("fit_prism", surfaces=["R3", "R4", "R5"], by="terrace")] + [act("dismiss", diagnosis="x")] * 12
    outcome, steps, final = run(tmp_path / "a", stairs, script, cut_in_two_prisms(), prism_pick="rule")
    first = steps[0]
    assert first["region"]["title"].startswith("Neighbouring prisms (R3, R4, R5)") and first["result"] == "kept"
    assert "the terraced kinds" in first["prompt"][1]["content"]
    assert any(label.startswith("The joined prisms") for label, _ in first["images"])
    for x in (5, 15):
        assert final.top_z_at(x, 5.0) == pytest.approx(9.0, abs=0.05) and final.top_z_at(x, 7.5) == pytest.approx(8.6, abs=0.1)
    assert not any(set((s["region"] or {}).get("targets") or []) & {"R3", "R4", "R5"} for s in steps[1:])
    outcome, steps, _ = run(tmp_path / "b", stairs, [act("dismiss", diagnosis="x")] * 12, cut_in_two_prisms(), prism_pick="rule")
    titles = [s["region"]["title"] for s in steps]
    assert titles[0].startswith("Neighbouring prisms") and sum(t.startswith("Neighbouring prisms") for t in titles) == 1
    assert any(t.startswith("Prism P") and "(R3)" in t for t in titles)              # dismissed together: still one by one


def test_the_rule_stand_in_takes_the_lowest_bic_row_and_leaves_the_rest(bends, tmp_path):
    outcome, steps, final = run(tmp_path, stairs, [], cut_in_two_prisms(), llm=RuleLLM(), prism_pick="rule")
    fits = [s for s in steps if s["action"]["action"] == "fit_prism"]
    assert fits and fits[0]["action"]["params"]["by"] == "terrace" and fits[0]["result"] == "kept"
    assert sorted(fits[0]["action"]["params"]["surfaces"]) == ["R3", "R4", "R5"]
    assert all(s["action"]["action"] in ("fit_prism", "dismiss") for s in steps)
    assert final.top_z_at(5, 5.0) == pytest.approx(9.0, abs=0.05)


def test_level_roofs_side_by_side_and_a_hip_beside_a_level_roof_are_not_taken_together():
    """One terraced roof over both must have the lower BIC than the two apart, on the same cells: two level
    roofs with a wall between them are as well off apart, and nothing terraced fits a hip."""
    two = RoofMap([Cell("R1", shapely.box(0, 0, 12, 12), (0, 0, 5.0), "R1"),
                   Cell("R2", shapely.box(12, 0, 20, 12), (0, 0, 7.0), "R2")], 0.0)
    assert S.joined_groups(S.Grid(frame(two_levels), two)) == []
    assert S.joined_groups(S.Grid(frame(hip_and_box), hip_mesh())) == []
    assert S.joined_groups(S.Grid(frame(stairs), as_fitted())) == []          # each prism there is a terrace of its own
