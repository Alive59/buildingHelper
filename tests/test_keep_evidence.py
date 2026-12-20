"""--keep-by evidence: the GT-free scores are hard checks, the DSM fit and the roof image keep an edit."""
import json
from types import SimpleNamespace

import pytest

pytest.importorskip("PIL")

from exception_agent import repair_loop as R
from exception_agent.llm import AcceptLLM, StubLLM
from test_structure import act, gable, lopsided, run

MOVE = [act("move_line"), act("dismiss", diagnosis="one gable")]


def test_default_keeps_by_the_scores_and_logs_no_evidence(tmp_path):
    outcome, steps, _ = run(tmp_path, gable, MOVE, lopsided(), refine_order="regimes")
    assert steps[0]["result"] == "kept" and "keep_evidence" not in steps[0]
    assert "- index: close to the lowest sub-score" in steps[0]["prompt"][0]["content"]


def test_an_edit_that_fits_the_dsm_better_is_kept_without_asking_the_image(tmp_path):
    outcome, steps, _ = run(tmp_path, gable, MOVE, lopsided(), refine_order="regimes", keep_by="evidence")
    ev = steps[0]["keep_evidence"]
    assert steps[0]["result"] == "kept" and ev["kept_by"] == "DSM fit" and "picture" not in ev
    fit = ev["fit"]["DSM distance over the area changed"]
    assert fit["after"] < fit["before"]
    system = steps[0]["prompt"][0]["content"]
    assert "keeping an edit" in system and "never a reason to keep an edit" in system
    assert "- index: close to the lowest sub-score" not in system


def tie(monkeypatch):
    monkeypatch.setattr(R, "FIT_GAIN_M", 100.0)      # no measured gain counts: the DSM does not decide


@pytest.mark.parametrize("closer, result, kept_by", [("B", "kept", "roof image"), ("A", "rolled_back", None),
                                                     ("same", "rolled_back", None)])
def test_where_the_dsm_does_not_decide_the_roof_image_does(tmp_path, monkeypatch, closer, result, kept_by):
    tie(monkeypatch)
    llm = StubLLM({"b": MOVE, "b#keep": [{"closer": closer, "reason": "the ridge in the image"}]})
    outcome, steps, _ = run(tmp_path, gable, MOVE, lopsided(), llm=llm, refine_order="regimes", keep_by="evidence")
    ev = steps[0]["keep_evidence"]
    seen = ev["picture"]
    assert seen["asked"] and seen["order"] == "A = before the edit"       # step 1 of building "b": the edit is B
    assert [label.split(" (")[0].split(",")[0] for label, _ in seen["images"]] == [
        "Roof image", "Mesh roof from above", "Mesh roof from above"]
    assert "Building b" in seen["prompt"] and "0." not in seen["prompt"]   # no numbers go with the pictures
    assert steps[0]["result"] == result and ev["kept_by"] == kept_by
    if closer == "A":
        assert "agrees better with the mesh before the edit" in json.dumps(steps[1]["prompt"])
    if closer == "same":
        assert "nothing in the inputs supports the edit" in json.dumps(steps[1]["prompt"])


def test_an_answer_that_names_no_version_keeps_nothing(tmp_path, monkeypatch):
    tie(monkeypatch)
    llm = StubLLM({"b": MOVE, "b#keep": ["the second one looks right"]})
    outcome, steps, _ = run(tmp_path, gable, MOVE, lopsided(), llm=llm, refine_order="regimes", keep_by="evidence")
    assert steps[0]["result"] == "rolled_back" and steps[0]["keep_evidence"]["picture"]["verdict"] is None


def test_always_lets_the_image_undo_an_edit_the_dsm_likes(tmp_path):
    llm = StubLLM({"b": MOVE, "b#keep": [{"closer": "A", "reason": "the ridge sits where it was"}]})
    outcome, steps, _ = run(tmp_path, gable, MOVE, lopsided(), llm=llm, refine_order="regimes", keep_by="evidence",
                            picture_check="always")
    ev = steps[0]["keep_evidence"]
    assert ev["fit_improves"] and ev["picture"]["verdict"] == "before_closer" and steps[0]["result"] == "rolled_back"
    llm = StubLLM({"b": MOVE, "b#keep": [{"closer": "same", "reason": "cannot tell"}]})
    outcome, steps, _ = run(tmp_path / "2", gable, MOVE, lopsided(), llm=llm, refine_order="regimes",
                            keep_by="evidence", picture_check="always")
    assert steps[0]["result"] == "kept" and steps[0]["keep_evidence"]["kept_by"] == "DSM fit"


def test_a_fit_lost_beyond_the_cap_is_undone_before_any_picture(tmp_path, monkeypatch):
    monkeypatch.setattr(R.RepairHarness, "_distance_after", staticmethod(lambda *a: 9.0))
    outcome, steps, _ = run(tmp_path, gable, MOVE, lopsided(), refine_order="regimes", keep_by="evidence")
    assert steps[0]["result"] == "rolled_back" and "picture" not in steps[0]["keep_evidence"]
    assert "the fit to the inputs gets worse" in json.dumps(steps[1]["prompt"])


def test_the_index_is_no_hard_check_but_the_solid_is():
    rep = lambda index, edges: SimpleNamespace(index=index, data={"q_topo": {"open_edges": edges}}, faces=10, max_faces=99)
    assert R._structure_loss(rep(0.9, 0), rep(0.8, 0)) == "the index dropped"
    assert R._structure_loss(rep(0.9, 0), rep(0.8, 0), index=False) is None
    assert "more open" in R._structure_loss(rep(0.9, 0), rep(0.95, 2), index=False)


def test_the_accept_all_yardstick_judges_no_picture(tmp_path, monkeypatch):
    tie(monkeypatch)
    outcome, steps, _ = run(tmp_path, gable, [], lopsided(), llm=AcceptLLM(), refine_order="regimes", keep_by="evidence")
    assert steps[0]["action"]["action"] == "move_line" and steps[0]["result"] == "rolled_back"
    assert steps[0]["keep_evidence"]["picture"]["verdict"] == "same"


def test_the_roof_type_rule_reaches_the_structure_actions_when_asked(tmp_path, monkeypatch):
    seen = []
    def refuse(self, current, candidate, building):
        seen.append(1)
        return "it turns 17 % of the roof from level to pitched or from pitched to level"
    for n, (extra, result) in enumerate([({}, "kept"), ({"roof_type_structure": True}, "rolled_back"),
                                         ({"roof_type_structure": True, "keep_by": "evidence"}, "rolled_back")]):
        monkeypatch.setattr(R.RepairHarness, "_type_change", refuse)
        outcome, steps, _ = run(tmp_path / str(n), gable, MOVE, lopsided(), refine_order="regimes", **extra)
        assert steps[0]["result"] == result
        assert ("also holds for move_line" in steps[0]["prompt"][0]["content"]) == bool(extra)
    assert seen


def test_a_real_gable_under_a_level_face_passes_the_roof_type_rule(tmp_path):
    from test_structure import flat
    outcome, steps, final = run(tmp_path, gable, [act("split_surface"), act("dismiss", diagnosis="one whole gable")],
                                flat(7.8), refine_order="regimes", roof_type_structure=True, keep_by="evidence")
    assert steps[0]["result"] == "kept" and steps[0]["keep_evidence"]["kept_by"] == "DSM fit"


def test_the_mesh_views_of_the_check_show_a_level_face_turned_pitched(tmp_path):
    import math
    import shapely
    from exception_agent.region_render import nadir_view
    views = []
    for name, plane in (("level", (0.0, 0.0, 13.4)), ("pitched", (0.0, -math.tan(math.radians(18)), 16.0))):
        cells = [("R2", shapely.box(0, 0, 20, 6), plane), ("R6", shapely.box(0, 6, 20, 12), (0.0, 0.0, 12.9))]
        labels = R._pitch_labels(cells)
        assert sorted(t.strip() for t in labels) == (["level", "level"] if name == "level" else ["18deg S", "level"])
        path = tmp_path / f"{name}.png"
        assert nadir_view([(str(k), p, pl) for k, (_, p, pl) in enumerate(cells)], (0, 0, 20, 12), path,
                          footprint=shapely.box(0, 0, 20, 12), contours_m=R.CONTOUR_M)        # no labels: the lines alone
        views.append(path.read_bytes())
    assert views[0] != views[1] and len(views[1]) > len(views[0])
    a, b = shapely.box(0, 0, 20, 6), shapely.box(0, 6, 20, 12)
    assert R._place_number(a) == R._place_number(shapely.box(0, 0, 20, 6)) != R._place_number(b)
    assert not R._pitch_labels([("thin", shapely.box(0, 0, 20, 1.5), (0.0, 0.0, 5.0))])
