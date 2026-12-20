"""The terraced reading: level treads with a sloped strip on the downhill edge (terraces.py, --terraces)."""
import json

import numpy as np
import pytest

shapely = pytest.importorskip("shapely")
pytest.importorskip("scipy")

from exception_agent import structure as S
from exception_agent import terraces as T
from exception_agent.gate import structure_defects
from exception_agent.llm import AcceptLLM
from exception_agent.roofmap import Cell, RoofMap
from test_structure import act, frame, gable, hip_and_box, hip_mesh, inside, lopsided, run, two_levels


def stairs(x, y):
    """Rising toward the south: a block at 12 m (y < 4); a tread at 9 m (4..6.5) with a strip (6.5..8) falling
    to 8.4 m above a wall; a tread at 6 m (8..10.5) with a strip (10.5..12) falling to 5.4 m at the outline."""
    z = np.where(y < 4, 12.0, np.where(y < 6.5, 9.0, np.where(y < 8, 9.0 - 0.4 * (y - 6.5),
                 np.where(y < 10.5, 6.0, 6.0 - 0.4 * (y - 10.5)))))
    return np.where(inside(x, y), z, 0.0)


def as_fitted():
    """As a plane fit leaves it: tilted faces laid through strip and tread (R3, R5), a level leftover (R8)
    behind a border that runs off the building's directions, one level face over a tread and its strip (R2)."""
    return RoofMap([Cell("R1", shapely.box(0, 0, 20, 4), (0, 0, 12.0), "R1"),
                    Cell("R3", shapely.box(0, 4, 9, 8), (0.0, -0.15, 9.75), "R3"),
                    Cell("R8", shapely.Polygon([(9, 4), (20, 4), (20, 5.5), (9, 6.5)]), (0, 0, 8.95), "R8"),
                    Cell("R5", shapely.Polygon([(9, 6.5), (20, 5.5), (20, 8), (9, 8)]), (0.0, -0.3, 10.8), "R5"),
                    Cell("R2", shapely.box(0, 8, 20, 12), (0, 0, 5.85), "R2")], 0.0)


def test_the_dsm_is_read_as_treads_and_strips_with_their_evidence():
    rd = T.Reading(S.Grid(frame(stairs), as_fitted()))
    assert [round(v, 1) for v in rd.levels] == [12.0, 9.0, 6.0]
    upper, lower = sorted(rd.strips, key=lambda s: -s["hi"])
    assert upper["tread"] == 1 and not upper["outline"] and upper["riser"] == pytest.approx(2.7, abs=0.2)
    assert lower["tread"] == 2 and lower["outline"]
    assert all(s["width"] == pytest.approx(1.5, abs=0.3) and 0.3 < s["slope"] < 0.45 for s in rd.strips)
    faces = rd.faces()
    assert faces["R1"]["wrong_m2"] == 0 and faces["R8"]["wrong_m2"] == 0
    assert faces["R3"]["wrong_m2"] > 15 and faces["R2"]["wrong_m2"] > 25       # pitched over a tread; level over a strip


def test_the_offer_cuts_the_faces_into_one_face_per_tread_and_strip_along_the_building():
    fr = frame(stairs)
    o, = T.find_terraces(as_fitted(), fr)
    assert o.kind == "terrace" and o.names == ["R2", "R3", "R5", "R8"]          # R8 and R5 join: same tread, same strip
    assert o.before_m > 0.09 and o.after_m < 0.02
    kinds = sorted((p["what"], round(p["polygon"].area)) for p in o.pieces)
    assert [k for k, _ in kinds] == ["strip", "strip", "tread", "tread"]
    assert all(abs(a - want) <= 3 for (_, a), want in zip(kinds, (30, 30, 50, 50)))
    for p in o.pieces:                                                           # level treads, strips rising toward the south
        a, b, _ = p["plane"]
        assert (abs(a) < 1e-6 and abs(b) < 1e-6) if p["what"] == "tread" else (abs(a) < 1e-6 and -0.45 < b < -0.3)
    lower = next(p for p in o.pieces if p["what"] == "tread" and p["level"] < 7)
    assert lower["polygon"].bounds[1] == pytest.approx(8.0, abs=1e-6)            # the riser stays where the faces had it
    mesh = o.roofmap.to_mesh()
    assert not sum(structure_defects(mesh).values())
    assert mesh.top_z_at(15, 5.0) == pytest.approx(9.0, abs=0.05) and mesh.top_z_at(4, 7.5) == pytest.approx(8.6, abs=0.1)
    assert mesh.top_z_at(15, 9.0) == pytest.approx(6.0, abs=0.05) and mesh.top_z_at(15, 11.5) == pytest.approx(5.6, abs=0.1)
    assert T.find_terraces(o.roofmap, fr) == []                                  # read as offered: nothing left to offer


@pytest.mark.parametrize("truth, rm", [(gable, lopsided()), (hip_and_box, hip_mesh()), (two_levels, None)])
def test_ordinary_roofs_get_no_terrace_offer(truth, rm):
    rm = rm or RoofMap([Cell("R1", shapely.box(0, 0, 12, 12), (0, 0, 5.0), "R1"),
                        Cell("R2", shapely.box(12, 0, 20, 12), (0, 0, 7.0), "R2")], 0.0)
    assert T.find_terraces(rm, frame(truth)) == []


def test_the_loop_offers_the_terraces_after_noise_and_keeps_them_done(tmp_path):
    script = [act("fit_terraces"), act("dismiss", diagnosis="the terraces are right")]
    outcome, steps, final = run(tmp_path, stairs, script, as_fitted(), terraces=True)
    first = steps[0]
    assert first["regime"] == "terraces" and first["action"]["action"] == "fit_terraces" and first["result"] == "kept"
    assert "Terraces regime" in first["prompt"][0]["content"] and "- fit_terraces:" in first["prompt"][1]["content"]
    labels = [label for label, _ in first["images"]]
    assert any(label.startswith("The mesh now") for label in labels)
    assert any(label.startswith("The terraced reading on offer") for label in labels)
    assert final.top_z_at(15, 5.0) == pytest.approx(9.0, abs=0.05) and final.top_z_at(15, 9.0) == pytest.approx(6.0, abs=0.05)
    assert not any(s["regime"] == "terraces" for s in steps[1:])                 # no second offer on the same place
    assert not any(s["region"] and s["region"]["kind"] == "prism" and
                   set(s["region"]["targets"]) & {"R2", "R3", "R5", "R8", "S1", "S2"} for s in steps[1:])


def test_without_the_flag_the_regime_is_not_raised_and_a_dismissal_holds(tmp_path):
    outcome, steps, _ = run(tmp_path, stairs, [act("dismiss", diagnosis="x")] * 12, as_fitted())
    assert not any(s["regime"] == "terraces" for s in steps)
    outcome, steps, _ = run(tmp_path / "2", stairs, [act("dismiss", diagnosis="one sloped roof")] * 12, as_fitted(), terraces=True)
    assert [s["regime"] for s in steps].count("terraces") == 1 and steps[0]["result"] == "dismissed"


def test_evidence_keeping_and_the_roof_type_rule_let_the_terraces_through(tmp_path):
    outcome, steps, final = run(tmp_path, stairs, [], as_fitted(), llm=AcceptLLM(), terraces=True, keep_by="evidence",
                                roof_type_structure=True)
    assert steps[0]["action"]["action"] == "fit_terraces" and steps[0]["result"] == "kept"
    assert steps[0]["keep_evidence"]["kept_by"] == "DSM fit"


def cluttered_stairs(x, y):
    """The stairs with roof equipment all over the upper tread: no 1.25 m window there is level."""
    ripple = 0.22 * np.sin(2 * np.pi * x / 3.0) * np.sin(2 * np.pi * (y - 4) / 2.5)
    return stairs(x, y) + np.where((y >= 4) & (y < 6.5) & inside(x, y), ripple, 0.0)


def test_a_cluttered_tread_is_found_by_its_height_above_the_strip():
    g = S.Grid(frame(cluttered_stairs), as_fitted())
    rd = T.Reading(g)
    there = (rd.Yr > 4) & (rd.Yr < 6.5) & rd.inside
    assert rd.level[there].mean() < 0.3                                          # few windows there are level
    upper = max(rd.strips, key=lambda s: s["hi"])
    assert rd.levels[upper["tread"]] == pytest.approx(9.0, abs=0.15)
    assert (rd.tread[there] == upper["tread"]).mean() > 0.9                       # the whole tread all the same
    o, = T.find_terraces(as_fitted(), frame(cluttered_stairs))
    assert o.names == ["R2", "R3", "R5", "R8"]


def low_gable_on_a_block(x, y):
    """A low gable (8.5 deg, ridge at y = 5) whose south slope ends at a wall down to a flat roof at 4 m."""
    return np.where(inside(x, y), np.where(y < 9, 8.0 - 0.15 * np.abs(y - 5), 4.0), 0.0)


def test_a_low_gable_above_a_wall_is_not_a_strip_with_a_tread():
    rm = RoofMap([Cell("R1", shapely.box(0, 0, 20, 5), (0.0, 0.15, 7.25), "R1"),
                  Cell("R2", shapely.box(0, 5, 20, 9), (0.0, -0.15, 8.75), "R2"),
                  Cell("R3", shapely.box(0, 9, 20, 12), (0, 0, 4.0), "R3")], 0.0)
    fr = frame(low_gable_on_a_block)
    rd = T.Reading(S.Grid(fr, rm))
    assert rd.strips == []                # past the ridge the roof stands near the slope's top, but it is not level
    assert T.find_terraces(rm, fr) == []


def test_an_edge_that_falls_off_the_other_way_is_not_a_strip():
    def edged(x, y):                      # the stairs, and the upper tread's west end falling 0.6 m to the outline
        z = stairs(x, y)
        return np.where((x < 2) & (y >= 4) & (y < 6.5) & inside(x, y), z - 0.3 * (2 - x), z)
    rd = T.Reading(S.Grid(frame(edged), as_fitted()))
    assert len(rd.strips) == 2 and {s["name"] for s in rd.strips} == {rd.strips[0]["name"]}


def test_a_raised_patch_on_a_level_face_is_not_a_tread_of_the_stairs():
    def patched(x, y):                    # the stairs, and a patch 0.6 m high (5 m x 2.5 m) on the block at the top
        return stairs(x, y) + np.where((x >= 12) & (x < 17) & (y >= 0.5) & (y < 3) & inside(x, y), 0.6, 0.0)
    fr = frame(patched)
    rd = T.Reading(S.Grid(fr, as_fitted()))
    assert any(lv == pytest.approx(12.6, abs=0.05) for lv in rd.levels)          # read as a tread of its own ...
    assert len(rd.stair_treads()) == 2 and all(rd.levels[t] < 10 for t in rd.stair_treads())
    assert rd.faces()["R1"]["wrong_m2"] == 0                                     # ... that ends in no strip: R1 stays
    o, = T.find_terraces(as_fitted(), fr)
    assert o.names == ["R2", "R3", "R5", "R8"]
    assert all(p["level"] < 10 for p in o.pieces if p["what"] == "tread")


def test_the_reading_says_which_test_decided_each_band():
    rd = T.Reading(S.Grid(frame(stairs), as_fitted()))
    assert sorted(b["why"] for b in rd.bands) == ["strip", "strip"]
    assert all(rd.bands[s["band"]]["why"] == "strip" for s in rd.strips)
    rm = RoofMap([Cell("R1", shapely.box(0, 0, 20, 5), (0.0, 0.15, 7.25), "R1"),
                  Cell("R2", shapely.box(0, 5, 20, 9), (0.0, -0.15, 8.75), "R2"),
                  Cell("R3", shapely.box(0, 9, 20, 12), (0, 0, 4.0), "R3")], 0.0)
    rd = T.Reading(S.Grid(frame(low_gable_on_a_block), rm))
    assert rd.bands and not any(b["why"] == "strip" for b in rd.bands)
    assert any("ridge" in b["why"] for b in rd.bands)                            # the south slope: the roof beyond falls away


def test_faces_of_a_kept_terraces_step_are_not_offered_as_underfit():
    from exception_agent.localize import on_terraces
    strip, elsewhere = shapely.box(0, 6.5, 20, 8), shapely.box(0, 0, 20, 4)
    assert not on_terraces({}, [strip])
    done = {"terraces_done": [shapely.box(0, 4, 20, 12)]}
    assert on_terraces(done, [strip]) and not on_terraces(done, [elsewhere])
    assert not on_terraces(done, [shapely.box(0, 2, 20, 5)])                     # a third of it: still offered
