"""BMQI as the gate score, and re-scoring a finished run. Needs the optional bmqi package."""
import json
from pathlib import Path

import pytest

pytest.importorskip("bmqi")

from exception_agent import rescore, server_run  # noqa: E402
from exception_agent.analyze import analyze  # noqa: E402
from exception_agent.builder import build  # noqa: E402
from exception_agent.gate import failure_reasons, make_gate  # noqa: E402
from exception_agent.harness import Harness  # noqa: E402
from exception_agent.llm import StubLLM  # noqa: E402
from exception_agent.mesh import Mesh  # noqa: E402
from exception_agent.prompt import system_prompt  # noqa: E402
from test_server_run import FLAT, REPAIR, RECT, gable, make_case  # noqa: E402


def entry(tmp_path, gt_spec=gable()):
    q = tmp_path / "q"
    q.mkdir(exist_ok=True)
    build(gt_spec, RECT, 0.0).write_obj(q / "gt.obj")
    return {"id": "X", "footprint": RECT, "ground_z": 0.0, "_gt_mesh": "gt.obj", "_queue_dir": str(q)}


def test_bmqi_gate_scores_against_the_hidden_gt(tmp_path):
    gate = make_gate("bmqi")
    b = entry(tmp_path)
    same = gate.evaluate(build(gable(), RECT, 0.0), b)
    assert same.passed and same.checks[-1].name == "bmqi" and same.checks[-1].value == pytest.approx(1.0)
    flat = gate.evaluate(build(FLAT["geometry"], RECT, 0.0), b)
    assert not flat.passed and flat.checks[-1].data["mode"] == "referenced"
    (reason,) = failure_reasons(flat)
    assert reason.startswith("BMQI 0.") and "lowest: q_typeR" in reason
    # Without a reference it falls back to the reference-free scorer, which cannot see roof type.
    noref = gate.evaluate(build(FLAT["geometry"], RECT, 0.0), {**b, "_gt_mesh": None})
    assert noref.passed and noref.checks[-1].data["mode"].startswith("noref")
    assert make_gate("bmqi", score_min=0.05).evaluate(build(FLAT["geometry"], RECT, 0.0), b).passed
    assert "BMQI index >= 0.8" in system_prompt(gate.thresholds, score_name="bmqi")


def test_harness_with_bmqi_gate_never_shows_the_gt(tmp_path):
    b = entry(tmp_path)
    seen = []

    class Spy(StubLLM):
        def complete(self, messages, schema, building_id, timeout_s, images=()):
            seen.append(messages[0]["content"] + messages[1]["content"])
            return super().complete(messages, schema, building_id, timeout_s)

    gable_action = {**FLAT, "geometry": gable()}
    out = Harness(Spy({"X": [FLAT, gable_action]}), make_gate("bmqi"), tmp_path / "out").run_building(b)
    assert out["outcome"] == "accepted" and out["steps"] == 2
    assert "gt.obj" not in "".join(seen) and "BMQI" in seen[1] and "lowest: q_typeR" in seen[1]


def test_server_run_with_bmqi_then_rescore(tmp_path):
    cases = tmp_path / "cases"
    make_case(cases / "case_A", "case_A")
    server_run.main(["--cases", str(cases), "--queue", str(tmp_path / "q"), "--out", str(tmp_path / "run"),
                     "--llm", "stub", "--stub-script", str(_script(tmp_path, {"case_A": [REPAIR]})),
                     "--loop", "legacy"])
    run = tmp_path / "run"
    info = json.loads((run / "run_info.json").read_text())
    assert info["scorer"] == "bmqi" and info["score"] == {"name": "bmqi", "min": 0.8}
    assert (run / "queue/files/case_A/gt.obj").is_file()
    (c,) = analyze(run)["cases"]
    assert c["score_name"] == "bmqi" and c["outcome"] == "accepted"

    # Re-score the same run with the placeholder, then back with BMQI from a re-import.
    rescore.main([str(run), "--scorer", "stub"])
    rescore.main([str(run), "--scorer", "bmqi", "--cases", str(cases), "--out", str(tmp_path / "rs")])
    md = (tmp_path / "rs/rescore.md").read_text()
    assert "1 of 1 cases" in md and "| case_A |" in md
    rows = (tmp_path / "rs/rescore.csv").read_text().splitlines()
    assert rows[1].startswith("case_A,pipeline:AR,False") and rows[2].startswith("case_A,step_01,True")


def test_rescore_asks_for_cases_when_queue_has_no_gt_mesh(tmp_path):
    (tmp_path / "run/queue").mkdir(parents=True)
    (tmp_path / "run/queue/X.json").write_text(json.dumps({"id": "X", "footprint": RECT, "ground_z": 0}))
    with pytest.raises(SystemExit, match="--cases"):
        rescore.main([str(tmp_path / "run")])


def _script(tmp_path: Path, script: dict) -> Path:
    path = tmp_path / "script.json"
    path.write_text(json.dumps(script))
    return path


def test_prompt_shows_a_passing_score_on_a_leaky_pipeline_mesh(tmp_path):
    b = entry(tmp_path)
    q = Path(b["_queue_dir"])
    good = build(gable(), RECT, 0.0)
    Mesh(list(good.vertices), good.faces[:-1]).write_obj(q / "gen.obj")
    b["attempts"] = [{"route": "AR", "mesh_path": "gen.obj"}]
    seen = []

    class Spy(StubLLM):
        def complete(self, messages, schema, building_id, timeout_s, images=()):
            seen.append(messages[1]["content"])
            return super().complete(messages, schema, building_id, timeout_s)

    Harness(Spy({}), make_gate("bmqi", score_min=0.5), tmp_path / "out").run_building(b)
    line = next(x for x in seen[0].splitlines() if x.startswith("- AR:"))
    assert "not watertight: 3 open boundary edges" in line and "BMQI 0.65 >= 0.50 (passes; lowest sub-scores: q_topo 0.60" in line
