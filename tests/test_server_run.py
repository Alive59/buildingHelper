"""server_run and analyze on a synthetic case folder, end to end."""
import json
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from exception_agent import analyze, server_run
from exception_agent.builder import build
from exception_agent.mesh import Mesh
from exception_agent.render import render_top_down

RECT = [[0, 0], [12, 0], [12, 8], [0, 8]]
ORIGIN = (530000.0, 3950000.0)  # projected CRS, metres


def gable(eave=6.0, rise=3.0):
    return {"parts": [{"name": "main", "footprint": None, "eave_height": eave,
                       "roof": {"type": "gable", "rise": rise, "ridge_axis": None, "upslope_azimuth_deg": None}}]}


def to_obj_frame(mesh: Mesh) -> Mesh:
    """World (x east, y north, z up) -> case OBJ frame (y up, z = +north, tile offset)."""
    # A mirror (y <-> z swap); faces reversed so the OBJ winds outward in its own frame, as the cases do.
    return Mesh([(x - ORIGIN[0] + 5.0, z, (y - ORIGIN[1]) + 7.0) for x, y, z in mesh.vertices],
                [(a, c, b) for a, b, c in mesh.faces])


def make_case(case_dir: Path, name: str = "case_A") -> None:
    """A case folder in the gen-model layout: GT is a gable, the failed generation is the GT with a hole."""
    case_dir.mkdir(parents=True)
    world = [[x + ORIGIN[0], y + ORIGIN[1]] for x, y in RECT]
    gt = build(gable(), world, 0.0)
    to_obj_frame(gt).write_obj(case_dir / "gt_lod2.obj")
    to_obj_frame(Mesh(list(gt.vertices), gt.faces[:-1])).write_obj(case_dir / "ship_gen.obj")
    (case_dir / "meta.json").write_text(json.dumps({"case": name, "id": 42, "height_m": 9.0}))
    (case_dir / "footprint.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {},
         "geometry": {"type": "Polygon", "coordinates": [[world + [world[0]]]]}}]}))
    ndsm = -np.ones((128, 128))
    ndsm[24:104, 3:125] = 0.3
    np.save(case_dir / "ndsm_pred.npy", ndsm)
    render_top_down(gt, case_dir / "crop_model.png")


REPAIR = {"action": "fix_part", "reason": "the generation has a hole", "target": "mesh",
          "geometry": None, "diagnosis": None}
FLAT = {"action": "rebuild_full", "reason": "start flat", "target": None, "diagnosis": None,
        "geometry": {"parts": [{"name": "main", "footprint": None, "eave_height": 6.0,
                                "roof": {"type": "flat", "rise": 0.0, "ridge_axis": None,
                                         "upslope_azimuth_deg": None}}]}}


@pytest.fixture
def cases(tmp_path):
    make_case(tmp_path / "cases/case_A", "case_A")
    make_case(tmp_path / "cases/case_B", "case_B")
    return tmp_path / "cases"


class FakeServer:
    """OpenAI-compatible endpoint that replays answers and records requests."""

    def __init__(self, model: str, answers: list[str]):
        self.model, self.answers, self.requests = model, list(answers), []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, obj):
                data = json.dumps(obj).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._send({"data": [{"id": outer.model}]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append(body)
                text = outer.answers.pop(0) if outer.answers else json.dumps(
                    {"action": "give_up", "reason": "r", "target": None, "geometry": None, "diagnosis": "out of ideas"})
                self._send({"choices": [{"message": {"content": text}}]})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()


def test_one_command_run_against_an_openai_endpoint(tmp_path, cases):
    # case_A: thinking text then a repair (accepted); case_B: bad JSON, a flat build, then give_up.
    srv = FakeServer("qwen-test", ["<think>hole in the roof</think>" + json.dumps(REPAIR),
                                   "not json", json.dumps(FLAT)])
    try:
        server_run.main(["--cases", str(cases), "--queue", str(tmp_path / "data/queue12"),
                         "--out", str(tmp_path / "runs/qwen12"), "--base-url", srv.url, "--model", "qwen-test",
                         "--extra-body", '{"chat_template_kwargs": {"enable_thinking": false}}', "--scorer", "stub", "--loop", "legacy"])
    finally:
        srv.close()
    run = tmp_path / "runs/qwen12"
    assert sorted(p.name for p in (tmp_path / "data/queue12").glob("*.json")) == ["case_A.json", "case_B.json"]
    assert srv.requests[0]["model"] == "qwen-test"
    assert srv.requests[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert any(p.get("type") == "image_url" for p in srv.requests[0]["messages"][1]["content"])
    info = json.loads((run / "run_info.json").read_text())
    assert info["cases"] == ["case_A", "case_B"] and info["model"] == "qwen-test"
    assert info["summary"]["outcomes"] == {"accepted": 1, "human_review": 1}

    with zipfile.ZipFile(tmp_path / "runs/qwen12.zip") as z:
        names = set(z.namelist())
    assert {"qwen12/run_info.json", "qwen12/summary.json", "qwen12/case_A/steps.jsonl",
            "qwen12/queue/case_A.json", "qwen12/queue/files/case_A/crop_model.png"} <= names

    # Analyze the zip, as it comes back from the server.
    analyze.main([str(tmp_path / "runs/qwen12.zip")])
    out = tmp_path / "runs/qwen12_analysis"
    result = analyze.analyze(run)
    a, b = result["cases"]
    assert (a["case"], a["outcome"], a["actions"], a["gated"]) == ("case_A", "accepted", "fix_part(mesh)", 1)
    assert (b["outcome"], b["stopped_by"], b["invalid_output"], b["gated"]) == ("human_review", "give_up", 1, 1)
    assert b["actions"] == "invalid_output > rebuild_full[1: flat] > give_up"
    assert b["final"] == "out of ideas" and b["best_score"] is not None and b["score_name"] == "brice"
    assert result["totals"]["steps"] == 4 and result["totals"]["valid_output_rate"] == 0.75
    steps = {(s["case"], s["step"]): s for s in result["steps"]}
    assert steps[("case_A", 1)]["repair"].startswith("filled 1 holes")
    assert steps[("case_B", 1)]["error"].startswith("output is not valid JSON")
    assert "BRICE" in steps[("case_B", 2)]["failures"]

    report = (out / "report.md").read_text()
    assert "qwen-test" in report and "| case_A | accepted |" in report
    detail = (out / "cases/case_B.md").read_text()
    assert detail.count("System prompt (same every step)") == 1
    assert "not json" in detail and "**Gate:** FAIL: BRICE" in detail and "Roof image" in detail
    rows = (out / "steps.csv").read_text().splitlines()
    assert rows[0].startswith("case,step,status,action") and len(rows) == 5


def test_run_refuses_to_overwrite_and_fresh_moves_it_aside(tmp_path, cases):
    args = ["--cases", str(cases), "--queue", str(tmp_path / "q"), "--out", str(tmp_path / "runs/r"), "--llm", "stub", "--scorer", "stub"]
    server_run.main(args)
    with pytest.raises(SystemExit) as e:
        server_run.main(args)
    assert e.value.code == 2
    server_run.main(args + ["--fresh"])
    assert len(list((tmp_path / "runs").glob("r.prev-*"))) == 1 and (tmp_path / "runs/r/summary.json").is_file()


def test_setup_errors(tmp_path, cases, capsys):
    srv = FakeServer("other-model", [])
    try:
        with pytest.raises(server_run.SetupError, match="not served"):
            server_run.preflight(srv.url, "qwen-test")
    finally:
        srv.close()
    with pytest.raises(server_run.SetupError, match="did not answer"):
        server_run.preflight("http://127.0.0.1:9/v1", "m")
    with pytest.raises(server_run.SetupError, match="no case folders"):
        server_run.find_cases(tmp_path)
    (tmp_path / "q").mkdir()
    (tmp_path / "q/old.json").write_text("{}")
    with pytest.raises(server_run.SetupError, match="old"):
        server_run.import_queue(server_run.find_cases(cases), tmp_path / "q")


def test_analyzer_handles_endpoint_failure_and_partial_runs(tmp_path):
    case = tmp_path / "run/X"
    case.mkdir(parents=True)
    (case / "steps.jsonl").write_text(json.dumps({"step": 1, "action": None, "gate": None,
                                                  "error": "LLM endpoint failed: URLError: refused"}) + "\n{broken\n")
    result = analyze.analyze(tmp_path / "run")
    (c,) = result["cases"]
    assert c["outcome"] == "missing" and c["endpoint_error"] == 1 and c["invalid_output"] == 1
    analyze.write_outputs(result, tmp_path / "an")
    assert "unreadable log line" in (tmp_path / "an/cases/X.md").read_text()


def test_import_with_gt_dsm(tmp_path):
    from exception_agent.import_cases import import_case
    make_case(tmp_path / "cases" / "case_A")
    pred = import_case(tmp_path / "cases" / "case_A", tmp_path / "q_pred")
    gt = import_case(tmp_path / "cases" / "case_A", tmp_path / "q_gt", dsm="gt")
    assert pred["dsm_source"] == "pred" and gt["dsm_source"] == "gt"
    assert gt["height_source"] == "ground-truth model" and abs(gt["height_m"] - 9.0) < 0.05
    assert gt["refs"]["height_map_image"].endswith("dsm_gt.png")
    assert (tmp_path / "q_gt" / gt["refs"]["height_map_image"]).read_bytes()[:4] == b"\x89PNG"
    # GT samples are the GT roof: eave 6 m, ridge 9 m.
    zs = [z for _, _, z in gt["dsm_samples"]]
    assert zs and 6.0 - 1e-6 <= min(zs) and max(zs) <= 9.0 + 1e-6
    assert gt["footprint"] == pred["footprint"]


def test_import_keeps_north_up_on_an_asymmetric_footprint(tmp_path):
    """An L-shape is not its own mirror: GT plan, nDSM samples and footprint must agree."""
    from exception_agent.import_cases import import_case
    L = [[0, 0], [20, 0], [20, 6], [6, 6], [6, 16], [0, 16]]
    d = tmp_path / "cases" / "case_L"
    d.mkdir(parents=True)
    world = [[x + ORIGIN[0], y + ORIGIN[1]] for x, y in L]
    flat = {"parts": [{"name": "main", "footprint": None, "eave_height": 8.0,
                       "roof": {"type": "flat", "rise": 0.0, "ridge_axis": None, "upslope_azimuth_deg": None}}]}
    gt = build(flat, world, 0.0)
    to_obj_frame(gt).write_obj(d / "gt_lod2.obj")
    to_obj_frame(gt).write_obj(d / "ship_gen.obj")
    (d / "meta.json").write_text(json.dumps({"case": "case_L", "height_m": 8.0}))
    (d / "footprint.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {},
         "geometry": {"type": "Polygon", "coordinates": [[world + [world[0]]]]}}]}))
    # nDSM in array order, row 0 = south: fill the L's cells.
    res = 20 / 122.0
    c = (np.arange(128) + 0.5 - 64) * res
    gx, gy = np.meshgrid(c + 10, c + 8)  # bbox centre (10, 8)
    inside = ((gx >= 0) & (gx <= 20) & (gy >= 0) & (gy <= 6)) | ((gx >= 0) & (gx <= 6) & (gy >= 0) & (gy <= 16))
    np.save(d / "ndsm_pred.npy", np.where(inside, 0.9, -1.0))
    for dsm in ("pred", "gt"):
        e = import_case(d, tmp_path / f"q_{dsm}", dsm=dsm)
        fp = e["footprint"]
        local_gt = Mesh.read_obj(tmp_path / f"q_{dsm}" / e["_gt_mesh"])

        def in_l(x, y):  # local frame: L shifted by the bbox centre
            x, y = x + 10, y + 8
            return (0 <= x <= 20 and 0 <= y <= 6) or (0 <= x <= 6 and 0 <= y <= 16)
        assert all(in_l(x, y) or min(abs(x + 10 - 6), abs(y + 8 - 6)) < 0.5 for x, y, _ in e["dsm_samples"])
        assert local_gt.top_z_at(-7.0, 6.0) is not None      # north-west arm
        assert local_gt.top_z_at(7.0, 6.0) is None           # north-east is empty
        assert [-10.0, -8.0] in fp and [10.0, -8.0] in fp


def _signed_volume(mesh: Mesh) -> float:
    v = np.asarray(mesh.vertices)
    return float(sum(np.dot(v[a], np.cross(v[b], v[c])) for a, b, c in mesh.faces) / 6)


def test_import_keeps_meshes_outward(tmp_path):
    from exception_agent.import_cases import import_case
    make_case(tmp_path / "cases" / "case_A")
    e = import_case(tmp_path / "cases" / "case_A", tmp_path / "q")
    for ref in (e["_gt_mesh"], e["attempts"][0]["mesh_path"]):
        assert _signed_volume(Mesh.read_obj(tmp_path / "q" / ref)) > 0, ref
