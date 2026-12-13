"""GT-free sub-scores of every mesh in a queue, beside the hidden gate's verdict. No LLM.

    python -m exception_agent.calibrate <queue_dir> [--dsm-tolerance 1.0]

For each case it scores the pipeline mesh and, when the queue has one, the GT mesh with the
sub-scores the repair loop steers by (intrinsic.py), and prints the regime the loop would
open first. The GT mesh is the yardstick for the two fit measures: a GT mesh that fails
q_fitH or q_fitP means the input (DSM, footprint) and the reference disagree, or the
tolerance is too tight. The last columns give BMQI against the GT for the pipeline mesh, to
see how far the GT-free index is from the hidden one. Writes nothing.
"""
import argparse
import json
from pathlib import Path

from .analyze import md_table
from .bmqi_score import ref_path
from .config import GateThresholds
from .fit import FitParams
from .gate import make_gate
from .intrinsic import IntrinsicScorer
from .mesh import Mesh
from .repair_loop import RepairHarness

COLS = ["case", "mesh", "faces", "index", "q_topo", "q_topoR", "q_fitP", "q_fitH", "q_semantic", "q_reg",
        "first_regime", "dsm_mean_m", "dsm_rmse_m", "uncovered_m2", "outside_m2", "gate_bmqi", "gate"]


def rows_for(queue: Path, scorer: IntrinsicScorer, gate) -> list[dict]:
    rows = []
    for path in sorted(queue.glob("*.json")):
        b = json.loads(path.read_text())
        b["_queue_dir"] = str(queue)
        meshes = [("pipeline", RepairHarness._pipeline_mesh(b))]
        gt = ref_path(b)
        if gt:
            meshes.append(("GT", Mesh.read_obj(gt)))
        for label, mesh in meshes:
            if mesh is None:
                continue
            r = scorer(mesh, b)
            h, p = r.data.get("q_fitH") or {}, r.data.get("q_fitP") or {}
            row = {"case": b["id"], "mesh": label, "faces": r.faces, "index": round(r.index, 3),
                   **{k: r.subscores.get(k) for k in COLS[4:10]},
                   "first_regime": (r.regime_order() or ["-"])[0], "dsm_mean_m": h.get("mean_m"),
                   "dsm_rmse_m": h.get("rmse_m"), "uncovered_m2": p.get("uncovered_m2"), "outside_m2": p.get("outside_m2")}
            if label == "pipeline" and gate is not None:
                report = gate.evaluate(mesh, b)
                score = next((c.value for c in report.checks if c.name == gate.score_name), None)
                row.update(gate_bmqi=score, gate="pass" if report.passed else "fail")
            rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="exception_agent.calibrate", description=__doc__.splitlines()[0])
    p.add_argument("queue", type=Path)
    p.add_argument("--dsm-tolerance", type=float, default=FitParams().dsm_tolerance_m)
    p.add_argument("--no-gate", action="store_true", help="skip BMQI against the GT")
    p.add_argument("--json", type=Path, help="also write the rows as JSON")
    a = p.parse_args(argv)
    scorer = IntrinsicScorer(GateThresholds(), FitParams(dsm_tolerance_m=a.dsm_tolerance))
    rows = rows_for(a.queue, scorer, None if a.no_gate else make_gate("bmqi"))
    print(f"sub-score mode: {scorer.mode}; DSM tolerance {a.dsm_tolerance:g} m; pass mark {GateThresholds().intrinsic_min:g}\n")
    print(md_table(rows, COLS, 40))
    if a.json:
        a.json.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
