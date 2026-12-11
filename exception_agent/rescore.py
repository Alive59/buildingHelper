"""Re-score the meshes of a finished run with another gate scorer, without calling the LLM.

    python -m exception_agent.rescore runs/qwen12 --scorer bmqi
    python -m exception_agent.rescore runs/qwen12 --scorer bmqi --cases <cases_dir>

For each case it scores the pipeline's mesh (the prior attempt in the queue entry)
and every step_NN.obj the agent built, with the full gate (topology + score). The
queue defaults to <run>/queue, the copy server_run makes. A queue imported before
BMQI support has no `_gt_mesh`: pass --cases to re-import it into <out>/queue.

Writes <out>/rescore.csv (one row per mesh) and <out>/rescore.md (one row per case:
pipeline score, best agent step, the first step the new gate would accept, and the
run's own outcome) and prints the case table. Default out: <run>/rescore_<scorer>.
"""
import argparse
import csv
import json
from pathlib import Path

from .analyze import md_table
from .gate import SCORERS, failure_reasons, make_gate
from .import_cases import import_case
from .mesh import Mesh


def rescore(run_dir: Path, queue_dir: Path, gate) -> tuple[list[dict], list[dict]]:
    rows, cases = [], []
    for entry_path in sorted(queue_dir.glob("*.json")):
        b = json.loads(entry_path.read_text())
        b["_queue_dir"] = str(queue_dir)
        cid = str(b["id"])
        case_dir = run_dir / cid
        meshes = [(f"pipeline:{a.get('route', '?')}", queue_dir / a["mesh_path"])
                  for a in b.get("attempts") or [] if a.get("mesh_path")]
        meshes += [(p.stem, p) for p in sorted(case_dir.glob("step_*.obj"))]
        case_rows = []
        for label, path in meshes:
            if not path.is_file():
                continue
            report = gate.evaluate(Mesh.read_obj(path), b)
            check = next(c for c in report.checks if c.name == gate.score_name)
            subs = (check.data or {}).get("subscores") or {}
            case_rows.append({
                "case": cid, "mesh": label, "passed": report.passed, "score": check.value,
                "mode": (check.data or {}).get("mode", ""),
                "failures": "; ".join(failure_reasons(report)),
                "subscores": " ".join(f"{k}={v:.2f}" for k, v in sorted(subs.items(), key=lambda kv: kv[1])),
            })
        rows += case_rows
        outcome_path = case_dir / "outcome.json"
        outcome = json.loads(outcome_path.read_text()) if outcome_path.is_file() else {}
        pipe = [r for r in case_rows if r["mesh"].startswith("pipeline")]
        steps = [r for r in case_rows if r["mesh"].startswith("step_")]
        scored = [r for r in steps if r["score"] is not None]
        best = max(scored, key=lambda r: r["score"]) if scored else None
        first_pass = next((r["mesh"] for r in steps if r["passed"]), "")
        cases.append({
            "case": cid, "pipeline_score": pipe[-1]["score"] if pipe else None,
            "pipeline_passes": pipe[-1]["passed"] if pipe else None,
            "agent_steps": len(steps), "best_score": best["score"] if best else None,
            "best_mesh": best["mesh"] if best else "", "would_accept_at": first_pass,
            "run_outcome": outcome.get("outcome", ""),
            "best_lowest": best["subscores"].split(" ")[0] if best and best["subscores"] else "",
        })
    return rows, cases


CASE_COLS = ["case", "pipeline_score", "pipeline_passes", "best_score", "best_mesh",
             "best_lowest", "would_accept_at", "run_outcome"]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="exception_agent.rescore", description=__doc__.splitlines()[0])
    p.add_argument("run", type=Path, help="run directory (unzipped)")
    p.add_argument("--scorer", choices=SCORERS, default="bmqi")
    p.add_argument("--score-min", type=float)
    p.add_argument("--queue", type=Path, help="queue directory (default <run>/queue)")
    p.add_argument("--cases", type=Path, help="re-import these case folders into <out>/queue first")
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    out = a.out or a.run / f"rescore_{a.scorer}"
    out.mkdir(parents=True, exist_ok=True)
    queue = a.queue or a.run / "queue"
    if a.cases:
        queue = out / "queue"
        queue.mkdir(exist_ok=True)
        for d in sorted(x for x in a.cases.iterdir() if (x / "meta.json").is_file()):
            import_case(d, queue)
    gate = make_gate(a.scorer, a.score_min)
    if a.scorer == "bmqi" and not any("_gt_mesh" in json.loads(q.read_text()) for q in queue.glob("*.json")):
        raise SystemExit(f"{queue} has no _gt_mesh references (imported before BMQI support); "
                         "pass --cases <cases_dir> to re-import")
    rows, cases = rescore(a.run, queue, gate)
    if not cases:
        raise SystemExit(f"no queue entries in {queue}")
    with open(out / "rescore.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["case"])
        w.writeheader()
        w.writerows(rows)
    accepted = sum(bool(c["would_accept_at"]) for c in cases)
    header = (f"# Re-score with {a.scorer} (threshold {gate.score_min})\n\n"
              f"Agent meshes the new gate would accept: {accepted} of {len(cases)} cases. "
              f"Pipeline meshes that pass: {sum(bool(c['pipeline_passes']) for c in cases)}.\n\n")
    table = md_table(cases, CASE_COLS)
    (out / "rescore.md").write_text(header + table + "\n")
    print(header + table)
    print(f"\nwrote {out}/rescore.md and rescore.csv")


if __name__ == "__main__":
    main()
