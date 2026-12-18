"""Summarize a returned run: per case and per step, what the LLM was asked,
what it answered and what the gate said.

    python -m exception_agent.analyze runs/qwen12          # or runs/qwen12.zip
    python -m exception_agent.analyze runs/qwen12 --out analysis/qwen12

Writes to --out (default <run>/analysis, or <name>_analysis beside a zip):
  report.md     run info, totals, the case table and the step table
  cases.csv     one row per case
  steps.csv     one row per step
  cases/<id>.md every step of one case in full: prompt, images, raw output,
                parsed action, gate report, hints
and prints the case table.
"""
import argparse
import csv
import json
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

from .gate import Check, GateReport, failure_reasons

ENDPOINT_ERROR = "LLM endpoint failed"


# --- loading -------------------------------------------------------------------

def find_case_dirs(run_dir: Path) -> list[Path]:
    """Case folders hold outcome.json or steps.jsonl; the copied queue does not."""
    dirs = {p.parent for pat in ("outcome.json", "steps.jsonl") for p in run_dir.rglob(pat)}
    return sorted(dirs, key=lambda d: d.name)


def read_steps(case_dir: Path) -> list[dict]:
    path = case_dir / "steps.jsonl"
    if not path.is_file():
        return []
    steps = []
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if line.strip():
            try:
                steps.append(json.loads(line))
            except json.JSONDecodeError as e:
                steps.append({"step": n, "error": f"unreadable log line: {e}"})
    return steps


def step_status(s: dict) -> str:
    """gated | give_up | invalid_output | rejected | endpoint_error; the repair loop adds
    kept | rolled_back | discarded | dismissed."""
    err = s.get("error") or ""
    if s.get("result"):  # repair loop
        return "invalid_output" if s["result"] == "rejected" and not s.get("action") else s["result"]
    if err.startswith(ENDPOINT_ERROR):
        return "endpoint_error"
    if s.get("gate") is not None:
        return "gated"
    action = s.get("action")
    if action and action.get("action") == "give_up":
        return "give_up"
    return "rejected" if action else "invalid_output"


def gate_failures(gate: dict | None) -> list[str]:
    if not gate:
        return []
    report = GateReport(gate["passed"], [Check(**c) for c in gate.get("checks", [])])
    return failure_reasons(report)


SCORE_CHECKS = ("bmqi", "brice")


def gate_value(gate: dict | None, name: str):
    for c in (gate or {}).get("checks", []):
        if c.get("name") == name:
            return c.get("value")
    return None


def gate_score(gate: dict | None) -> tuple[str | None, float | None, dict]:
    """The similarity check of a gate report: (name, value, sub-scores)."""
    for c in (gate or {}).get("checks", []):
        if c.get("name") in SCORE_CHECKS:
            return c["name"], c.get("value"), (c.get("data") or {}).get("subscores") or {}
    return None, None, {}


def _action_label(action: dict | None) -> str:
    if not action:
        return ""
    kind = action.get("action", "?")
    if "params" in action and kind != "rebuild_full":  # repair loop
        from .repair_actions import brief
        return brief(action)
    if kind == "fix_part":
        return f"fix_part({action.get('target')})"
    if kind == "rebuild_full":
        parts = (action.get("geometry") or {}).get("parts") or []
        roofs = ",".join(str((p.get("roof") or {}).get("type")) for p in parts)
        return f"rebuild_full[{len(parts)}: {roofs}]"
    return kind


def summarize_step(case_id: str, s: dict) -> dict:
    action = s.get("action") or {}
    gate = s.get("gate")
    prompt = s.get("prompt") or []
    raw = s.get("raw_output")
    score_name, score, subs = gate_score(gate)
    after, before = s.get("intrinsic_after") or {}, s.get("intrinsic_before") or {}
    if after:  # repair loop: the GT-free index of the candidate
        score_name, score, subs = "index", after.get("index"), after.get("subscores") or {}
    region = s.get("region") or {}
    return {
        "case": case_id, "step": s.get("step"), "status": step_status(s),
        "action": _action_label(action), "reason": action.get("reason") or "",
        "error": s.get("error") or "",
        "gate_passed": None if gate is None else gate.get("passed"),
        "score_name": score_name or "", "score": score, "faces": gate_value(gate, "faces"),
        "subscores": " ".join(f"{k}={v:.2f}" for k, v in sorted(subs.items(), key=lambda kv: kv[1])),
        "failures": "; ".join(gate_failures(gate)),
        "hints": "; ".join(s.get("hints") or []), "repair": "; ".join(s.get("repair") or []),
        "prompt_chars": sum(len(m.get("content") or "") for m in prompt if isinstance(m.get("content"), str)),
        "images": len(s.get("images") or []),
        "raw_chars": None if raw is None else len(raw),
        "seconds": s.get("seconds"),
        "regime": s.get("regime") or "", "region": region.get("title") or "",
        "index_before": before.get("index"), "notes": "; ".join(s.get("notes") or []),
    }


def summarize_case(case_dir: Path, steps: list[dict]) -> dict:
    outcome_path = case_dir / "outcome.json"
    outcome = json.loads(outcome_path.read_text()) if outcome_path.is_file() else {}
    rows = [summarize_step(case_dir.name, s) for s in steps]
    status = Counter(r["status"] for r in rows)
    scores = [r["score"] for r in rows if r["score"] is not None]
    final = outcome.get("final_gate") or {}
    start, end = outcome.get("intrinsic_start") or {}, outcome.get("intrinsic_end") or {}
    if start:  # repair loop: the index of the pipeline mesh and of the last mesh
        scores = [start.get("index"), end.get("index")]
    return {
        "provenance": outcome.get("provenance", ""),
        "kept": status["kept"], "rolled_back": status["rolled_back"] + status["discarded"],
        "dismissed": status["dismissed"],
        "start_index": start.get("index"), "end_index": end.get("index"),
        "start_failing": ",".join(start.get("failing") or []), "end_failing": ",".join(end.get("failing") or []),
        "final_gate": ("" if not final else "pass" if final.get("passed") else "fail: " + "; ".join(gate_failures(final))),
        "final_score": gate_score(final)[1],
        "case": case_dir.name,
        "outcome": outcome.get("outcome", "missing"),
        "stopped_by": outcome.get("stopped_by") or "",
        "steps": outcome.get("steps", len(steps)),
        "seconds": outcome.get("seconds"),
        "prior_failures": ",".join(outcome.get("prior_failure_types") or []),
        "gated": status["gated"], "invalid_output": status["invalid_output"],
        "rejected": status["rejected"], "endpoint_error": status["endpoint_error"],
        "score_name": "index" if start else next((r["score_name"] for r in rows if r["score_name"]), ""),
        "first_score": scores[0] if scores else None,
        "best_score": max(x for x in scores if x is not None) if any(x is not None for x in scores) else None,
        "actions": " > ".join(r["action"] or r["status"] for r in rows),
        "final": (outcome.get("diagnosis") or outcome.get("summary") or outcome.get("mesh_path") or "")
                 .splitlines()[0] if outcome else "",
    }


def analyze(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    info_path = next(iter(run_dir.rglob("run_info.json")), None)
    info = json.loads(info_path.read_text()) if info_path else {}
    cases, steps, details = [], [], {}
    for d in find_case_dirs(run_dir):
        raw_steps = read_steps(d)
        cases.append(summarize_case(d, raw_steps))
        steps += [summarize_step(d.name, s) for s in raw_steps]
        details[d.name] = raw_steps
    status = Counter(s["status"] for s in steps)
    n = len(steps)
    totals = {
        "cases": len(cases),
        "outcomes": dict(Counter(c["outcome"] for c in cases)),
        "steps": n,
        "step_status": dict(status),
        "valid_output_rate": round((n - status["invalid_output"] - status["endpoint_error"]) / n, 3) if n else None,
        "mean_step_seconds": round(sum(s["seconds"] or 0 for s in steps) / n, 2) if n else None,
        "actions": dict(Counter((s["action"].split("[")[0].split("(")[0] or s["status"]) for s in steps)),
    }
    return {"info": info, "totals": totals, "cases": cases, "steps": steps, "details": details}


# --- output --------------------------------------------------------------------

CASE_COLS = ["case", "outcome", "stopped_by", "steps", "gated", "invalid_output", "rejected",
             "endpoint_error", "score_name", "first_score", "best_score", "prior_failures", "actions"]
STEP_COLS = ["case", "step", "status", "action", "gate_passed", "score", "failures", "error", "seconds"]
# Repair loop: one region per step, kept or rolled back on the GT-free index; the gate runs once at the end.
REPAIR_CASE_COLS = ["case", "outcome", "provenance", "stopped_by", "steps", "kept", "rolled_back", "dismissed",
                    "rejected", "invalid_output", "start_index", "end_index", "start_failing", "end_failing",
                    "final_score", "final_gate"]
REPAIR_STEP_COLS = ["case", "step", "regime", "region", "action", "status", "index_before", "score", "error", "seconds"]


def is_repair(result: dict) -> bool:
    return any(c.get("start_index") is not None or c.get("final_gate") for c in result["cases"])


def _cell(v, width: int = 80) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        v = f"{v:.3g}"
    text = " ".join(str(v).split()).replace("|", "\\|")
    return text if len(text) <= width else text[: width - 1] + "…"


def md_table(rows: list[dict], cols: list[str], width: int = 80) -> str:
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(_cell(r.get(c), width) for c in cols) + " |" for r in rows]
    return "\n".join(out)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("")
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _fence(text: str, lang: str = "") -> str:
    fence = "````" if "```" in text else "```"
    return f"{fence}{lang}\n{text}\n{fence}"


def case_markdown(case: dict, raw_steps: list[dict]) -> str:
    out = [f"# {case['case']}: {case['outcome']}" + (f" ({case['stopped_by']})" if case["stopped_by"] else ""),
           "", md_table([case], CASE_COLS, 200), ""]
    system_shown = False
    for s in raw_steps:
        row = summarize_step(case["case"], s)
        out += [f"## Step {s.get('step')}: {row['action'] or row['status']}", ""]
        if row["region"]:
            out += [f"**Regime:** {row['regime']}. **Region:** {row['region']}", ""]
        for m in s.get("prompt") or []:
            if m.get("role") == "system":
                if not system_shown:
                    out += ["<details><summary>System prompt (same every step)</summary>", "",
                            _fence(m.get("content") or ""), "", "</details>", ""]
                    system_shown = True
            else:
                out += [f"**Prompt ({m.get('role')})**", "", _fence(m.get("content") or ""), ""]
        if s.get("images"):
            out += ["**Images sent**", ""] + [f"- {label} `{path}`" for label, path in s["images"]] + [""]
        if "raw_output" in s:
            out += ["**Raw output**", "", _fence(s["raw_output"] or "(empty)", "json"), ""]
        if row["error"]:
            out += [f"**Error:** {row['error']}", ""]
        if row["repair"]:
            out += [f"**Repair:** {row['repair']}", ""]
        if s.get("result"):
            out += [f"**Result:** {row['status']}"
                    + (f"; index {row['index_before']} -> {row['score']}" if row["score"] is not None else ""), ""]
        if row["notes"]:
            out += [f"**What the code did:** {row['notes']}", ""]
        if s.get("gate") is not None:
            verdict = "PASS" if s["gate"].get("passed") else "FAIL: " + (row["failures"] or "?")
            out += [f"**Gate:** {verdict}", ""]
            out += [md_table([{"check": c.get("name"), "passed": c.get("passed"), "value": c.get("value"),
                               "threshold": c.get("threshold")} for c in s["gate"].get("checks", [])],
                             ["check", "passed", "value", "threshold"]), ""]
        if row["subscores"]:
            out += [f"**Sub-scores ({row['score_name']}):** {row['subscores']}", ""]
        if row["hints"]:
            out += [f"**Hints:** {row['hints']}", ""]
        if s.get("mesh_path"):
            out += [f"Mesh: `{s['mesh_path']}`", ""]
    return "\n".join(out)


def report_markdown(result: dict) -> str:
    info, totals = result["info"], result["totals"]
    out = ["# Harness run analysis", ""]
    if info:
        keys = ["model", "base_url", "started", "finished", "wall_seconds", "budget", "json_mode",
                "vision", "extra_body", "effort", "llm_usage", "llm_notes", "git_commit"]
        out += [f"- **{k}**: {json.dumps(info[k]) if isinstance(info[k], (dict, list)) else info[k]}"
                for k in keys if k in info] + [""]
    out += ["## Totals", "", *(f"- **{k}**: {v}" for k, v in totals.items()), "",
            "## Cases", "", md_table(result["cases"], REPAIR_CASE_COLS if is_repair(result) else CASE_COLS, 120), "",
            "## Steps", "", md_table(result["steps"], REPAIR_STEP_COLS if is_repair(result) else STEP_COLS), "",
            "Full prompts, raw outputs and gate reports per case: "
            + ", ".join(f"[{c['case']}](cases/{c['case']}.md)" for c in result["cases"]), ""]
    return "\n".join(out)


def write_outputs(result: dict, out: Path) -> None:
    (out / "cases").mkdir(parents=True, exist_ok=True)
    write_csv(out / "cases.csv", result["cases"])
    write_csv(out / "steps.csv", result["steps"])
    (out / "report.md").write_text(report_markdown(result))
    for case in result["cases"]:
        (out / "cases" / f"{case['case']}.md").write_text(case_markdown(case, result["details"][case["case"]]))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="exception_agent.analyze", description=__doc__.splitlines()[0])
    p.add_argument("run", type=Path, help="run directory, or the zip server_run made")
    p.add_argument("--out", type=Path, help="where to write the analysis")
    a = p.parse_args(argv)
    if a.run.suffix == ".zip":
        out = a.out or a.run.with_name(a.run.stem + "_analysis")
        with tempfile.TemporaryDirectory() as tmp:
            with zipfile.ZipFile(a.run) as z:
                z.extractall(tmp)
            result = analyze(Path(tmp))
            write_outputs(result, out)
    else:
        out = a.out or a.run / "analysis"
        result = analyze(a.run)
        write_outputs(result, out)
    if not result["cases"]:
        raise SystemExit(f"no case folders found in {a.run}")
    print(md_table(result["cases"], REPAIR_CASE_COLS if is_repair(result) else CASE_COLS[:11], 60))
    print(f"\nvalid output rate {result['totals']['valid_output_rate']}; wrote {out}/report.md, "
          "cases.csv, steps.csv, cases/*.md")


if __name__ == "__main__":
    main()
