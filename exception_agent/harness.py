"""The loop. Harness code drives it; the LLM contributes one action per step."""
import json
import time
from collections import Counter
from pathlib import Path

from .actions import ACTION_SCHEMA, RejectedOutput, apply_fix, is_repair, parse_action
from .builder import BuildError, build
from .config import Budget, Limits
from .diagnostics import hints
from .gate import Gate, failure_reasons, report_lines
from .llm import LLMClient, LLMError
from .mesh import Mesh
from .prompt import system_prompt, user_prompt
from .render import render_top_down
from .repair import repair

REQUIRED_KEYS = ("id", "footprint", "ground_z")


class Harness:
    def __init__(self, llm: LLMClient, gate: Gate, out_dir: Path,
                 budget: Budget = Budget(), limits: Limits = Limits()):
        self.llm, self.gate, self.out_dir = llm, gate, Path(out_dir)
        self.budget, self.limits = budget, limits
        self.score_name = getattr(gate, "score_name", "brice")
        self.system = system_prompt(gate.thresholds, score_name=self.score_name)

    # --- queue ---------------------------------------------------------------

    def run_queue(self, queue_dir: Path) -> dict:
        outcomes = []
        for path in sorted(Path(queue_dir).glob("*.json")):
            try:
                building = json.loads(path.read_text())
                building["_queue_dir"] = str(path.parent)  # relative refs resolve from here
            except (OSError, json.JSONDecodeError) as e:
                building = {"id": path.stem, "_load_error": str(e)}
            outcomes.append(self.run_building(building))
        summary = summarize(outcomes)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / "results.jsonl").write_text(
            "".join(json.dumps(o, ensure_ascii=False) + "\n" for o in outcomes))
        (self.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        return summary

    # --- one building --------------------------------------------------------

    def run_building(self, building: dict) -> dict:
        bid = str(building.get("id", "unknown"))
        bdir = self.out_dir / bid
        bdir.mkdir(parents=True, exist_ok=True)
        start = time.monotonic()
        prior, failure_types, current, prior_passed = self._prior_attempts(building)

        def finish(outcome: str, steps: int, **extra) -> dict:
            provenance = extra.pop("provenance_override", "agent")
            result = {"building_id": bid, "outcome": outcome, "provenance": provenance,
                      "steps": steps, "seconds": round(time.monotonic() - start, 2),
                      "prior_failure_types": failure_types, **extra}
            if outcome == "accepted":
                # Hard case for BldgXL retraining: kept separate, usable only after review.
                result["retrain_candidate"] = {"reviewed": False}
            if outcome == "human_review":
                result["human_agrees"] = None  # filled in by the reviewer (give-up accuracy)
            (bdir / "outcome.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
            return result

        problem = self._input_problem(building)
        if problem:
            return finish("unrecoverable", 0, summary=problem)
        if prior_passed:
            # The pipeline's own mesh already passes the gate: nothing for the agent to do.
            return finish("accepted", 0, provenance_override="pipeline",
                          mesh_path=prior_passed, summary="pipeline mesh passes the gate; agent not called")

        digest: list[str] = []
        last_spec = None
        prev_score, best = None, None  # best = (score, step, mesh_path)
        ref_images, last_render = self._ref_images(building), None
        # `current` is the mesh fix_part works on: the pipeline's last mesh until the agent builds one.
        origin = "pipeline" if current else None
        if current:
            last_render = str(bdir / "prior.png")
            render_top_down(current, Path(last_render))
        deadline = start + self.budget.max_minutes * 60
        step = 0
        stop = "step budget exhausted"
        while step < self.budget.max_steps:
            if time.monotonic() >= deadline:
                stop = "time budget exhausted"
                break
            step += 1
            t0 = time.monotonic()
            log = {"step": step, "action": None, "error": None, "mesh_path": None, "gate": None}
            images = list(ref_images)
            if last_render:
                images.append(("Top-down render of the current mesh (north up, lighter = higher):",
                               last_render))
            messages = [
                {"role": "system", "content": self.system},
                {"role": "user", "content": user_prompt(
                    building, prior, self._history(digest), self.budget.max_steps - step + 1,
                    _mesh_state(origin, last_spec),
                    [label.rstrip(":") for label, _ in images])},
            ]
            log["prompt"], log["images"] = messages, images  # paths only; pixels are not logged
            try:
                raw = self.llm.complete(messages, ACTION_SCHEMA, bid, deadline - time.monotonic(), images)
            except LLMError as e:
                log["error"] = f"LLM endpoint failed: {e}"
                self._log(bdir, log, t0)
                return finish("unrecoverable", step, summary=log["error"])
            log["raw_output"] = raw
            if getattr(self.llm, "last_call", None):
                log["llm_call"] = self.llm.last_call

            label = "invalid output"
            try:
                action = parse_action(raw)
                log["action"] = action
                label = action["action"]
                if label == "give_up":
                    self._log(bdir, log, t0)
                    return finish("human_review", step, stopped_by="give_up",
                                  diagnosis=action["diagnosis"])
                if is_repair(action):
                    if current is None:
                        raise RejectedOutput("there is no mesh to repair; use rebuild_full")
                    spec = None
                    mesh, notes = repair(current)
                    if not notes:
                        raise RejectedOutput("repair found nothing to fix in the current mesh; "
                                             "change the shape with rebuild_full instead")
                    log["repair"] = notes
                    brief = "repair: " + "; ".join(notes)
                else:
                    spec = (action["geometry"] if label == "rebuild_full"
                            else apply_fix(last_spec, action))
                    mesh = build(spec, building["footprint"], building["ground_z"], self.limits)
                    brief = _brief(spec)
            except (RejectedOutput, BuildError) as e:
                log["error"] = str(e)
                digest.append(f"- step {step}: {label} -> REJECTED: {e}")
                self._log(bdir, log, t0)
                continue

            last_spec, current = spec, mesh
            origin = "agent" if spec else "repaired"
            mesh_path = bdir / f"step_{step:02d}.obj"
            mesh.write_obj(mesh_path)
            last_render = str(mesh_path.with_suffix(".png"))
            render_top_down(mesh, Path(last_render))
            report = self.gate.evaluate(mesh, building)
            step_hints = hints(mesh, building)
            log["mesh_path"], log["gate"], log["hints"] = str(mesh_path), report.to_dict(), step_hints
            self._log(bdir, log, t0)
            if report.passed:
                return finish("accepted", step, mesh_path=str(mesh_path))
            # The score is the only signal about shape, so show the LLM how it moves.
            score = next((c.value for c in report.checks if c.name == self.score_name), None)
            trend = ""
            if score is not None:
                if prev_score is not None:
                    trend = f" [{score - prev_score:+.2f} vs previous; best so far {best[0]:.2f} at step {best[1]}]"
                if best is None or score > best[0]:
                    best = (score, step, str(mesh_path))
                prev_score = score
            what = label + (f"({action['target']})" if label == "fix_part" else "")
            digest.append(f"- step {step}: {what} [{brief}] -> FAIL: "
                          + "; ".join(report_lines(report)) + trend + _hint_text(step_hints))

        summary = (f"{stop} after {step} steps. Initial failures: "
                   f"{', '.join(failure_types) or 'not recorded'}. Agent steps:\n"
                   + ("\n".join(digest) or "- none"))
        best_info = ({"best_score": best[0], "best_step": best[1], "best_mesh_path": best[2]}
                     if best else {})
        return finish("human_review", step, stopped_by="budget", summary=summary, **best_info)

    # --- helpers -------------------------------------------------------------

    @staticmethod
    def _input_problem(building: dict) -> str | None:
        if "_load_error" in building:
            return f"queue entry unreadable: {building['_load_error']}"
        missing = [k for k in REQUIRED_KEYS if k not in building]
        if missing:
            return f"queue entry missing {missing}"
        if building.get("status") == "passed":
            return "building already passed the gate; the agent must not touch it"
        if len(building["footprint"]) < 3:
            return "source footprint has fewer than 3 vertices"
        return None

    @staticmethod
    def _ref_images(building: dict) -> list[tuple[str, str]]:
        """Input images for the vision LLM; relative refs resolve from the queue directory."""
        out = []
        hm_label = building.get("height_map_label") or "Predicted height map"
        for key, label in (("roof_image", "Roof image (north up, cropped to the footprint):"),
                           ("height_map_image", f"{hm_label} (north up, lighter = higher):")):
            ref = (building.get("refs") or {}).get(key)
            path = Path(building.get("_queue_dir", ".")) / ref if ref else None
            if path and path.is_file():
                out.append((label, str(path)))
        return out

    def _prior_attempts(self, building: dict) -> tuple[list[str], list[str], Mesh | None, str | None]:
        """LLM-readable lines for the pipeline's earlier attempts, their failed checks,
        and the mesh of the latest attempt that has one (the starting point for repair), and that
        mesh's path if it passes the gate as it is."""
        lines, types, last_mesh, passed = [], Counter(), None, None
        for att in building.get("attempts") or []:
            reasons = att.get("reasons")
            mesh_path = Path(building.get("_queue_dir", ".")) / att["mesh_path"] if att.get("mesh_path") else None
            mesh = Mesh.read_obj(mesh_path) if mesh_path and mesh_path.exists() else None
            if mesh and mesh.faces:
                last_mesh, passed = mesh, None
            if reasons is None and mesh:
                report = self.gate.evaluate(mesh, building)
                reasons = report_lines(report) + [_hint_text(hints(mesh, building)).strip(" |")]
                types.update(c.name for c in report.failed)
                if report.passed:
                    passed = str(mesh_path)
            types.update(att.get("failed_checks") or [])
            lines.append(f"- {att.get('route', '?')}: " + ("; ".join(r for r in reasons if r) if reasons
                         else att.get("note") or "failed, no gate report"))
        return lines, sorted(types), last_mesh, passed

    def _history(self, digest: list[str]) -> str:
        """Running digest, newest kept; oldest dropped to stay within the context budget."""
        kept, used = [], 0
        for line in reversed(digest):
            if kept and used + len(line) > self.limits.history_chars:
                break
            kept.append(line[: self.limits.history_chars])
            used += len(line)
        dropped = len(digest) - len(kept)
        head = [f"- ({dropped} earlier steps omitted)"] if dropped else []
        return "\n".join(head + kept[::-1])

    @staticmethod
    def _log(bdir: Path, log: dict, t0: float) -> None:
        log["seconds"] = round(time.monotonic() - t0, 3)
        with open(bdir / "steps.jsonl", "a") as f:
            f.write(json.dumps(log, ensure_ascii=False) + "\n")


def _mesh_state(origin: str | None, last_spec: dict | None) -> str:
    if last_spec:
        return (f"Current mesh: your last build, parts {[p['name'] for p in last_spec['parts']]}. "
                "fix_part can replace one part.")
    if origin:
        whose = "the pipeline's last attempt" if origin == "pipeline" else "your repaired mesh"
        return (f"Current mesh: {whose}. It has no parts. fix_part with target \"mesh\" and geometry "
                "null repairs its topology in code and keeps its shape; rebuild_full replaces it.")
    return "No current mesh: fix_part is not available, use rebuild_full."


def _hint_text(step_hints: list[str]) -> str:
    return " | hints: " + "; ".join(step_hints) if step_hints else ""


def _brief(spec: dict) -> str:
    return ", ".join(f"{p['name']}: {p['roof']['type']} eave {p['eave_height']:g} "
                     f"rise {p['roof']['rise']:g}" for p in spec["parts"])


def summarize(outcomes: list[dict]) -> dict:
    n = len(outcomes)
    accepted = [o for o in outcomes if o["outcome"] == "accepted"]
    by_type: dict[str, dict] = {}
    for o in outcomes:
        for t in o["prior_failure_types"] or ["unknown"]:
            row = by_type.setdefault(t, {"buildings": 0, "accepted": 0})
            row["buildings"] += 1
            row["accepted"] += o["outcome"] == "accepted"
    return {
        "buildings": n,
        "outcomes": dict(Counter(o["outcome"] for o in outcomes)),
        "rescue_rate": round(len(accepted) / n, 3) if n else None,
        "mean_steps": round(sum(o["steps"] for o in outcomes) / n, 2) if n else None,
        "mean_seconds": round(sum(o["seconds"] for o in outcomes) / n, 2) if n else None,
        "rescue_by_prior_failure_type": by_type,
    }
