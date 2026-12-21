"""One command for the real-model run on the server: import, run, zip.

    python -m exception_agent.server_run --cases <cases_dir> --model <served model name>

1. checks that the endpoint answers and serves the model (GET <base-url>/models),
2. imports every case folder under --cases into --queue (default data/queue12),
3. runs the harness on that queue into --out (default runs/qwen12),
4. copies the queue into <out>/queue and writes <out>/run_info.json,
5. zips <out> into <out>.zip, the one file to bring back for analysis.

It refuses to write into a run directory that already has results; --fresh
moves the old one aside to <out>.prev-<time> first.
"""
import argparse
import json
import platform
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from .config import Budget, RepairBudget, NO_FACE_LIMIT, GateThresholds
from .gate import SCORERS, make_gate
from .harness import Harness
from .import_cases import import_case
from .llm import (ANTHROPIC_MODEL, EFFORTS, AcceptLLM, AnthropicLLM, ClaudeCodeLLM, HandoffLLM, LLMError,
                  OpenAICompatLLM, RuleLLM, StubLLM)
from . import valid as V

DEFAULT_MODEL = "Qwen3.8-Flash-Next"


class SetupError(RuntimeError):
    """Something to fix before the run can start; the message says what."""


def served_models(base_url: str, api_key: str = "none", timeout_s: float = 10.0) -> list[str]:
    req = urllib.request.Request(base_url.rstrip("/") + "/models",
                                 headers={"Authorization": f"Bearer {api_key}"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.load(resp)
    except Exception as e:
        raise SetupError(f"endpoint {base_url} did not answer GET /models: {type(e).__name__}: {e}") from e
    return [m.get("id", "?") for m in data.get("data", [])]


def preflight(base_url: str, model: str, api_key: str = "none") -> None:
    models = served_models(base_url, api_key)
    if models and model not in models:
        raise SetupError(f"model {model!r} is not served at {base_url}; served: {models}. "
                         "Pass the served name with --model.")


def find_cases(cases_dir: Path) -> list[Path]:
    if not cases_dir.is_dir():
        raise SetupError(f"cases directory not found: {cases_dir}")
    cases = sorted(d for d in cases_dir.iterdir() if (d / "meta.json").is_file())
    if not cases:
        raise SetupError(f"no case folders (with meta.json) under {cases_dir}")
    return cases


def prepare_out(out: Path, fresh: bool) -> Path | None:
    """Make sure `out` is empty. Returns where an old run was moved, if any."""
    if out.exists() and any(out.iterdir()):
        if not fresh:
            raise SetupError(f"{out} already has results; pass --fresh to move it aside, "
                             "or choose another --out")
        moved = out.with_name(f"{out.name}.prev-{time.strftime('%Y%m%d-%H%M%S')}")
        out.rename(moved)
        return moved
    return None


def import_queue(cases: list[Path], queue: Path, use_gt: bool = True, dsm: str = "pred",
                 kit: str = "kashiwa", footprint: str = "regularized",
                 start_meshes: Path | None = None) -> list[str]:
    queue.mkdir(parents=True, exist_ok=True)
    ids = []
    for d in cases:
        if kit == "taito":
            from .import_taito import import_taito_case
            try:
                e = import_taito_case(d, queue, use_gt=use_gt, footprint=footprint, start_meshes=start_meshes)
            except (FileNotFoundError, ValueError) as err:
                raise SetupError(str(err)) from err
        else:
            e = import_case(d, queue, use_gt=use_gt, dsm=dsm)
        ids.append(e["id"])
        print(f"  {e['id']}: {len(e['footprint'])} footprint vertices, "
              f"{len(e['dsm_samples'])} height samples", flush=True)
    stray = sorted(p.stem for p in queue.glob("*.json") if p.stem not in ids)
    if stray:
        raise SetupError(f"{queue} also holds entries not in --cases: {stray}. "
                         "Remove them or use another --queue, so only these cases run.")
    return ids


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).resolve().parent, timeout=5).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def zip_run(out: Path) -> Path:
    archive = shutil.make_archive(str(out), "zip", root_dir=out.parent, base_dir=out.name)
    return Path(archive)


def run(a: argparse.Namespace) -> Path:
    cases = find_cases(a.cases)
    try:
        make_gate(a.scorer)  # check the scorer can load before anything runs
    except ImportError as e:
        raise SetupError(str(e)) from e
    online = a.llm in ("anthropic", "claude-code")
    a.model = a.model or (ANTHROPIC_MODEL if online else DEFAULT_MODEL)
    a.max_tokens = a.max_tokens or (16000 if online else 2048)   # online: thinking counts against it
    if not online:
        a.base_url, a.api_key = a.base_url or "http://localhost:8000/v1", a.api_key or "none"
    elif a.extra_body:
        raise SetupError("--extra-body is for a local OpenAI-compatible server; --llm anthropic takes --effort")
    claude = None
    if online:
        try:
            claude = (ClaudeCodeLLM(a.model, a.json_mode, effort=a.effort, vision=not a.no_vision)
                      if a.llm == "claude-code" else
                      AnthropicLLM(a.model, a.api_key, a.base_url, a.json_mode, effort=a.effort,
                                   max_tokens=a.max_tokens, vision=not a.no_vision, fallbacks=not a.no_fallback))
        except ImportError as e:
            raise SetupError(str(e)) from e
        except Exception as e:      # the SDK found no credentials
            raise SetupError(f"{e}. Run `ant auth login` or set ANTHROPIC_API_KEY.") from e
    if online and not a.skip_preflight:
        print(f"[1/4] checking Claude answers as {a.model} ({a.llm})", flush=True)
        try:
            claude.check()
        except LLMError as e:
            raise SetupError(str(e)) from e
    if a.llm == "openai" and not a.skip_preflight:
        print(f"[1/4] checking {a.base_url} serves {a.model}", flush=True)
        preflight(a.base_url, a.model, a.api_key)
    moved = prepare_out(a.out, a.fresh)
    if moved:
        print(f"      previous run moved to {moved}", flush=True)

    print(f"[2/4] importing {len(cases)} cases into {a.queue}", flush=True)
    if a.kit != "taito" and (a.start_meshes or a.footprint != "regularized"):
        raise SetupError("--start-meshes and --footprint work with --kit taito only")
    ids = import_queue(cases, a.queue, use_gt=not a.no_gt, dsm=a.dsm, kit=a.kit, footprint=a.footprint,
                       start_meshes=a.start_meshes)

    if a.llm == "accept":
        llm = AcceptLLM()
    elif a.llm == "rule":
        llm = RuleLLM()
    elif a.llm == "stub":
        llm = StubLLM(json.loads(a.stub_script.read_text()) if a.stub_script else {})
    elif online:
        llm = claude
    elif a.llm == "handoff":
        if not a.handoff_dir:
            raise SetupError("--llm handoff needs --handoff-dir")
        llm = HandoffLLM(a.handoff_dir)
    else:
        llm = OpenAICompatLLM(a.base_url, a.model, a.api_key, a.json_mode, max_tokens=a.max_tokens,
                              vision=not a.no_vision, extra_body=a.extra_body)
    # The 256-face limit is the generative model's sequence length. The GT DSM branch (--dsm gt,
    # the taito kit's measured DSM) and meshes of the plane-fitting pipeline (--start-meshes) run
    # without it unless --max-faces sets one.
    gt_dsm = a.kit == "taito" or a.dsm == "gt" or bool(a.start_meshes)
    max_faces = a.max_faces if a.max_faces is not None else (0 if gt_dsm else None)
    try:
        gate = make_gate(a.scorer, a.score_min, max_faces, a.pass_mark)
    except ValueError as e:
        raise SetupError(str(e)) from e
    repair = a.loop == "repair"
    default = RepairBudget() if repair else Budget()
    steps, minutes = a.steps or default.max_steps, a.minutes or default.max_minutes
    budget = (RepairBudget(steps, minutes, max_rebuilds=default.max_rebuilds if a.rebuilds is None else a.rebuilds,
                           roof_type=a.roof_type, surfaces=a.surfaces, refine=a.refine,
                           refine_order=a.refine_order, refine_agent=a.refine_agent,
                           refine_guidance=a.refine_guidance, prism_pick=a.prism_pick,
                           keep_by=a.keep_by, picture_check=a.picture_check,
                           roof_type_structure=a.roof_type_structure, terraces=a.terraces)
              if repair else Budget(steps, minutes))
    surfaces_settings = V.configure_from(a)
    from . import structure as S
    structure_settings = S.configure(split_gain=a.split_gain, shape_slack=a.shape_slack)
    structure_settings["agent"] = S.set_agent(a.refine_agent, a.refine_guidance)
    structure_settings["prism_pick"] = S.set_prism_pick(a.prism_pick)
    structure_settings["keep_by"], structure_settings["picture_check"] = a.keep_by, a.picture_check
    structure_settings["roof_type_structure"] = a.roof_type_structure
    structure_settings["terraces"] = a.terraces
    info = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "cases": ids,
            "llm": a.llm, "model": a.model if a.llm == "openai" or online else a.llm,
            "base_url": a.base_url if a.llm in ("openai", "anthropic") else None,
            "effort": a.effort if online else None, "refusal_fallback": (not a.no_fallback) if online else None,
            "json_mode": a.json_mode, "vision": not a.no_vision, "extra_body": a.extra_body,
            "max_tokens": a.max_tokens, "budget": {"steps": budget.max_steps, "minutes": budget.max_minutes,
                                                    **({"rebuilds": budget.max_rebuilds, "roof_type": budget.roof_type,
                                                        "surfaces": budget.surfaces,
                                                        "surfaces_settings": surfaces_settings, "refine": budget.refine, "refine_order": budget.refine_order,
                                                        "structure_settings": structure_settings} if repair else {})},
            "loop": a.loop, "gt_reference": not a.no_gt, "kit": a.kit, "footprint": a.footprint,
            "start_meshes": str(a.start_meshes) if a.start_meshes else None,
            "max_faces": None if gate.thresholds.max_faces >= NO_FACE_LIMIT else gate.thresholds.max_faces, "dsm": "measured" if a.kit == "taito" else a.dsm, "scorer": a.scorer,
            "score": {"name": gate.score_name, "min": gate.score_min}, "git_commit": git_commit(),
            "python": platform.python_version(), "host": platform.node()}

    print(f"[3/4] running the harness into {a.out}", flush=True)
    t0 = time.monotonic()
    if repair:
        from .fit import FitParams
        from .repair_loop import RepairHarness
        fit = FitParams(dsm_tolerance_m=a.dsm_tolerance, dsm_offset=a.dsm_offset)
        info["fit"] = {"dsm_tolerance_m": fit.dsm_tolerance_m, "dsm_offset": fit.dsm_offset, "flat_share_pass": fit.flat_share_pass, "intrinsic_min": gate.thresholds.intrinsic_min}
        harness = RepairHarness(llm, gate, a.out, budget, fit=fit)
        info["intrinsic_mode"] = harness.scorer.mode
    else:
        harness = Harness(llm, gate, a.out, budget)
    summary = harness.run_queue(a.queue)
    info.update(finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                wall_seconds=round(time.monotonic() - t0, 1), summary=summary)
    if online:      # tokens of the whole run; what the client had to turn off, if anything
        info.update(llm_usage=llm.usage, llm_notes=llm.notes, json_mode=llm.json_mode)
    if a.llm == "handoff":
        llm.close()
    shutil.copytree(a.queue, a.out / "queue", dirs_exist_ok=True)
    (a.out / "run_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2), flush=True)

    archive = zip_run(a.out)
    print(f"[4/4] wrote {archive} ({archive.stat().st_size / 1e6:.1f} MB)", flush=True)
    if summary["outcomes"].get("unrecoverable"):
        print("note: some cases are unrecoverable; if the endpoint failed mid-run, "
              "check <out>/<case>/outcome.json before trusting the results", flush=True)
    return archive


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="exception_agent.server_run", description=__doc__.splitlines()[0])
    p.add_argument("--cases", type=Path, required=True, help="directory of gen-model case folders")
    p.add_argument("--queue", type=Path, default=Path("data/queue12"))
    p.add_argument("--out", type=Path, default=Path("runs/qwen12"))
    p.add_argument("--fresh", action="store_true", help="move an existing --out aside instead of stopping")
    p.add_argument("--llm", choices=["openai", "anthropic", "claude-code", "handoff", "stub", "accept", "rule"],
                   default="openai",
                   help="openai = a local OpenAI-compatible server; anthropic = Claude through the Claude API "
                        "(online, no GPU); claude-code = Claude through the `claude` command on the account signed "
                        "in there; handoff = requests written to --handoff-dir, answered by an agent or a person "
                        "(python -m exception_agent.handoff); accept = no model: every surfaces or underfit region is answered with what it offers and "
                        "the shape region is dismissed (a yardstick); rule = no model: with --prism-pick rule, each "
                        "prism region is answered by the stated rule on its table alone (lowest BIC, the simpler kind "
                        "within 2, dismiss when the mesh as it is has the lowest), every other region dismissed")
    p.add_argument("--stub-script", type=Path, help="stub LLM only: JSON {building_id: [actions]}")
    p.add_argument("--handoff-dir", type=Path, help="handoff only: folder for request_NNN.json / answer_NNN.json")
    p.add_argument("--base-url", help="default http://localhost:8000/v1 (openai) or the Claude API (anthropic)")
    p.add_argument("--model", help=f"model name as the server serves it; default {DEFAULT_MODEL} (openai) or "
                                   f"{ANTHROPIC_MODEL} (anthropic)")
    p.add_argument("--api-key", help="anthropic: default is ANTHROPIC_API_KEY or the `ant auth login` profile")
    p.add_argument("--effort", choices=EFFORTS, default="high",
                   help="anthropic: how deeply the model thinks per step (thinking cannot be turned off)")
    p.add_argument("--no-fallback", action="store_true",
                   help="anthropic: do not re-run a declined request on Anthropic's fallback model")
    p.add_argument("--json-mode", choices=["schema", "object", "none"], default="schema")
    p.add_argument("--max-tokens", type=int, help="default 2048 (openai) or 16000 (anthropic, thinking included)")
    p.add_argument("--no-vision", action="store_true", help="do not send images to the LLM")
    p.add_argument("--extra-body", type=json.loads, default={},
                   help='JSON merged into each request, e.g. \'{"chat_template_kwargs": {"enable_thinking": false}}\'')
    p.add_argument("--loop", choices=["repair", "legacy"], default="repair",
                   help="repair: sub-score -> localize -> one region -> local fix -> re-score, final gate hidden "
                        "(default); legacy: the earlier rebuild_full / fix_part loop gated every step")
    p.add_argument("--steps", type=int, help=f"default {RepairBudget.max_steps} (repair) or {Budget.max_steps} (legacy)")
    p.add_argument("--minutes", type=float,
                   help=f"default {RepairBudget.max_minutes:g} (repair) or {Budget.max_minutes:g} (legacy)")
    p.add_argument("--rebuilds", type=int,
                   help=f"repair loop: rebuild_full tries per building once no region is left "
                        f"(default {RepairBudget.max_rebuilds}; 0 stops with the current mesh instead)")
    p.add_argument("--roof-type", choices=["evidence", "keep", "free"], default=RepairBudget.roof_type,
                   help="repair loop, an edit that turns level roof pitched or pitched roof level: evidence keeps it "
                        "only if the height error over that part at least halves (default); keep always undoes it; "
                        "free lets the scores decide")
    p.add_argument("--surfaces", choices=["auto", "follow-dsm", "keep-type", "off"], default=RepairBudget.surfaces,
                   help="repair loop, surfaces regime (valid surfaces in the DSM; needs the DSM grid of the Taito "
                        "importer): follow-dsm = build every valid part and plane as the DSM has it; keep-type = a "
                        "part on a level roof stays level when a level plane is valid too, a re-plane keeps the "
                        "roof type; auto = follow-dsm for a measured or ground-truth DSM, keep-type for a predicted "
                        "one; off = never raised")
    p.add_argument("--refine-agent", choices=["off", "evidence"], default=RepairBudget.refine_agent,
                   help="structure stages: off = the thresholds decide what is offered; evidence = wide candidate "
                        "nets with their measurements, the LLM picks, one DSM fit cap and the hard checks undo")
    p.add_argument("--refine-guidance", choices=["none", "loose"], default=RepairBudget.refine_guidance,
                   help="evidence mode: loose = the old thresholds go in the prompt as rough guidance; none = "
                        "measurements only")
    p.add_argument("--keep-by", choices=["scores", "evidence"], default=RepairBudget.keep_by,
                   help="what keeps an edit: scores = the rules as they were (DSM distance thresholds, a risen "
                        "sub-score or index); evidence = the GT-free scores only find defects and act as hard checks, "
                        "and an edit is kept only when the fit to the DSM improves or the LLM, shown the roof image "
                        "with the mesh before and after, finds the mesh after closer to the image")
    p.add_argument("--terraces", action="store_true",
                   help="terraces regime (after noise): faces the DSM reads as level treads with a sloped strip on the "
                        "downhill edge are offered one re-cut along the building's directions (fit_terraces)")
    p.add_argument("--roof-type-structure", action="store_true",
                   help="apply the roof type rule (--roof-type) to move_line, split_surface, fit_prism and clean_noise "
                        "too: an edit that turns level roof pitched or pitched roof level is undone unless the DSM "
                        "height error over that part at least halves")
    p.add_argument("--picture-check", choices=["tie", "always"], default=RepairBudget.picture_check,
                   help="--keep-by evidence: tie = the roof image is asked only where the DSM does not decide; "
                        "always = on every edit, and an edit the image speaks against is undone")
    p.add_argument("--prism-pick", choices=["list", "best", "rule"], default=RepairBudget.prism_pick,
                   help="prism roof kind: list = the closest kinds after the tier rules, the LLM picks; best = every "
                        "kind the outline corners and face count allow, fitted, the lowest BIC offered alone; rule = all of "
                        "them listed with distance, free numbers and BIC, the LLM picks with the BIC rule as guidance")
    p.add_argument("--refine-order", choices=["parts", "regimes"], default=RepairBudget.refine_order,
                   help="structure stages prism by prism (lines inside it, then its roof kind) or regime by regime")
    p.add_argument("--refine", choices=["structure", "surfaces", "off"], default=RepairBudget.refine,
                   help="repair loop, after the failing sub-scores (needs the DSM grid): structure = underfit faces "
                        "(one face where the DSM has two surfaces), then shape consistency (the LLM names prisms, the "
                        "harness fits them; default); surfaces = build the parts the DSM has and the mesh lacks; off")
    p.add_argument("--split-gain", type=float, default=None,
                   help="underfit regime: a split must lower the face's mean DSM distance by this, m (default 0.15)")
    p.add_argument("--shape-slack", type=float, default=None,
                   help="shape regime: a prism may raise the mean DSM distance over its area by this, m (default 0.05)")
    V.add_arguments(p)
    p.add_argument("--dsm-tolerance", type=float, default=0.0,
                   help="repair loop: height difference to the DSM that q_fitH leaves uncharged, metres")
    p.add_argument("--dsm-offset", choices=["fit", "none"], default="fit",
                   help="repair loop: fit removes one vertical offset between the DSM and the pipeline mesh "
                        "per building before the DSM is used; none uses the DSM as given")
    p.add_argument("--scorer", choices=SCORERS, default="bmqi",
                   help="gate score: stub placeholder, bmqi (vs hidden GT mesh) or bmqi-noref")
    p.add_argument("--score-min", type=float, help="override the score threshold")
    p.add_argument("--no-gt", action="store_true", help="import without the GT-derived scorer reference")
    p.add_argument("--dsm", choices=["pred", "gt"], default="pred",
                   help="height inputs the LLM sees: pred (ndsm_pred, default) or gt (GT roof surface)")
    p.add_argument("--kit", choices=["kashiwa", "taito"], default="kashiwa",
                   help="case layout: kashiwa (gen-model cases) or taito (over-256 kit: measured dsm.tif; --dsm ignored)")
    p.add_argument("--footprint", choices=["regularized", "gt", "extracted"], default="regularized",
                   help="taito kit: which footprint outline the queue takes (courtyards are kept as holes)")
    p.add_argument("--start-meshes", type=Path,
                   help="taito kit: directory of <case>.obj + origins.json to start from (plane-fitting "
                        "pipeline meshes) instead of the kit's gen_imageonly.obj (generative model)")
    p.add_argument("--max-faces", type=int,
                   help="face limit of the gate and of q_faces; 0 = no limit. Default: 256 (the generative "
                        "model's sequence length), no limit on the GT DSM branch (--dsm gt, --kit taito, "
                        "--start-meshes)")
    p.add_argument("--pass-mark", type=float,
                   help=f"repair loop: pass mark of the GT-free sub-scores (default {GateThresholds().intrinsic_min:g}). "
                        "The loop works on a mesh until every sub-score reaches it; the final gate is not changed")
    p.add_argument("--skip-preflight", action="store_true", help="do not check GET /models first")
    return p


def main(argv: list[str] | None = None) -> None:
    try:
        run(parser().parse_args(argv))
    except SetupError as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
