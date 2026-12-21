"""The repair loop: sub-score -> localize -> hand over one region -> local fix -> re-score.

    pipeline mesh  the plane-fitting pipeline's mesh is always the starting mesh
    diagnose       GT-free sub-scores (intrinsic.py); the lowest failing one picks the regime,
                   that regime's localizer (localize.py) finds regions, worst first
    hand over      one region per step: its measurements, its parts, pictures with it marked
    decide         the LLM answers with one local fix inside the region, or dismisses it
    judge          the candidate is re-scored with the same sub-scores; a lower index restores
                   the previous mesh and the region returns with the failed try
    last resort    rebuild_full only when no region is left; its mesh must beat the pipeline
                   mesh and the current mesh on the GT-free index or it is discarded
    final gate     the gate (faces, watertight, manifold, BMQI against the hidden GT) judges
                   the last mesh once. Its report goes to outcome.json and never to the LLM.

The harness measures, executes and judges. It never picks a fix: no repair runs unless the
LLM asked for it by name.
"""
import json
import time
from collections import defaultdict
from pathlib import Path

import math
import numpy as np

from .actions import RejectedOutput
from .builder import BuildError, build
from .config import Limits, RepairBudget, NO_FACE_LIMIT
from .fit import FitParams, prefit_dsm, roof_type_change, roof_type_evidence
from .gate import Gate
from .harness import Harness
from .intrinsic import REGIME_OF, IntrinsicReport, IntrinsicScorer
from .llm import LLMClient, LLMError, extract_json
from .local_fix import FixError, apply_local_fix
from .localize import Region, localize
from .mesh import Mesh
from .prompt import dsm_summary
from .region_render import dsm_closeup, image_closeup, nadir_view, region_images
from .footprint_fix import clip_to_footprint, extend_to_footprint
from .repair_actions import (ACTION_HELP, FOOTPRINT_ACTIONS, REPAIR_SCHEMA, STRUCTURE_ACTIONS, SURFACE_ACTIONS, brief,
                             check_in_region, parse_repair_action)
from .roofmap import RoofMap, RoofMapError
from . import structure as S
from .surfaces import SurfaceModel, build_model, weld
from . import valid as V

GUIDANCE_PATH = Path(__file__).with_name("guidance_repair.md")
EPS = 1e-6   # an index change below this is no change
TOPOLOGY_FIRST = ("topology", "walls", "regularity", "face budget")   # intrinsic BMQI regimes, before underfit


def repair_system_prompt(threshold: float, max_faces: int, tolerance_m: float, flat_share: float = 0.65,
                         guidance_path: Path = GUIDANCE_PATH, roof_type: str = "evidence",
                         surfaces: str | None = None, refine: str = "surfaces", keep_by: str = "scores",
                         picture_check: str = "tie") -> str:
    scores = (f"- every sub-score at or above {threshold:g}, q_topo exactly 1 (a closed solid has no open edge "
              "at all)" + (f", the face count at most {max_faces}" if max_faces < NO_FACE_LIMIT else "") + "\n"
              "- q_topo, q_topoR: a closed solid with a sound roof (no open edges, no edge with more than two "
              "faces, no face wound inward, no roof faces crossing). An edit on a region that is not a "
              "topology region is undone when it leaves more such edges than before\n"
              "- q_fitP: the plan outline of the mesh against the footprint (area overlap and largest gap)\n"
              "- q_fitH: roof heights against the DSM: the mean height error of the mesh as a share of the error "
              f"a flat box at the median height would have; it passes at {100 * flat_share:.0f} % or less"
              + (f" (differences up to {tolerance_m:g} m are free)" if tolerance_m else "") + "\n"
              "- q_semantic: walls vertical; q_reg: no sliver faces\n"
              + ("- roof type: an edit that turns a level roof surface pitched, or a pitched one level, on more "
                 "than a small share of the roof is undone" + (
                     " unless the DSM shows it clearly: the mean height error over that part must at least halve, "
                     "with a level surface taken at its best height. " if roof_type == "evidence" else ", whatever the scores say. ")
                 + "Roof equipment and DSM noise tilt a fitted plane without the roof being pitched. Heights may "
                 "always change; refit_plane on a level surface fits its height only" + (
                     " unless a tilted plane leaves half the error or less" if roof_type == "evidence" else "") + "\n"
                 if roof_type in ("keep", "evidence") else "")
              + (f"- surfaces regime (after every sub-score passes): a roof surface is valid when {100 * V.SHARE:.0f} % "
                 f"of the DSM cells at least {V.INNER_M:g} m inside its border lie within {V.TOL_M:g} m of its plane. "
                 "q_valid is the share of DSM cells under the roof that lie that close to the mesh roof. build_part "
                 "and replane_surface are kept when q_valid rises, the surface they build or re-plane is valid, and "
                 "what is left of a cut surface does not fit its plane worse; the index must not drop and the solid "
                 "must stay closed. The roof type rule above does not apply to them"
                 + (": the DSM is followed, level or sloped.\n" if surfaces == "follow-dsm" else
                    ", but a part on a level roof is offered level when a level plane is valid too, and a re-plane "
                    "keeps level surfaces level and sloped ones sloped.\n") if surfaces and refine == "surfaces" else "")
              + (_evidence_rules() if refine == "structure" and S.AGENT == "evidence" and surfaces else "")
              + ("- noise regime (first after topology): a roof face under 2 m2, or a part of a face narrower than "
                 "0.5 m (a sliver along a border, a spike where faces meet). clean_noise gives it to its neighbours.\n"
                 if refine == "structure" and S.AGENT != "evidence" else "")
              + (f"- underfit regime (after the failing sub-scores): a roof face where the DSM has two surfaces (two "
                 "planes smoothed into one, a ridge or step rounded into one face). The distance is the mean |DSM - "
                 f"mesh roof| over the face, with the DSM taken as medians over {S.DENOISE_M:g} m. split_surface is "
                 f"kept when that distance falls by at least {100 * S.KEEP_GAIN:.0f} % of what the region offers, "
                 "no pass mark is lost and the solid stays closed. A face may be cut into up to four planes at once.\n"
                 "- lines regime (after underfit): a ridge or a step between two faces that lies off, in plan, where "
                 "the DSM has it (where the two DSM planes meet, where the DSM height drops). move_line is kept on the "
                 "same rule as split_surface, on the distance near the line.\n"
                 "- shape regime (last): whether the roof's faces form whole prisms (gable, hip, shed, box), judged by "
                 "you from the roof image and the nadir view of the mesh. fit_prism is kept unless the mean distance "
                 f"over the prism's area rises by more than {S.SHAPE_SLACK_M:g} m, a pass mark is lost or the solid "
                 "breaks. The roof type rule above does not apply to split_surface and fit_prism.\n"
                 if surfaces and refine == "structure" and S.AGENT != "evidence" else "")
              + ("- index: close to the lowest sub-score. An edit is kept only when it gains something: the index "
                 "does not drop, no sub-score that passed fails, and a sub-score rises, a defect goes away or the "
                 "plan comes closer to the footprint by more than the other sub-scores lose. Otherwise the mesh "
                 "is put back as it was." if keep_by != "evidence" else _keep_rules(picture_check)))
    return (f"{guidance_path.read_text().strip()}\n\n## Scores (fixed; you cannot change them)\n{scores}\n\n"
            f"## Output JSON schema\n{json.dumps(REPAIR_SCHEMA, ensure_ascii=False)}")


def _keep_rules(picture_check: str = "tie") -> str:
    """What keeps an edit with keep_by "evidence": the scores are signals and hard checks, the inputs decide."""
    return ("- keeping an edit (this replaces the keep rules named with the regimes above): the scores find the "
            "defects and act as hard checks only. An edit is undone when the solid breaks, a sub-score that passed "
            "fails, or roof is lost; a higher index or sub-score is never a reason to keep an edit. Past the hard "
            "checks, an edit is kept only on evidence from the inputs: the fit to the DSM improves (the mean "
            "distance to the DSM over the area the edit changed falls; for an edit outside the structure stages, "
            "the roof height error or the plan area off the footprint falls, or a counted defect of the solid goes "
            f"away), with no fit lost beyond {S.FIT_CAP_M:g} m, the DSM's own noise. "
            + ("Where the DSM does not decide, a second look decides: the roof image is compared with the mesh "
               "before and after the edit, without the numbers, and the edit is kept only when the mesh after it "
               "agrees better with the image."
               if picture_check != "always" else
               "Every edit also gets a second look: the roof image is compared with the mesh before and after the "
               "edit, without the numbers. An edit the image speaks against is undone even where the DSM fit "
               "improved, and an edit that does not improve the DSM fit is kept only when the mesh after it agrees "
               "better with the image.")
            + " So name in `reason` what in the roof image supports the edit, and dismiss a region where the image "
            "does not show the defect.")


CONTOUR_M = 0.5         # the roof-image check: lines of equal height on the mesh views


def _place_number(poly) -> int:
    """A number from where a face lies (its centre, to half a metre): the same before and after an edit
    for every face the edit left alone."""
    q = poly.centroid
    return (int(round(q.x * 2)) * 73856093 ^ int(round(q.y * 2)) * 19349663) & 0x7fffffff


def _pitch_labels(cells, min_m2: float = 6.0) -> dict:
    """For the roof-image check: "level" or "18deg S" (pitch, and the compass direction the face rises
    toward) at each larger face that is somewhere 2 m wide."""
    out = {}
    for _, poly, (a, b, _) in cells:
        if poly.area < min_m2 or poly.buffer(-1.0).is_empty:
            continue
        pitch = math.degrees(math.atan(math.hypot(a, b)))
        if pitch < 2.0:
            text = "level"
        else:
            az = math.degrees(math.atan2(a, b)) % 360          # the uphill direction, clockwise from north
            text = f"{pitch:.0f}deg {('N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW')[int((az + 22.5) // 45) % 8]}"
        q = poly.representative_point()
        while text in out:
            text += " "
        out[text] = (q.x, q.y)
    return out


VERDICT_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["closer", "reason"],
    "properties": {"closer": {"type": "string", "enum": ["A", "B", "same"]}, "reason": {"type": "string"}},
}
VERDICT_SYSTEM = (
    "You compare two versions of the roof of one building mesh with an aerial image of the real roof.\n"
    "You get the roof image (north up, the cyan line is the building outline) and two views of the mesh roof "
    "straight from above in the same window, version A and version B: each roof face in its own colour, the "
    "borders between faces dark. The slope of a face is drawn: white lines of equal height every "
    f"{CONTOUR_M:g} m run across a pitched face (closer together the steeper it is) and a level face has none; "
    "larger faces carry a label, LEVEL or the pitch in degrees with the compass direction the face rises "
    "toward (18DEG S = pitched 18 degrees, rising toward the south). The two versions differ in one place, "
    "which the text names; the colours of the faces mean nothing.\n"
    "Say which version agrees better with the real roof as the image shows it there: where ridges, valleys, hips, "
    "steps and eaves run, which parts are level and which slope (a terrace, a deck with equipment or planting, "
    "a parapet around it are level roof; sheet roofing running down to an eave is pitched), what belongs to one "
    "roof part. Look at the image "
    "first and say what it shows at that place, then compare. Shadows, roof equipment and the image's lean are "
    "not roof edges. Answer \"same\" when the image does not show the difference or both agree equally; do not "
    "guess.\n"
    "Answer with one JSON object: {\"closer\": \"A\" | \"B\" | \"same\", \"reason\": what in the image "
    "decides it}.")
WHAT_CHANGED = {
    "move_line": "where the line between two roof faces runs (a ridge, valley, hip or step moved or turned)",
    "split_surface": "one roof face, cut into several faces in one version",
    "fit_prism": "the roof kind of one roof part (its faces rebuilt as one prism in one version)",
    "clean_noise": "small faces or thin parts of faces, given to their neighbours in one version",
}


def _evidence_rules() -> str:
    """The structure stages in evidence mode: what the harness measures, what you decide, what undoes an edit;
    with loose guidance, the old thresholds as rough rules of thumb."""
    loose = S.GUIDANCE == "loose"
    cap = S.FIT_CAP_M
    hint = lambda t: f" Rough guide: {t}" if loose else ""
    return ("- structure stages (noise, underfit, lines, parts and shape, after the failing sub-scores): the harness "
            "measures candidates in the roof and lists each with its numbers; it does not decide which are defects. "
            "You decide, from the roof image, the nadir view and the numbers: act on a region, or on some of what it "
            "lists, or dismiss it with what you see. Name in `reason` what in the roof image supports the edit. "
            "An edit is undone only when the solid breaks, roof is lost (a hole, or a face steeper than "
            f"{60:g} deg), a pass mark is lost, or the mean distance to the DSM over the edited area rises by more "
            f"than {cap:g} m; a hip line within 1 m of an outline corner is made to run into it. The roof type rule "
            "above does not apply here.\n"
            "- noise: small faces, thin parts and pointed arms of faces, numbered, each with its area, its width, the "
            "neighbour it would go to and the DSM distance around it before and after. clean_noise with "
            "`params.faces` = the numbers of the ones that are leftovers of the fitting (null = all listed); dismiss "
            "when none is." + hint("faces under about 2 m2, parts thinner than about 0.5 m, and pointed arms under "
                                   "about 1 m wide where faces meet are usually leftovers; larger ones are often real "
                                   "roof parts.") + "\n"
            "- underfit: a face where the DSM shows two or more surfaces, with the split the DSM gives and the "
            "distance before and after." + hint("a split that lowers the distance by less than about 0.15 m, or "
                                                "leaves a side under about 4 m2 or 1 m wide, is usually DSM noise.")
            + "\n"
            "- lines: a ridge or step that lies off, in plan, where the DSM has it, with how far and the distance "
            "near it before and after; and an edge that runs a little off the outline's direction, with its length "
            "and angle, to turn onto it." + hint("lines off by under about 0.3 m are usually within the DSM's own "
                                                 "error; straight edges of about 2 m or more usually run along the "
                                                 "outline (the building's direction or an outline edge), shorter "
                                                 "ones often do not.") + "\n"
            "- parts and shape: each prism the DSM shows (faces that rise to one ridge or stand as one block), with "
            "the roof kinds closest to the DSM, each built and shown, with its distance; fit_prism with the kind the "
            "roof image shows, or dismiss." + hint("a kind that fits the DSM clearly worse than the faces it "
                                                   "replaces is usually the wrong kind; prefer the simpler kind when "
                                                   "two fit about as well.") + "\n")


class RepairHarness(Harness):
    def __init__(self, llm: LLMClient, gate: Gate, out_dir: Path, budget: RepairBudget = RepairBudget(),
                 limits: Limits = Limits(), scorer: IntrinsicScorer | None = None, fit: FitParams = FitParams()):
        self.llm, self.gate, self.out_dir = llm, gate, Path(out_dir)
        self.budget, self.limits, self.fit = budget, limits, fit
        if budget.refine == "structure" and (S.AGENT, S.GUIDANCE) != (budget.refine_agent, budget.refine_guidance
                                                                      if budget.refine_agent == "evidence" else "none"):
            S.set_agent(budget.refine_agent, budget.refine_guidance)
        if budget.refine == "structure" and S.PRISM_PICK != budget.prism_pick:
            S.set_prism_pick(budget.prism_pick)
        self.score_name = getattr(gate, "score_name", "brice")
        self.scorer = scorer or IntrinsicScorer(gate.thresholds, fit)
        self.localizer_errors: list[str] = []
        self._system = lambda surfaces=None: repair_system_prompt(
            gate.thresholds.intrinsic_min, gate.thresholds.max_faces, fit.dsm_tolerance_m, fit.flat_share_pass,
            roof_type=budget.roof_type, surfaces=surfaces, refine=budget.refine, keep_by=budget.keep_by,
            picture_check=budget.picture_check) + (
            "\n\nThe roof type rule also holds for move_line, split_surface, fit_prism and clean_noise in this run, "
            "whatever is said above: an edit of theirs that turns level roof pitched or pitched roof level is undone "
            "unless the DSM shows it clearly, by the same measure. A step between two level roofs shows in the DSM as "
            "a ramp; that does not make either of them pitched."
            if budget.roof_type_structure and budget.roof_type in ("keep", "evidence") else "") + (
            "\n\nTerraces regime (after noise): where the DSM reads as level treads with a sloped strip along the "
            "downhill edge of a tread (a stepped building: each setback floor a terrace, ending in a short band of "
            "sloped roofing above the wall down to the next), fit_terraces cuts the faces there again, one level "
            "face per tread and one sloped face per strip, borders along the building's directions. The DSM shows "
            "such a step as a short ramp, so a pitched plane through strip and tread fits it about as well as the "
            "terrace does: the distance does not decide it, the roof image does. The roof type rule does not "
            "apply to fit_terraces, and the faces it makes are not offered other roof kinds or as underfit faces afterwards."
            if budget.terraces else "")
        self.system = self._system()

    # --- one building --------------------------------------------------------

    def run_building(self, building: dict) -> dict:
        bid = str(building.get("id", "unknown"))
        bdir = self.out_dir / bid
        bdir.mkdir(parents=True, exist_ok=True)
        start = time.monotonic()
        problem = self._input_problem(building)
        if problem:
            result = {"building_id": bid, "outcome": "unrecoverable", "provenance": "agent", "steps": 0,
                      "seconds": 0.0, "prior_failure_types": [], "summary": problem, "loop": "repair"}
            (bdir / "outcome.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
            return result

        ground = building["ground_z"]
        current = self._pipeline_mesh(building)
        # One vertical offset between the DSM and the starting mesh, fitted once and kept: the
        # score, the localizer, refit_plane and the prompt all read the shifted heights.
        building, _ = prefit_dsm(current, building, self.fit)
        if self.budget.roof_type in ("keep", "evidence"):
            building = {**building, "roof_type": self.budget.roof_type, "roof_type_evidence": self.budget.roof_type_evidence}
        try:
            mode = V.mode_for(building, self.budget.surfaces)
            if mode:
                V.frame_of(building)
        except V.ValidError as e:       # no scipy, a missing grid file: the regime is off, and the run says why
            self.localizer_errors.append(f"{bid}: surfaces: {e}")
            mode = None
        parts = self.budget.refine_order == "parts"
        extra = ({"structure": ["noise", "underfit", "parts", "lines"] if parts else ["noise", "underfit", "lines", "shape"],
                  "surfaces": ["surfaces"]}.get(self.budget.refine, []) if mode else [])
        if self.budget.terraces and "noise" in extra:
            extra.insert(extra.index("noise") + 1, "terraces")      # after noise, before the faces are split or fitted
        building = {**building, "surfaces_mode": mode, "refine_regimes": extra,
                    "refine_order": self.budget.refine_order if self.budget.refine == "structure" else None,
                    "parts_done": [], "noise_moved": []}
        system = self._system(mode)
        report = self.scorer(current, building) if current else None
        pipeline_report = report
        provenance = "pipeline" if current else "none"
        ref_images = self._ref_images(building)
        digest: list[str] = []
        tries: dict[str, list[str]] = defaultdict(list)     # region key -> what was tried on it (text)
        spent: dict[str, int] = defaultdict(int)            # region key -> edits tried (carried out or refused)
        dismissed: dict[str, dict] = {}
        self._dismissed_places = []     # (step, plan area, diagnosis) of every surfaces region the LLM dismissed
        set_aside: dict[str, str] = {}
        counts = defaultdict(int)
        rebuilds, step, gave_up = 0, 0, None
        deadline = start + self.budget.max_minutes * 60
        stop = "step budget exhausted"

        while step < self.budget.max_steps:
            if time.monotonic() >= deadline:
                stop = "time budget exhausted"
                break
            if report is not None and report.passed and not extra:
                stop = "every GT-free sub-score passes"
                break
            model = build_model(current, ground) if current else None
            regime, region, n_open = (self._next_region(model, report, building, spent, dismissed, set_aside)
                                      if model else (None, None, 0))
            if region is None and report is not None and report.passed:
                stop = ("every GT-free sub-score passes and no surface region is left" if "surfaces" in extra else
                        "every GT-free sub-score passes and no underfit or shape region is left")
                break
            if region is None and rebuilds >= self.budget.max_rebuilds:
                stop = "no region left and the rebuild tries are used"
                break
            step += 1
            t0 = time.monotonic()
            log = {"step": step, "regime": regime, "region": region.to_dict() if region else None,
                   "action": None, "error": None, "result": None, "mesh_path": None,
                   "intrinsic_before": report.to_dict() if report else None}
            images = list(ref_images)
            if region:
                images += region_images(model, bdir / f"step_{step:02d}_region", faces=region.faces,
                                        vertices=region.vertices, edges=region.edges, labels=region.labels,
                                        bbox=region.bbox, polylines=region.polylines)
                images += self._dsm_closeup(building, region, bdir / f"step_{step:02d}_region_dsm.png")
                images += self._shape_views(model, building, region, bdir / f"step_{step:02d}_nadir.png")
            elif model:
                images += region_images(model, bdir / f"step_{step:02d}_mesh")
            user = self._user_prompt(building, model, report, pipeline_report, regime, region, n_open,
                                     tries.get(region.key, []) if region else [], self._history(digest),
                                     self.budget.max_steps - step + 1, [label.rstrip(":") for label, _ in images])
            messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            log["prompt"], log["images"] = messages, images
            try:
                raw = self.llm.complete(messages, REPAIR_SCHEMA, bid, max(deadline - time.monotonic(), 1.0), images)
            except LLMError as e:
                log["error"], log["result"] = f"LLM endpoint failed: {e}", "endpoint_error"
                self._log(bdir, log, t0)
                stop = log["error"]
                counts["endpoint_error"] += 1
                break
            log["raw_output"] = raw
            if getattr(self.llm, "last_call", None):       # online client: model, tokens, seconds, thinking summary
                log["llm_call"] = self.llm.last_call

            label = "invalid output"
            try:
                action = parse_repair_action(raw)
                log["action"] = action
                label = brief(action)
                kind = action["action"]
                if kind == "give_up":
                    gave_up = action["diagnosis"]
                    log["result"] = "give_up"
                    self._log(bdir, log, t0)
                    stop = "give_up"
                    break
                if kind == "dismiss":
                    if region is None:
                        raise RejectedOutput("no region is open, so there is nothing to dismiss")
                    dismissed[region.key] = {"step": step, "regime": regime, "kind": region.kind,
                                             "title": region.title, "diagnosis": action["diagnosis"]}
                    if region.kind == "prism" and (region.data or {}).get("joined") and region.shape is not None:
                        # neighbouring prisms asked about together, dismissed: they still come one by one
                        building.setdefault("joined_done", []).append(region.shape)
                    elif region.kind == "prism" and region.shape is not None:
                        building["parts_done"].append(region.shape)    # dismissed: this prism is done
                    elif regime in ("surfaces", "underfit", "lines", "parts", "terraces") and region.shape is not None:
                        self._dismissed_places.append((step, region.shape, action["diagnosis"]))
                    digest.append(f"- step {step}: dismissed [{region.title}] as not a defect")
                    log["result"] = "dismissed"
                    counts["dismissed"] += 1
                    self._log(bdir, log, t0)
                    continue
                if kind == "rebuild_full":
                    if region is not None:
                        raise RejectedOutput("rebuild_full is available only when no region is left to work on; "
                                             "a region is open now")
                    rebuilds += 1
                    candidate = weld(build(action["geometry"], building["footprint"], ground, self.limits))
                    notes = [f"rebuilt: {len(action['geometry']['parts'])} parts, {len(candidate.faces)} faces"]
                else:
                    if region is None:
                        raise RejectedOutput("no region is open; the actions now are rebuild_full and give_up")
                    check_in_region(action, region)
                    judged = None
                    if kind in SURFACE_ACTIONS:
                        candidate, notes, judged = self._apply_surface(model, action, building, region)
                    elif kind in STRUCTURE_ACTIONS:
                        candidate, notes, judged = self._apply_structure(model, action, building, region)
                    else:
                        candidate, notes = self._apply(model, action, building, region)
            except (RejectedOutput, BuildError, FixError) as e:
                log["error"], log["result"] = str(e), "rejected"
                counts["rejected"] += 1
                if region:
                    tries[region.key].append(f"step {step}: {label} -> REJECTED: {e}")
                    spent[region.key] += isinstance(e, FixError)   # a refused edit is a try; a malformed answer is not
                digest.append(f"- step {step}: {label} -> REJECTED: {e}")
                self._log(bdir, log, t0)
                continue

            mesh_path = bdir / f"step_{step:02d}.obj"
            candidate.write_obj(mesh_path)
            after = self.scorer(candidate, building)
            log.update(mesh_path=str(mesh_path), notes=notes, intrinsic_after=after.to_dict())
            change = _change_text(report, after)
            if kind == "rebuild_full":
                bar = max(report.index if report else -1.0, pipeline_report.index if pipeline_report else -1.0)
                # Last resort, and it must beat the pipeline mesh in every respect the scores see:
                # a higher index, and no sub-score below the pipeline mesh's.
                # ... nor below the current mesh's: a flat box that trades the roof the edits
                # reached for a perfect plan outline is not an improvement.
                lower = _below(after, pipeline_report, report)
                turned = self._type_change(current, candidate, building)
                keep = after.index > bar + EPS and not lower and not turned
                verdict = "KEPT" if keep else (
                    f"DISCARDED: {turned}" if turned else
                    f"DISCARDED: {', '.join(lower)} is below the pipeline mesh's or the current mesh's" if lower else
                    f"DISCARDED: it does not score above the current mesh ({report.index:.3f})"
                    if report and report.index >= bar - EPS else
                    f"DISCARDED: it does not score above the pipeline mesh ({pipeline_report.index:.3f})"
                    if pipeline_report else "DISCARDED")
                log["result"] = "kept" if keep else "discarded"
            else:
                if kind in SURFACE_ACTIONS:
                    # The surfaces regime has its own keep rule: valid surfaces in the DSM. The roof
                    # type is the mode's business there, not the evidence rule's.
                    log["validity"] = _slim(judged)
                    why_not = _structure_loss(report, after, regime) or _lost_pass(report, after) \
                        or V.assess_model(model, building).val.why_not(judged)
                    change += (f"; q_valid {judged['dq_common']:+.3f} ({judged['cells_gained']:+d} DSM cells within "
                               f"{V.TOL_M:g} m of the roof)")
                elif kind in STRUCTURE_ACTIONS:
                    # Underfit and shape: the distance to the DSM over the area changed decides, on the mesh as built.
                    after_m = self._distance_after(candidate, building, judged["mask"])
                    log["structure"] = {k: v for k, v in judged.items() if k != "mask"} | {"after_m_built": after_m}
                    why_not = _structure_loss(report, after, regime) or _lost_pass(report, after) or (
                        self._type_change(current, candidate, building)
                        if self.budget.roof_type_structure and kind != "fit_terraces" else None) or S.why_not(
                        judged["before_m"], after_m, "move_line_direction" if judged.get("how") == "direction" else
                        "clean_noise" if judged.get("how") == "noise" else kind,
                        judged.get("offered_m"))
                    change += (f"; mean DSM distance over the area {judged['before_m']:.2f} -> "
                               + (f"{after_m:.2f} m" if after_m is not None else "not measured"))
                else:
                    why_not = self._type_change(current, candidate, building) or _no_gain(report, after, model, build_model(candidate, ground), regime)
                if self.budget.keep_by == "evidence" and kind not in SURFACE_ACTIONS:
                    # The scores are hard checks here; what keeps the edit is evidence from the inputs.
                    why_not, log["keep_evidence"] = self._keep_by_evidence(
                        kind, regime, region, report, after, current, candidate, model, building, judged,
                        after_m if kind in STRUCTURE_ACTIONS else None, bdir, step, bid, deadline)
                    seen = log["keep_evidence"].get("picture") or {}
                    if seen.get("verdict"):
                        change += f"; roof image: the mesh {_VERDICT_TEXT[seen['verdict']]}"
                keep = why_not is None
                verdict = "KEPT" if keep else f"ROLLED BACK: {why_not}, the mesh is as before"
                log["result"] = "kept" if keep else "rolled_back"
                spent[region.key] += 1
                tries[region.key].append(f"step {step}: {label} -> {verdict.split(':')[0]}; {change}"
                                         + (f"; {notes[0]}" if notes else ""))
            counts[log["result"]] += 1
            digest.append(f"- step {step}: {label}" + (f" on [{region.title}]" if region else "")
                          + f" -> {verdict}; {change}")
            if keep and region is not None and region.kind in ("prism", "terraces") and region.shape is not None:
                building["parts_done"].append(region.shape)        # this prism is done: on to the next
            if keep and region is not None and region.kind == "terraces" and region.shape is not None:
                building.setdefault("terraces_done", []).append(region.shape)   # its faces are not underfit faces
            if keep and region is not None and region.regime == "noise" and (region.data or {}).get("offer") is not None:
                building.setdefault("noise_moved", []).extend((region.data.get("used") or region.data["offer"]).pieces)
            if keep:
                current, report = candidate, after
                provenance = "agent_rebuild" if kind == "rebuild_full" else (
                    provenance if provenance == "agent_rebuild" else "agent_local")
            self._log(bdir, log, t0)

        return self._finish(building, bdir, start, step, stop, current, report, pipeline_report, provenance,
                            gave_up, digest, dismissed, set_aside, counts)

    # --- pieces --------------------------------------------------------------

    def _type_change(self, current: Mesh | None, candidate: Mesh, building: dict) -> str | None:
        """Why the candidate is refused for its roof type, or None. An edit that turns level roof
        pitched or pitched roof level needs strong evidence in the DSM: the height error over
        that part must at least halve ("evidence"), or it is never kept ("keep")."""
        mode = self.budget.roof_type
        if mode not in ("keep", "evidence") or current is None:
            return None
        share = roof_type_change(current, candidate)
        if share <= self.budget.roof_type_share:
            return None
        what = f"it turns {100 * share:.0f} % of the roof from level to pitched or from pitched to level"
        if mode == "keep":
            return what + "; the roof type of the mesh is kept, only heights and outlines may change"
        ev = roof_type_evidence(current, candidate, building)
        if ev is None:
            return what + ", and there are no DSM samples there to show that the roof is so"
        if ev["after_m"] <= self.budget.roof_type_evidence * ev["before_m"]:
            return None
        return (what + f", and the DSM does not show that clearly: the mean height error there goes from "
                f"{ev['before_m']:.2f} m (a level surface taken at its best height) to {ev['after_m']:.2f} m, "
                f"it would have to fall to {self.budget.roof_type_evidence * ev['before_m']:.2f} m or less")

    @staticmethod
    def _pipeline_mesh(building: dict) -> Mesh | None:
        """The mesh of the pipeline's latest attempt that has one, welded (index clean-up only)."""
        mesh = None
        for att in building.get("attempts") or []:
            path = Path(building.get("_queue_dir", ".")) / att["mesh_path"] if att.get("mesh_path") else None
            if path and path.exists():
                m = Mesh.read_obj(path)
                if m.faces:
                    mesh = m
        return weld(mesh) if mesh else None

    def _next_region(self, model: SurfaceModel, report: IntrinsicReport, building: dict, spent: dict,
                     dismissed: dict, set_aside: dict) -> tuple[str | None, Region | None, int]:
        """The worst open region of the first failing regime that has one: (regime, region, open
        regions in that regime). Regions the LLM dismissed, or tried max_tries_per_region times,
        are not raised again."""
        order = report.regime_order()
        extra = building.get("refine_regimes") or []
        if "underfit" in extra:
            # LIAO's order (2026-12-15): topology by the intrinsic BMQI sub-scores first, then underfit faces
            # by the distance to the DSM, then what other sub-scores still fail, then shape consistency
            first = [r for r in order if r in TOPOLOGY_FIRST]
            late = ("shape", "parts", "lines") if "parts" in extra else ("shape",)
            order = first + [r for r in extra if r not in late] + [r for r in order if r not in first] + \
                [r for r in extra if r in late]
        else:
            order += [r for r in extra if r not in order]     # after every failing sub-score (the surfaces regime)
        for regime in order:
            found = []
            try:
                regions = localize(regime, model, building, self.gate.thresholds, self.fit)
            except Exception as e:   # a localizer that fails on a broken mesh leaves its regime without regions
                self.localizer_errors.append(f"{building.get('id')}: {regime}: {type(e).__name__}: {e}")
                regions = []
            for r in regions:
                if r.key in dismissed:
                    continue
                if regime in ("surfaces", "underfit", "lines", "parts", "terraces") and r.kind != "prism" and \
                        self._same_place(r, dismissed):
                    continue
                if spent.get(r.key, 0) >= self.budget.max_tries_per_region:
                    set_aside.setdefault(r.key, r.title)
                    if r.kind == "prism" and r.shape is not None:
                        building.setdefault("parts_done", []).append(r.shape)    # set aside: done too
                    continue
                found.append(r)
            if found:
                found.sort(key=lambda r: (-r.severity, spent.get(r.key, 0)))   # worst first; it returns with its tries
                return regime, found[0], len(found)
        return None, None, 0

    def _apply(self, model: SurfaceModel, action: dict, building: dict, region: Region | None = None) -> tuple[Mesh, list[str]]:
        """Carry out the local fix; with params.also, the same close_hole on the other holes
        named, found again by position after each edit (ids change when the mesh does)."""
        try:
            if action["action"] in FOOTPRINT_ACTIONS:
                if region is None or region.shape is None:
                    raise FixError(f"{action['action']} works on the area of a position region; this region has none")
                edit = clip_to_footprint if action["action"] == "clip_to_footprint" else extend_to_footprint
                return edit(model, building, region.shape)
            result = apply_local_fix(model, action, building)
        except FixError:
            raise
        except Exception as e:   # a bug in an edit must not end the run: the LLM is told, the step is logged
            raise FixError(f"the edit could not be carried out ({type(e).__name__}: {e})") from e
        mesh, notes = result.mesh, list(result.notes)
        if action["action"] == "remove_faces" and action["params"].get("by") == "patch":
            mesh, notes = self._patch_gap(model, mesh, action, building, notes)
        also = action["params"].get("also") or []
        if also:
            anchors = [(hid, model.holes[hid].centroid) for hid in also if hid in model.holes]
            done = 0
            for hid, centre in anchors:
                again = build_model(mesh, model.ground_z)
                match = min(again.holes.values(), default=None,
                            key=lambda h: sum((a - b) ** 2 for a, b in zip(h.centroid, centre)))
                if match is None or sum((a - b) ** 2 for a, b in zip(match.centroid, centre)) > 0.05 ** 2:
                    notes.append(f"{hid}: not found again after the earlier edits of this step")
                    continue
                try:
                    step = apply_local_fix(again, {**action, "target": match.id}, building)
                    mesh, done = step.mesh, done + 1
                except Exception as e:
                    notes.append(f"{hid}: {e}")
            notes.append(f"same action carried out on {done} of {len(also)} other holes")
        return weld(mesh), notes

    @staticmethod
    def _apply_surface(model: SurfaceModel, action: dict, building: dict, region: Region) -> tuple[Mesh, list[str], dict]:
        """build_part / replane_surface: the roof map of the mesh is edited and the solid made
        again from it. Returns the mesh, notes and the validity judgement of what was built."""
        prop = (region.data or {}).get("proposal")
        if prop is None:
            raise FixError(f"{action['action']} works on a region of the surfaces regime; this region is none")
        by, p = action["params"].get("by"), action["params"]
        if by not in prop.options:
            raise RejectedOutput(f'params.by must be {" or ".join(repr(k) for k in prop.options)} for this region')
        plane = prop.options[by]
        a = V.assess_model(model, building)
        try:
            if action["action"] == "build_part":
                if prop.kind != "part":
                    raise FixError("build_part needs a region with a part to build")
                if p.get("height_m") is not None:
                    if by != "level":
                        raise RejectedOutput('params.height_m goes with by "level" only')
                    h = float(p["height_m"])
                    if not 0.0 < h < 500.0:
                        raise RejectedOutput("params.height_m must be a height above ground in metres")
                    plane = [0.0, 0.0, h]
                rm, area = V.cut_part(a.roofmap, prop.polygon, plane)
                judged = a.val.judge([("part", a.frame.mask_of(area), plane, "new")])
                notes = [f"part of {area.area:.1f} m2 cut out of {', '.join(prop.sids)} and stood "
                         f"{V.plane_text(plane, *prop.centre[:2])}"]
            else:
                if prop.kind != "replane" or action["target"] != prop.sids[0]:
                    raise FixError("replane_surface needs the surface this region is about")
                rm = V.copy_map(a.roofmap)
                rm.replane(prop.sids[0], plane)
                judged = a.val.judge([("refit", prop.sids[0], plane, None)])
                notes = [f"{prop.sids[0]} now stands {V.plane_text(plane, *prop.centre[:2])}"]
            mesh = rm.to_mesh()
        except RoofMapError as e:
            raise FixError(f"the roof could not be made again with this change ({e})") from e
        return weld(mesh), notes, judged

    @staticmethod
    def _dsm_closeup(building: dict, region: Region, path: Path) -> list[tuple[str, str]]:
        """For a surfaces region: the DSM around it at its native pixel size."""
        if region.regime not in ("surfaces", "underfit", "lines", "parts", "noise", "terraces") or region.bbox is None or \
                region.kind == "prism":
            return []
        lines = [np.asarray(line)[:, :2] for line in region.polylines] or RepairHarness._outline_of(region)
        what = (", the magenta outline is the part" if region.polylines else
                ", the magenta outline is the surface" if lines else "")
        if region.kind in ("ridge_offset", "step_offset", "edge_direction"):
            lines = [np.asarray(line)[:, :2] for line in region.polylines]
            what = ", the magenta lines are the mesh's line and the DSM's line"
        elif region.regime == "underfit":
            shape = region.shape
            rings = [np.asarray(r.coords)[:, :2] for g in getattr(shape, "geoms", [shape]) for r in (g.exterior,)] \
                if shape is not None else []
            lines = rings + [np.asarray(line)[:, :2] for line in region.polylines]
            what = ", the magenta lines are the face's outline" + (
                " and the line it would be split along" if region.polylines else "")
        out, fp = [], None
        try:
            f = V.frame_of(building)
            fp = f and f.footprint
            seen = f and dsm_closeup(f.Zn, f.xn[0] - f.px / 2, f.yn[0] - f.px / 2, f.px, region.bbox, path, lines,
                                     footprint=fp)
            if seen:
                out.append((f"DSM around the region ({f.px:g} m pixels, north up, 2 m margin; inside the building "
                            f"darkest {seen[0]:.1f} m, lightest {seen[1]:.1f} m above ground; the cyan line is the "
                            f"building outline and what lies outside it is tinted blue{what}):", str(path)))
        except Exception:
            pass
        # the same window of the roof image: what stands there, a roof surface or something on the roof
        try:
            refs = building.get("refs") or {}
            shot = path.with_name(path.stem.replace("_dsm", "_roof") + ".png")
            if image_closeup(Path(building.get("_queue_dir", ".")) / refs["roof_image"], refs["roof_image_frame"],
                             region.bbox, shot, lines, footprint=fp):
                out.append(("Roof image around the region (the same window, north up"
                            + (", the cyan line is the building outline" if fp is not None else "") + f"{what}):",
                            str(shot)))
        except Exception:
            pass
        return out

    @staticmethod
    def _apply_structure(model: SurfaceModel, action: dict, building: dict, region: Region) -> tuple[Mesh, list[str], dict]:
        """split_surface / fit_prism: the roof map is edited and the solid made again from it."""
        kind, p = action["action"], action["params"]
        try:
            if kind in ("split_surface", "move_line", "clean_noise", "fit_terraces"):
                offer = (region.data or {}).get("offer")
                want = {"move_line": "line", "clean_noise": "noise", "fit_terraces": "terrace"}.get(kind)
                if offer is None or (offer.kind == want if want else offer.kind not in ("line", "noise", "terrace")) is False:
                    raise FixError(f"{kind} works on a region that offers it; this region does not")
                if kind == "clean_noise" and (p or {}).get("faces"):
                    st = S.state_of(model, building)        # only the pieces the LLM picked
                    if st is None:
                        raise FixError("clean_noise needs the building's DSM grid")
                    try:
                        offer = S.noise_subset(st[1], st[0], offer, p["faces"])
                    except (ValueError, RoofMapError) as e:
                        raise FixError(str(e)) from e
                region.data["used"] = offer
                rm = offer.roofmap
                judged = {"before_m": offer.before_m, "offered_m": offer.after_m, "mask": offer.mask,
                          "kind": offer.kind, "how": offer.how}
                notes = [("terraces: " + "; ".join(offer.notes) if offer.kind == "terrace" else
                          "noise cleaned: " + "; ".join(offer.notes) if offer.kind == "noise" else
                          f"{' and '.join(offer.names)}: the {offer.how} moved to the DSM's line" if offer.kind == "line" else
                          f"{offer.sid} split into {len(offer.pieces)} pieces as offered" if offer.kind == "split" else
                          f"{offer.sid} given to " + " and ".join(sorted({q['to'] for q in offer.pieces})))]
            else:
                st = S.state_of(model, building)
                if st is None:
                    raise FixError("fit_prism needs the building's DSM grid")
                frame, rm0, g0 = st
                listed = [k.name for k, _, _ in S.listed_kinds(S.kinds_for(g0, list(p["surfaces"])))]
                by = "flat" if p["by"] == "box" else p["by"]
                if listed and by not in listed:
                    raise FixError(f"{p['by']} is not among the roof kinds the DSM gives these faces "
                                   f"({', '.join(listed)}): pick one of those or dismiss")
                try:
                    fit = S.fit_prism(rm0, frame, list(p["surfaces"]), p["by"])
                except ValueError as e:
                    raise FixError(str(e)) from e
                rm = fit.roofmap
                if fit.after_m is not None and fit.before_m is not None and abs(fit.after_m - fit.before_m) < 0.005 and \
                        len(fit.pieces) == len(p["surfaces"]):
                    raise FixError(f"these faces already are this {p['by']}: the fit changes nothing")
                judged = {"before_m": fit.before_m, "offered_m": fit.after_m, "mask": fit.mask, "prism": fit.kind,
                          "surfaces": fit.sids, "fitted": {k: (round(v, 3) if isinstance(v, float) else v)
                                                           for k, v in fit.fitted.items()}}
                bits = ", ".join(f"{k.replace('_', ' ')} {v:.2f}" for k, v in fit.fitted.items() if isinstance(v, float))
                notes = [f"{', '.join(fit.sids)} fitted as one {fit.kind} ({bits}); {len(fit.pieces)} face(s); "
                         f"DSM under them: {fit.fitted.get('dsm')}"]
            mesh = rm.to_mesh()
        except RoofMapError as e:
            raise FixError(f"the roof could not be made again with this change ({e})") from e
        mesh = weld(mesh)
        gap = RepairHarness._lost_roof(model, mesh, building)
        if gap:
            raise FixError(gap)
        return mesh, notes, judged

    @staticmethod
    def _lost_roof(model: SurfaceModel, mesh: Mesh, building: dict, slack_m2: float = 0.5) -> str | None:
        """Why the edited roof would break the next steps, or None: read back from the new mesh, the
        roof must still cover the footprint as before (a face steep enough to read as a wall leaves a
        hole that every later rebuild from the roof would keep)."""
        try:
            fp = V.frame_of(building).footprint
            shapely = S._shapely()
            hole = lambda m: float(shapely.difference(fp, shapely.union_all([c.polygon for c in RoofMap.from_model(m).cells])).area)
            before, after = hole(model), hole(build_model(mesh, building["ground_z"]))
        except Exception:
            return None
        if after > before + slack_m2:
            return (f"read back from the new mesh, {after - before:.1f} m2 of the footprint would have no roof face "
                    "(a face steep enough to count as a wall): the edit is refused")
        return None

    def _keep_by_evidence(self, kind: str, regime: str | None, region: Region | None, report: IntrinsicReport,
                          after: IntrinsicReport, current: Mesh, candidate: Mesh, model: SurfaceModel,
                          building: dict, judged: dict | None, after_m: float | None, bdir: Path, step: int,
                          bid: str, deadline: float) -> tuple[str | None, dict]:
        """keep_by "evidence": (why the edit is undone or None, what was measured and seen, for the log).
        The GT-free scores are hard checks only; the DSM fit and the roof image decide."""
        ev: dict = {"rule": "evidence", "picture_check": self.budget.picture_check, "kept_by": None}
        structure = kind in STRUCTURE_ACTIONS
        hard = _structure_loss(report, after, regime, index=False) or _lost_pass(report, after) or (
            None if structure and (not self.budget.roof_type_structure or kind == "fit_terraces")
            else self._type_change(current, candidate, building))
        if hard:
            ev["hard_check"] = hard
            return hard, ev
        # 1. The fit to the inputs, measured.
        if structure:
            before_m = judged["before_m"]
            if after_m is None:
                return "the DSM distance could not be measured after the edit", ev
            fits = {"DSM distance over the area changed": (before_m, after_m, "m")}
            repaired = False
        else:
            fits = {name: (was, now, "m2" if "area" in name else "m") for name, (was, now) in _misfit(report, after).items()}
            repaired = _structure(after) < _structure(report) or \
                defect_count(build_model(candidate, building["ground_z"])) < defect_count(model)
        eps = {"m": FIT_GAIN_M, "m2": PLAN_GAIN_M2}
        cap = {"m": S.FIT_CAP_M, "m2": PLAN_CAP_M2}
        ev["fit"] = {name: {"before": round(was, 4), "after": round(now, 4), "unit": unit} for name, (was, now, unit) in fits.items()}
        worse = [f"{name} {was:.2f} -> {now:.2f} {unit} (at most {cap[unit]:g} {unit} worse is allowed)"
                 for name, (was, now, unit) in fits.items() if now > was + cap[unit]]
        if worse:
            return "the fit to the inputs gets worse: " + "; ".join(worse), ev
        better = [name for name, (was, now, unit) in fits.items() if now <= was - eps[unit]]
        ev["fit_improves"], ev["defect_repaired"] = bool(better), repaired
        # fit_terraces rests on what the reading measured (the drop below each strip, the level roof above it);
        # a plane through strip and tread can lie as close to the DSM, so no fall of the distance is asked of it.
        terrace = kind == "fit_terraces"
        measured = bool(better) or repaired or terrace
        # 2. The roof image, judged by the LLM without the numbers.
        ask = self.budget.picture_check == "always" or not measured
        verdict = None
        if ask:
            ev["picture"] = self._picture_verdict(kind, region, model, candidate, building, bdir, step, bid, deadline)
            verdict = ev["picture"].get("verdict")
        if verdict == "before_closer":
            return ("the roof image agrees better with the mesh before the edit: "
                    + str(ev["picture"].get("reason") or "")[:300]), ev
        if measured:
            ev["kept_by"] = ("DSM fit" if better else "defect repaired" if repaired else "riser and level roof in the DSM")
            return None, ev
        if verdict == "after_closer":
            ev["kept_by"] = "roof image"
            return None, ev
        shown = "; ".join(f"{name} {was:.3f} -> {now:.3f} {unit}" for name, (was, now, unit) in fits.items()) or "no fit measure moved"
        return ("nothing in the inputs supports the edit: the fit does not improve (" + shown + ") and the roof image "
                + ("does not tell the two meshes apart" if verdict == "same" else "could not be compared")), ev

    def _picture_verdict(self, kind: str, region: Region | None, model: SurfaceModel, candidate: Mesh, building: dict,
                         bdir: Path, step: int, bid: str, deadline: float) -> dict:
        """A second, blind look: the roof image and the mesh from above before and after the edit, as A and B
        in an order the step number sets. {"verdict": after_closer | before_closer | same | None, ...}."""
        out: dict = {"asked": False, "verdict": None}
        try:
            frame, rm, _ = S.state_of(model, building)
            rm_after = RoofMap.from_model(build_model(candidate, building["ground_z"]))
            bbox, fp = (region.bbox if region is not None else None) or fp_bbox(frame.footprint), frame.footprint
            refs = building.get("refs") or {}
            roof = bdir / f"step_{step:02d}_keep_roof.png"
            if not refs.get("roof_image") or not image_closeup(
                    Path(building.get("_queue_dir", ".")) / refs["roof_image"], refs["roof_image_frame"], bbox, roof,
                    polylines=[np.asarray(line)[:, :2] for line in (region.polylines if region is not None else [])],
                    footprint=fp):
                out["error"] = "no roof image of this place"
                return out
            after_is_a = (step + sum(map(ord, bid))) % 2 == 0
            views = {}
            for name, m in (("A", rm_after if after_is_a else rm), ("B", rm if after_is_a else rm_after)):
                path = bdir / f"step_{step:02d}_keep_{name}.png"
                # Colours by place, not by name or order (an edit renames faces and changes their count: a face
                # the edit left alone keeps its colour), and the slope drawn: an edit that turns a level face
                # pitched moves no border, and must still show.
                cells = [(f"{k}", c.polygon, c.plane) for k, c in enumerate(m.cells)]
                if not nadir_view(cells, bbox, path, footprint=fp, contours_m=CONTOUR_M, labels=_pitch_labels(cells),
                                  colours={name: _place_number(poly) for name, poly, _ in cells}):
                    out["error"] = "the mesh could not be drawn from above"
                    return out
                views[name] = str(path)
        except Exception as e:
            out["error"] = f"pictures: {e}"
            return out
        images = [("Roof image (north up, the cyan line is the building outline"
                   + (", the magenta line marks the place" if region is not None and region.polylines else "") + "):", str(roof)),
                  ("Mesh roof from above, version A (same window):", views["A"]),
                  ("Mesh roof from above, version B (same window):", views["B"])]
        user = (f"Building {bid}" + (f", at [{region.title}]" if region is not None else "") + ".\n"
                f"The two versions differ in: {WHAT_CHANGED.get(kind, 'one local edit of the roof (' + kind + ')')}.\n"
                "Pictures, in order: " + "; ".join(label.rstrip(":") for label, _ in images) + ".\n"
                "Which version agrees better with the real roof as the roof image shows it at that place: A, B, or same?")
        out.update(asked=True, order="A = after the edit" if after_is_a else "A = before the edit",
                   images=images, prompt=user)
        try:
            raw = self.llm.complete([{"role": "system", "content": VERDICT_SYSTEM}, {"role": "user", "content": user}],
                                    VERDICT_SCHEMA, f"{bid}#keep", max(deadline - time.monotonic(), 1.0), images)
        except LLMError as e:
            out["error"] = f"LLM endpoint failed: {e}"
            return out
        out["raw_output"] = raw
        if getattr(self.llm, "last_call", None):
            out["llm_call"] = self.llm.last_call
        try:
            answer = json.loads(extract_json(raw))
            closer = answer.get("closer") if isinstance(answer, dict) else None
        except (ValueError, TypeError):
            closer = None
        if closer not in ("A", "B", "same"):
            out["error"] = "the answer names neither A, B nor same"
            return out
        out["reason"] = str(answer.get("reason") or "")
        out["verdict"] = "same" if closer == "same" else (
            "after_closer" if (closer == "A") == after_is_a else "before_closer")
        return out

    @staticmethod
    def _distance_after(candidate: Mesh, building: dict, mask) -> float | None:
        try:
            frame = V.frame_of(building)
            g = S.Grid(frame, RoofMap.from_model(build_model(candidate, building["ground_z"])))
            return g.distance(mask)
        except Exception:
            return None

    @staticmethod
    def _shape_views(model: SurfaceModel, building: dict, region: Region, path: Path) -> list[tuple[str, str]]:
        """For the shape region: the roof image of the whole building and a nadir view of the mesh
        in the same window, faces in colour with their ids."""
        if region.kind == "terraces":
            return RepairHarness._terrace_views(model, building, region, path)
        if region.regime != "shape" and region.kind != "prism":
            return []
        out = []
        try:
            frame, rm, _ = S.state_of(model, building)
            bbox, fp = region.bbox, frame.footprint
            refs = building.get("refs") or {}
            shot = path.with_name(path.stem.replace("_nadir", "_roof") + ".png")
            if refs.get("roof_image") and image_closeup(Path(building.get("_queue_dir", ".")) / refs["roof_image"],
                                                        refs["roof_image_frame"], bbox, shot, footprint=fp):
                out.append(("Roof image of the building (north up, the cyan line is the building outline):", str(shot)))
            labels = {}
            for c in rm.cells:
                name = c.source or c.id
                if name not in labels or c.polygon.area > labels[name][1]:
                    q = c.polygon.representative_point()
                    labels[name] = ((q.x, q.y), c.polygon.area)
            if nadir_view([(c.source or c.id, c.polygon, c.plane) for c in rm.cells], bbox, path, footprint=fp,
                          labels={k: v[0] for k, v in labels.items() if v[1] >= 1.0}):
                out.append(("Nadir view of the mesh in the same window (each roof face in its own colour with its id, "
                            "shaded by slope with the light from the north-west):", str(path)))
        except Exception:
            pass
        out += RepairHarness._kind_views(model, building, region, path)
        return out

    @staticmethod
    def _terrace_views(model: SurfaceModel, building: dict, region: Region, path: Path) -> list[tuple[str, str]]:
        """For a terraces region: the roof image, the mesh now and the terraced reading on offer, from above in
        one window, with the slope drawn (lines of equal height, a label per larger face)."""
        out = []
        try:
            frame, rm, _ = S.state_of(model, building)
            bbox, fp = region.bbox, frame.footprint
            refs = building.get("refs") or {}
            shot = path.with_name(path.stem.replace("_nadir", "_roof") + ".png")
            if refs.get("roof_image") and image_closeup(Path(building.get("_queue_dir", ".")) / refs["roof_image"],
                                                        refs["roof_image_frame"], bbox, shot, footprint=fp):
                out.append(("Roof image of the place (north up, the cyan line is the building outline):", str(shot)))
            how = (f"each roof face in its own colour, white lines of equal height every {CONTOUR_M:g} m across a "
                   "pitched face and none on a level one, LEVEL or the pitch and the direction it rises toward on the "
                   "larger faces")
            for name, m, label in (("now", rm, "The mesh now, from above in the same window"),
                                   ("offer", region.data["offer"].roofmap, "The terraced reading on offer, from above in the same window")):
                cells = [(f"{k}", c.polygon, c.plane) for k, c in enumerate(m.cells)]
                shot = path.with_name(path.stem.replace("_nadir", f"_terraces_{name}") + ".png")
                if nadir_view(cells, bbox, shot, footprint=fp, contours_m=CONTOUR_M, labels=_pitch_labels(cells),
                              colours={nm: _place_number(poly) for nm, poly, _ in cells}):
                    out.append((f"{label} ({how}):", str(shot)))
        except Exception:
            pass
        return out

    @staticmethod
    def _kind_views(model: SurfaceModel, building: dict, region: Region, path: Path, most: int = 3) -> list:
        """For the largest prisms of several faces: the mesh now and each listed roof kind built,
        side by side, seen from the south-west, the prism's faces tinted."""
        from .region_render import render_region, tiles_png
        out = []
        try:
            frame, rm, g = S.state_of(model, building)
            groups, _ = S.prism_groups(g)
            groups = [grp for grp in groups if any(n in model.surfaces for n in grp)]
            only = (region.data or {}).get("index") if region.kind == "prism" else None
            joined = region.kind == "prism" and bool((region.data or {}).get("joined"))
            if joined:
                groups, only = [list(region.data["group"])], 0
            shown = 0
            for k, grp in enumerate(groups):
                if shown >= most:
                    break
                if only is not None:
                    if k != only:
                        continue
                elif len(grp) < 2:
                    continue
                listed = S.kinds_for(g, grp)[:S.SHOW_KINDS]
                if not listed:
                    continue
                area = S._shapely().union_all([g.polygon(n) for n in grp])
                tiles, names = [], ["the mesh now"]

                def tinted(m):
                    import shapely
                    V, F = np.asarray(m.V), np.asarray(m.F)
                    tri = V[F]
                    nz = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])[:, 2]
                    c = tri.mean(axis=1)
                    inside = shapely.contains_xy(area.buffer(-0.05), c[:, 0], c[:, 1])
                    return [int(i) for i in np.nonzero(inside & (nz > 1e-9))[0]]

                tiles.append(render_region(model, None, faces=tinted(model), view="oblique", size=320))
                for kd, info, _ in listed:
                    try:
                        fit = S.fit_prism(rm, frame, list(grp), kd.name)
                        cand = build_model(weld(fit.roofmap.to_mesh()), building["ground_z"])
                    except Exception:
                        continue
                    tiles.append(render_region(cand, None, faces=tinted(cand), view="oblique", size=320))
                    names.append(f"{kd.name} ({kd.jp}) {info['distance_m']:.2f} m")
                if len(tiles) < 2:
                    continue
                pname = "J" if joined else f"P{k + 1}"
                shot = path.with_name(path.stem.replace("_nadir", "") + f"_kinds_{pname}.png")
                if tiles_png(tiles, shot):
                    out.append((("The joined prisms" if joined else f"Prism {pname}") + f" ({', '.join(grp)}, tinted) from the south-west, left to right: "
                                + "; ".join(names) + ":", str(shot)))
                    shown += 1
        except Exception:
            pass
        return out

    def _same_place(self, region: Region, dismissed: dict) -> bool:
        """A dismissal answers for its place, not for one offer: an offer that lies mostly inside a
        place the LLM dismissed (the same strip come back as a re-plane of the surface under it,
        or as a part with another centre) is not raised. A smaller overlap is told to the LLM."""
        if region.shape is None or region.shape.is_empty:
            return False
        for step, place, diagnosis in getattr(self, "_dismissed_places", []):
            try:
                common = region.shape.intersection(place).area
            except Exception:
                continue
            if common >= V.SAME_PLACE * region.shape.area:
                dismissed[region.key] = {"step": None, "regime": region.regime, "kind": region.kind,
                                         "title": region.title, "follows_step": step,
                                         "diagnosis": f"the place dismissed at step {step}: {diagnosis}"}
                return True
            if common >= V.NOTE_M2:
                region.lines.append(f"At step {step} you dismissed a place of {place.area:.1f} m2 that covers "
                                    f'{common:.1f} m2 of this region, as: "{diagnosis}".')
        return False

    @staticmethod
    def _outline_of(region: Region) -> list:
        """Plan outline of the surface a re-plane region is about, from the assessment that raised it."""
        try:
            a, sid = V._LAST.get("value"), region.targets[0]
            return [np.asarray(c.polygon.exterior.coords) for c in a.roofmap.cells if (c.source or c.id) == sid]
        except Exception:
            return []

    @staticmethod
    def _patch_gap(model: SurfaceModel, mesh: Mesh, action: dict, building: dict, notes: list[str]):
        """remove_faces with by "patch": close the loops the removal opened, in the same step.
        A loop counts when all its corners belonged to the removed faces; loops that were open
        before stay as they were."""
        gone = {tuple(round(c, 4) for c in model.V[v]) for f in action["params"]["faces"] for v in model.F[f]}
        closed = 0
        for _ in range(8):
            again = build_model(mesh, model.ground_z)
            mine = [h for h in again.holes.values() if h.closed
                    and all(tuple(round(c, 4) for c in again.V[v]) in gone for v in h.vertices)]
            if not mine:
                break
            try:
                step = apply_local_fix(again, {"action": "close_hole", "target": mine[0].id,
                                               "params": {**action["params"], "by": "patch", "faces": None}}, building)
            except Exception as e:
                notes.append(f"the gap left by the removal could not be patched: {e}")
                break
            mesh, closed = step.mesh, closed + 1
        notes.append(f"patched {closed} loop(s) that the removal opened" if closed
                     else "the removal opened no closed loop to patch")
        return mesh, notes

    def _user_prompt(self, building: dict, model: SurfaceModel | None, report: IntrinsicReport | None,
                     pipeline_report: IntrinsicReport | None, regime: str | None, region: Region | None,
                     n_open: int, region_tries: list[str], history: str, steps_left: int,
                     attached: list[str]) -> str:
        fp = building["footprint"]
        height = building.get("height_m")
        lines = [
            f"Building: {building['id']}",
            f"Footprint (edge k runs from vertex k to vertex k+1): {json.dumps(fp)}",
            f"Footprint bounding box: x {min(p[0] for p in fp):.1f} to {max(p[0] for p in fp):.1f}, "
            f"y {min(p[1] for p in fp):.1f} to {max(p[1] for p in fp):.1f} (metres, +x east, +y north)",
            *([f"Courtyards inside the footprint (open to the sky, no roof belongs there): "
               f"{json.dumps(building['footprint_holes'])}"] if building.get("footprint_holes") else []),
            f"{building.get('dsm_label', 'DSM')}: {dsm_summary(building)}",
            *([f"The DSM heights here are already shifted by {building['dsm_offset_m']:+.2f} m: one constant "
               "vertical offset between the DSM and the starting mesh (terrain), removed once for this building."]
              if building.get("dsm_offset_m") else []),
            (f"Building height: {height:g} m above ground (source: {building.get('height_source', 'unknown')})"
             if height is not None else "Building height: not given"),
            "Images attached below: " + ("; ".join(attached) or "none"),
            "",
        ]
        if report is None:
            lines += ["There is no pipeline mesh for this building.", ""]
        else:
            lines += [f"Current mesh: {report.faces} faces, {len(model.roofs())} roof surfaces, "
                      f"{len(model.walls())} walls, {len(model.holes)} open loops, {len(model.components)} component(s).",
                      "Scores of the current mesh (lowest first):", *("  " + s for s in report.lines()),
                      f"  index {report.index:.3f}" + (f" (the pipeline mesh you started from: {pipeline_report.index:.3f})"
                                                       if pipeline_report else ""), ""]
        if region:
            low = ", ".join(f"{k} {v:.2f}" for k, v in report.failing() if REGIME_OF[k] == regime)
            if regime == "surfaces":
                v = report.data.get("valid") or {}
                low = ("valid surfaces in the DSM" + (
                    f": {v['valid']} of {v['surfaces']} roof surfaces are valid, q_valid {v['q_valid']:.2f}"
                    if v.get("q_valid") is not None else ""))
            if regime == "noise":
                low = "noise: faces too small or too thin to be roof surfaces"
            if regime == "underfit":
                low = "underfit faces: one mesh face where the DSM has two surfaces"
            elif regime == "shape":
                low = "shape consistency: the roof's faces as whole prisms"
            elif regime == "lines":
                low = "ridge and step positions against the DSM"
            elif regime == "parts":
                low = ("one prism at a time, largest first: the lines inside it where the DSM has them, then its "
                       "roof kind, then the next prism")
            lines += [f"Regime this step: {regime} ({low}). {n_open} region(s) open in it; this is the worst:",
                      f"REGION: {region.title}", *region.lines, "",
                      "Parts you may name: " + (", ".join(region.targets) or "none"),
                      "Actions for this region:",
                      *(f"- {a}: {ACTION_HELP[a]}" for a in region.actions + ["dismiss", "give_up"]), ""]
            if region_tries:
                lines += ["Earlier tries on this region:", *("- " + t for t in region_tries), ""]
        else:
            bar = (f" It must score above {max(report.index, pipeline_report.index):.3f} on the index or it is discarded."
                   if report and pipeline_report else "")
            lines += ["No region is open: every region the localizers found is fixed, dismissed or set aside.",
                      "Actions now:", f"- rebuild_full: {ACTION_HELP['rebuild_full']}{bar}",
                      f"- give_up: {ACTION_HELP['give_up']}", ""]
        lines += ["Your steps so far:", history or "- none yet", "",
                  f"Steps left including this one: {steps_left}", "Answer with one JSON object."]
        return "\n".join(lines)

    def _finish(self, building, bdir, start, steps, stop, current, report, pipeline_report, provenance,
                gave_up, digest, dismissed, set_aside, counts) -> dict:
        """The final gate: once, on the last mesh, hidden from the LLM."""
        result = {"building_id": str(building.get("id")), "loop": "repair", "steps": steps, "stopped_by": stop,
                  "provenance": provenance,
                  "prior_failure_types": [k for k, _ in pipeline_report.failing()] if pipeline_report else ["no mesh"],
                  "intrinsic_start": pipeline_report.to_dict() if pipeline_report else None,
                  "intrinsic_end": report.to_dict() if report else None,
                  "step_results": dict(counts), "dismissed": list(dismissed.values()),
                  "localizer_errors": [e for e in self.localizer_errors if e.startswith(f"{building.get('id')}: ")],
                  "set_aside": list(set_aside.values()), "dsm_offset_m": building.get("dsm_offset_m", 0.0)}
        if current is None:
            result.update(outcome="human_review", summary="no mesh: the pipeline gave none and no rebuild was kept")
        else:
            final_path = bdir / "final.obj"
            current.write_obj(final_path)
            gate = self.gate.evaluate(current, building)
            result.update(outcome="accepted" if gate.passed else "human_review", mesh_path=str(final_path),
                          final_gate=gate.to_dict())
            if gate.passed:
                result["retrain_candidate"] = {"reviewed": False}
            result["summary"] = (f"{stop} after {steps} steps. Steps:\n" + ("\n".join(digest) or "- none")
                                 if steps else f"{stop}: the pipeline mesh went to the final gate without a step")
        if gave_up:
            result["diagnosis"] = gave_up
        if result["outcome"] == "human_review":
            result["human_agrees"] = None
        result["seconds"] = round(time.monotonic() - start, 2)
        (bdir / "outcome.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
        return result


FIT_GAIN_M = 0.005      # keep_by "evidence": a DSM distance or height error that falls by less than this did not fall
PLAN_GAIN_M2 = 0.1      # ... and a plan area off the footprint that falls by less than this did not fall
PLAN_CAP_M2 = 0.5       # ... and one that rises by more than this is a fit lost (the slack of the lost-roof check)
_VERDICT_TEXT = {"after_closer": "after the edit agrees better", "before_closer": "before the edit agrees better",
                 "same": "before and after agree equally"}


def fp_bbox(footprint) -> tuple:
    return tuple(float(v) for v in footprint.bounds)


GAIN = 1e-3  # a sub-score that rises by less than this did not rise
DROP = 5e-3  # an index that falls by less than this did not fall: a moved vertex shifts the fit scores a little


def defect_count(model: SurfaceModel) -> int:
    """Defects the surface model can count: open edges, edges that more than two faces use,
    faces with no area, faces wound against their surface. The final gate takes none of them."""
    return (sum(len(h.vertices) - (0 if h.closed else 1) for h in model.holes.values())
            + len(model.nonmanifold_edges) + len(model.degenerate_faces)
            + sum(len(s.inverted_faces) for s in model.surfaces.values()))


def _structure(report: IntrinsicReport, open_edges: bool = True) -> int:
    return sum(v for k, v in (report.data.get("q_topo") or {}).items() if open_edges or k != "open_edges")


def _below(after, *others) -> list[str]:
    """Sub-scores of a rebuilt mesh that are lower than the same sub-score of any of the other meshes."""
    return [k for k, v in after.subscores.items()
            if any(o is not None and v < o.subscores.get(k, 0.0) - GAIN for o in others)]


def _structure_loss(before: IntrinsicReport, after: IntrinsicReport, regime: str | None = None,
                    index: bool = True) -> str | None:
    """Why an edit is undone for what it does to the solid, or None: a dropped index (not with
    `index` False: the hard checks alone), more open or over-shared edges, more faces than the limit."""
    if index and after.index < before.index - DROP:
        return "the index dropped"
    more = _structure(after) - _structure(before)
    if more > 0 and regime != "topology":
        # Only an edit on a topology region may open the mesh on the way (remove, then close).
        return (f"the edit left {more} more open, over-shared or wrongly wound edges than before "
                f"({_structure(before)} -> {_structure(after)})")
    more = _structure(after, False) - _structure(before, False)
    if more > 0:
        # ... and no edit at all may add what closing cannot mend: an edge with more than two
        # faces, a face with a repeated corner, two faces wound against each other.
        return (f"the edit left {more} more over-shared edges, faces with no area or faces wound against "
                f"their neighbour than before ({_structure(before, False)} -> {_structure(after, False)})")
    over = after.faces > after.max_faces and after.faces > before.faces
    if over and regime != "topology":
        # Closing a hole may cost faces that a later merge wins back; no other edit may go over.
        return f"the edit takes the mesh to {after.faces} faces, over the limit of {after.max_faces}"
    return None


def _lost_pass(before: IntrinsicReport, after: IntrinsicReport) -> str | None:
    lost = [k for k, v in after.subscores.items()
            if v < after.mark(k) and before.subscores.get(k, 0.0) >= before.mark(k)]
    return f"{', '.join(lost)} fell below the pass mark" if lost else None


def _slim(j: dict) -> dict:
    """The validity judgement of an edit, for the step log."""
    keys = ("area", "width", "pitch", "share25", "share05", "thin", "testable", "valid", "bounded_share")
    return {"keep": j["keep"], "q_valid_after": j["q_valid"], "dq_common": j["dq_common"],
            "cells_gained": j["cells_gained"], "new_valid": j["new_valid"], "worse": j["worse"],
            "new": [{k: s.get(k) for k in keys} for s in j["new"]], "old": j["old"]}


def _no_gain(before: IntrinsicReport, after: IntrinsicReport, model: SurfaceModel, model_after: SurfaceModel,
             regime: str | None = None) -> str | None:
    """Why a local edit is not kept, or None when it is: the index must not drop, no sub-score
    that passed may fail, and something must be gained, a sub-score that rose or a counted
    defect that went away. An edit that changes the mesh without any gain is undone too, so the
    mesh does not drift on moves no score can see."""
    lost = _structure_loss(before, after, regime)
    if lost:
        return lost
    if after.index >= before.index + GAIN:
        return None                     # a clear gain, even where a passing sub-score (the face count) now fails
    lost = _lost_pass(before, after)
    if lost:
        return lost
    rose = any(v >= before.subscores.get(k, 0.0) + GAIN for k, v in after.subscores.items())
    if rose or defect_count(model_after) < defect_count(model) or _structure(after) < _structure(before):
        return None
    # q_fitP is the lower of an area term and a distance term, and the distance term is held by
    # the farthest piece. An edit that raises a term q_fitP does not show yet is a gain too, as
    # long as the other sub-scores do not lose more than the term gains.
    a, b = (before.data.get("q_fitP") or {}), (after.data.get("q_fitP") or {})
    rise = sum(max(b[k] - a[k], 0.0) for k in ("q_area", "q_boundary") if k in a and k in b)
    if rise >= GAIN:
        fell = {k: before.subscores.get(k, 0.0) - v for k, v in after.subscores.items()
                if v <= before.subscores.get(k, 0.0) - GAIN}
        if rise > sum(fell.values()):
            return None
        return (f"the plan came {rise:.3f} closer to the footprint but {', '.join(fell)} fell by "
                f"{sum(fell.values()):.3f} and no sub-score rose")
    return "no sub-score rose, no defect went away and the plan came no closer to the footprint"


def _misfit(before: IntrinsicReport, after: IntrinsicReport) -> dict:
    """Raw misfit to the inputs, before and after: plan area off the footprint (m2) and the
    height error beyond the tolerance (m)."""
    def read(r):
        p, h = r.data.get("q_fitP") or {}, r.data.get("q_fitH") or {}
        out = {}
        if "uncovered_m2" in p:
            out["plan area off the footprint"] = p["uncovered_m2"] + p["outside_m2"]
        if "excess_mean_m" in h:
            out["height error"] = h["excess_mean_m"]
        return out
    a, b = read(before), read(after)
    return {k: (a[k], b[k]) for k in a if k in b}


def _change_text(before: IntrinsicReport | None, after: IntrinsicReport) -> str:
    if before is None:
        return f"index {after.index:.3f}"
    moved = [f"{k} {before.subscores.get(k, float('nan')):.2f} -> {v:.2f}" for k, v in after.subscores.items()
             if abs(v - before.subscores.get(k, v)) >= 0.005 or k not in before.subscores]
    moved += [f"{name} {was:.2f} -> {now:.2f} {'m2' if 'area' in name else 'm'}"
              for name, (was, now) in _misfit(before, after).items() if abs(now - was) >= 0.01]
    return f"index {before.index:.3f} -> {after.index:.3f}" + (f" ({', '.join(moved)})" if moved else " (nothing moved)")
