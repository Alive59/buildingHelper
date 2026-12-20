"""The LLM's answer in the repair loop: one local fix on the region in front of it, a dismissal,
a full rebuild (last resort) or give_up.

As in actions.py, permissions are structural: the schema has no field for another building,
a threshold or a file, and every id the answer names must belong to the region it was shown.
"""
import json

import jsonschema

from .actions import RejectedOutput
from .builder import GEOMETRY_SCHEMA
from .local_fix import LOCAL_ACTIONS
from .localize import Region
from .roofkinds import KINDS as _KINDS

_ROOF_KINDS = [k.name for k in _KINDS]

FOOTPRINT_ACTIONS = ("clip_to_footprint", "extend_to_footprint")     # footprint_fix.py: act on the region's area
SURFACE_ACTIONS = ("build_part", "replane_surface")                   # valid.py + roofmap.py: what the DSM proposes
STRUCTURE_ACTIONS = ("split_surface", "fit_prism", "move_line", "clean_noise", "fit_terraces")                    # structure.py + roofmap.py: underfit, shape
OTHER_ACTIONS = ("dismiss", "rebuild_full", "give_up")
REPAIR_ACTIONS = LOCAL_ACTIONS + FOOTPRINT_ACTIONS + SURFACE_ACTIONS + STRUCTURE_ACTIONS + OTHER_ACTIONS

_NUM = {"type": ["number", "null"]}
PARAMS_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["by", "surface", "surfaces", "faces", "also", "pitch_deg", "azimuth_deg", "height_m", "z_m",
                 "footprint_edge", "tolerance_m", "bounds"],
    "properties": {
        "by": {"enum": ["patch", "stitch", "extend", "level", "plane", "box", *_ROOF_KINDS, None],
               "description": "close_hole: how; build_part and replane_surface: which of the planes on offer; "
                              "fit_prism: the prism"},
        "surface": {"type": ["string", "null"], "description": "close_hole by extend: the bordering surface"},
        "surfaces": {"type": ["array", "null"], "items": {"type": "string"}, "description": "merge_surfaces, fit_prism"},
        "faces": {"type": ["array", "null"], "items": {"type": "integer"}, "description": "remove_faces; clean_noise: the numbers of the pieces"},
        "also": {"type": ["array", "null"], "items": {"type": "string"},
                 "description": "close_hole: other holes of the same kind to close the same way"},
        "pitch_deg": _NUM, "azimuth_deg": _NUM, "height_m": _NUM, "z_m": _NUM,
        "footprint_edge": {"type": ["integer", "null"]},
        "tolerance_m": _NUM,
        "bounds": {"type": ["array", "null"], "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
    },
}

REPAIR_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["action", "reason", "target", "params", "geometry", "diagnosis"],
    "properties": {
        "action": {"enum": list(REPAIR_ACTIONS)},
        "reason": {"type": "string", "description": "why this action, citing the region's measurements"},
        "target": {"type": ["string", "null"], "description": "an id from the region (surface, edge, hole, component)"},
        "params": {"anyOf": [PARAMS_SCHEMA, {"type": "null"}]},
        "geometry": {"anyOf": [GEOMETRY_SCHEMA, {"type": "null"}], "description": "rebuild_full only"},
        "diagnosis": {"type": ["string", "null"], "description": "required for dismiss and give_up"},
    },
}

ACTION_HELP = {
    "close_hole": ('`target`: the hole id. `params.by`: "patch" puts new faces across the loop and moves no vertex; '
                   '"stitch" merges loop vertices closer than `params.tolerance_m` (up to 1 m), for a crack; '
                   '"extend" moves the loop vertices onto the plane of `params.surface` (a bordering surface) and then '
                   "patches. `params.also`: other holes of the same kind, listed in the region, to close the same way now."),
    "refit_plane": ("`target`: a roof surface. Its plane becomes the least-squares plane through the DSM samples under it; "
                    "`params.bounds` [xmin, ymin, xmax, ymax] limits the samples. Neighbouring surfaces stay attached."),
    "set_plane": ("`target`: a roof surface. `params.pitch_deg` (0 to 80), `params.azimuth_deg` (the direction it rises "
                  "toward, clockwise from north) and `params.height_m` (height above ground at the surface centre); "
                  "null keeps the current value."),
    "set_edge_height": ("`target`: an edge id (ridge, hip, valley, eave or step_base). `params.z_m`: its new height above "
                        "ground. The edge becomes level and the roof surfaces on it are re-fitted through it."),
    "clip_to_footprint": ("No target. Every vertex of the mesh in this area moves to the nearest point of the footprint "
                          "outline; roof vertices slide on their roof plane, so the roof keeps its slope and ends at "
                          "the outline. Where no vertex stands in the area (an edge cuts across a footprint corner) that "
                          "edge gets a new vertex, which goes to the corner. For an overhang, a wall that stands too "
                          "far out, a mesh that is shifted."),
    "extend_to_footprint": ("No target. The vertices of the mesh outline along this area move out to the footprint "
                            "outline, at the height they have. Where the outline runs straight past a footprint corner "
                            "it gets a new vertex there, which goes out to the corner. For a wall that stands too far "
                            "in. It cannot add a missing wing of the building."),
    "build_part": ("No target. The part outlined in magenta is cut out of the roof surfaces it lies on, along that "
                   "line, and stands on its own plane; walls are made where it meets its neighbours, which keep "
                   'their planes. `params.by`: "level" (a level surface at the height given in the region) or '
                   '"plane" (the sloped plane of the DSM cells), whichever the region offers. With "level", '
                   "`params.height_m` may set another height above ground."),
    "replane_surface": ("`target`: the roof surface. It takes the plane of the DSM cells under it; its outline in "
                        "plan stays, and walls are made where it then stands off its neighbours. `params.by`: "
                        '"level" or "plane", whichever the region offers.'),
    "split_surface": ("No target. The face is changed as the region offers: split along the magenta line, each "
                      "side on its own plane (an underfit face), or its area given to the neighbours named, which then "
                      "meet at one sharp line (a rounded edge). Walls are made where the sides stand apart. Kept when "
                      "the mean distance to the DSM over the face falls as offered and the solid stays closed."),
    "move_line": ("No target. The ridge or step moves to where the DSM has it, as the region offers (the second "
                  "magenta line). Kept when the mean distance to the DSM near the line falls as offered and the solid "
                  "stays closed."),
    "clean_noise": ("No target. The tiny face, sliver or spike goes to the neighbours the region names, on their "
                    "planes, as offered. Kept while the mean distance to the DSM around it gets at most a little "
                    "worse and the solid stays closed. Where the region numbers its pieces, `params.faces` may name the "
                    "ones to clean (null = all)."),
    "fit_prism": ("`params.surfaces`: every roof face that makes one prism, one or many (they must form one connected area). "
                  '`params.by`: one of the roof kinds the region lists for that prism (PLATEAU roof types, by name). '
                  "They are replaced by that kind fitted to the DSM over their area, along the building's directions, "
                  "the faces cut where its planes meet. Kept unless the mean distance to the DSM over that area rises by more than "
                  "the region says, or the solid breaks."),
    "fit_terraces": ("No target. The faces the region names are cut again as the DSM reads there, along the "
                     "building's directions: one level face per tread (faces on one tread become one face) and one "
                     "sloped face per strip, as offered (the magenta lines are the new borders). Walls are made "
                     "where treads stand apart."),
    "snap_wall": "`target`: a wall. `params.footprint_edge`: index k of the footprint edge whose line the wall moves to.",
    "straighten_wall": "`target`: a wall. Its plane becomes vertical through its centre.",
    "merge_surfaces": "`params.surfaces`: two or more neighbouring surfaces of one kind; they become one plane.",
    "remove_part": "`target`: a component id other than C1. Its faces are deleted.",
    "remove_faces": ('`params.faces`: face indices listed in the region. They are deleted. With `params.by`: "patch" '
                     "the loop the removal opens is closed with new faces in the same step; without it the removal "
                     "leaves open edges, which lowers q_topo and is rolled back unless the faces were surplus."),
    "flip_faces": ("`target`: a surface id (reverses its faces that are wound against the rest) or a component id "
                   "(reverses all its faces)."),
    "clean": "No target. Removes faces with no area and faces stored twice; no vertex moves.",
    "dismiss": ("This region is not a defect (a real step in the roof, a courtyard, roof equipment in the DSM). "
                "`diagnosis` says why. The region is logged and not shown again."),
    "rebuild_full": ("`geometry` describes every part of the building. Last resort: its mesh is kept only if it scores "
                     "above both the pipeline mesh and the current mesh."),
    "give_up": "`diagnosis` explains what in the inputs prevents a fix. The loop stops with the current mesh.",
}

_TARGET_ACTIONS = ("close_hole", "refit_plane", "set_plane", "set_edge_height", "snap_wall", "straighten_wall",
                   "remove_part", "flip_faces", "replane_surface")
_validator = jsonschema.Draft202012Validator(REPAIR_SCHEMA)
_EMPTY_PARAMS = {k: None for k in PARAMS_SCHEMA["required"]}


def parse_repair_action(raw: str) -> dict:
    try:
        action = json.loads(raw)
    except json.JSONDecodeError as e:
        raise RejectedOutput(f"output is not valid JSON: {e.msg} at char {e.pos}") from None
    errors = sorted(_validator.iter_errors(action), key=lambda e: list(e.path))
    if errors:
        e = errors[0]
        raise RejectedOutput(f"schema violation at {'/'.join(map(str, e.path)) or '(root)'}: {e.message[:200]}")
    kind = action["action"]
    if kind in ("give_up", "dismiss") and not (action["diagnosis"] or "").strip():
        raise RejectedOutput(f"{kind} requires a non-empty diagnosis")
    if kind == "rebuild_full" and action["geometry"] is None:
        raise RejectedOutput("rebuild_full requires geometry")
    if kind in LOCAL_ACTIONS + FOOTPRINT_ACTIONS + SURFACE_ACTIONS + STRUCTURE_ACTIONS:
        action["params"] = {**_EMPTY_PARAMS, **(action["params"] or {})}
        if kind == "fit_prism" and (not action["params"]["surfaces"]
                                    or action["params"]["by"] not in ("box", *_ROOF_KINDS)):
            raise RejectedOutput("fit_prism requires params.surfaces and params.by, one of " + ", ".join(_ROOF_KINDS))
        if kind in _TARGET_ACTIONS and not action["target"]:
            raise RejectedOutput(f"{kind} requires target")
    return action


def check_in_region(action: dict, region: Region) -> None:
    """Every id the action names must be one the region listed. Raises RejectedOutput."""
    kind, p = action["action"], action["params"]
    if kind not in region.actions:
        raise RejectedOutput(f"{kind} is not an action for this region; its actions are {', '.join(region.actions)}, "
                             "dismiss and give_up")
    listed = ", ".join(region.targets) or "none"
    if kind in _TARGET_ACTIONS and action["target"] not in region.targets:
        raise RejectedOutput(f"target {action['target']!r} is not part of this region; its parts are {listed}")
    if p["surface"] is not None and p["surface"] not in region.targets:
        raise RejectedOutput(f"params.surface {p['surface']!r} is not part of this region; its parts are {listed}")
    stray = [s for s in p["surfaces"] or [] if s not in region.targets]
    if stray:
        raise RejectedOutput(f"params.surfaces names {stray}, not part of this region; its parts are {listed}")
    if kind == "clean_noise":                    # piece numbers, as the region lists them
        offer = (region.data or {}).get("offer")
        n = len(offer.pieces) if offer is not None else 0
        stray = [f for f in p["faces"] or [] if not 1 <= f <= n]
        if stray:
            raise RejectedOutput(f"params.faces names pieces {stray[:10]}; this region lists pieces 1 to {n}")
    stray = [] if kind == "clean_noise" else [f for f in p["faces"] or [] if f not in region.faces]
    if stray:
        raise RejectedOutput(f"params.faces names faces {stray[:10]} outside this region")
    if p["also"]:
        if kind != "close_hole":
            raise RejectedOutput("params.also belongs to close_hole only")
        stray = [h for h in p["also"] if h not in region.similar]
        if stray:
            raise RejectedOutput(f"params.also names {stray}; the other holes of this kind are "
                                 f"{', '.join(region.similar) or 'none'}")


def brief(action: dict) -> str:
    """One short label of what was asked, for the history."""
    kind, p = action["action"], action.get("params") or {}
    if kind in OTHER_ACTIONS:
        return kind
    bits = [str(action["target"])] if action.get("target") else []
    bits += [f"{k}={v}" for k, v in p.items() if v is not None and k != "faces"]
    if p.get("faces"):
        bits.append(f"{len(p['faces'])} faces")
    return f"{kind}({', '.join(bits)})"
