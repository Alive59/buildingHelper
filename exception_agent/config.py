"""Fixed settings. Frozen so nothing downstream of the LLM can change them."""
from dataclasses import dataclass


NO_FACE_LIMIT = 10 ** 9   # max_faces value that stands for "no limit"


@dataclass(frozen=True)
class GateThresholds:
    # 256 is the generative model's sequence length. Meshes of the plane-fitting pipeline have
    # 224 to 848 faces on the Taito cases; NO_FACE_LIMIT (--max-faces 0) switches the limit off.
    max_faces: int = 256
    brice_min: float = 0.5  # placeholder: replace with the pipeline's BRICE threshold
    # BMQI defines no pass mark. Its samples put good models at 0.97+ and models with one
    # planted defect at 0.08-0.74, so 0.8 sits between them. A guess: tune on real cases.
    bmqi_min: float = 0.8
    # Pass mark of each GT-free sub-score in the repair loop (intrinsic.py). Same guess as bmqi_min.
    intrinsic_min: float = 0.8


@dataclass(frozen=True)
class Budget:
    max_steps: int = 5
    max_minutes: float = 10.0


@dataclass(frozen=True)
class RepairBudget:
    """The repair loop spends one step per region (a hole, a plane, a wall), so it needs more."""
    max_steps: int = 20
    max_minutes: float = 15.0
    max_tries_per_region: int = 2   # tries that were rejected or rolled back before a region is set aside
    max_rebuilds: int = 2
    # An edit that turns level roof pitched or pitched roof level on more than `roof_type_share` of the roof:
    # "evidence": kept only if the height error over that part at least halves (`roof_type_evidence`);
    # "keep": always undone; "free": the scores alone decide.
    roof_type: str = "evidence"
    roof_type_share: float = 0.02
    roof_type_evidence: float = 0.5
    # The surfaces regime (valid.py; needs the building's DSM grid): "auto" = "follow-dsm" for a measured or
    # ground-truth DSM and "keep-type" for a predicted one; "off" = the loop never raises it.
    surfaces: str = "auto"
    # What the loop refines after the failing sub-scores, where the building has a DSM grid (LIAO, 2026-12-15):
    # "structure" = underfit faces, then shape consistency (structure.py); "surfaces" = the surfaces regime
    # (valid surfaces in the DSM: build parts the mesh lacks, valid.py); "off" = neither.
    refine: str = "structure"
    # In what order the structure stages go (LIAO, 2026-12-16: "one part one time"): "parts" = prism by prism,
    # largest first, the lines inside a prism first and then its roof kind, before the next prism (lines
    # between prisms after the last); "regimes" = every line first, then the whole roof's shape.
    refine_order: str = "parts"
    # Who decides among the structure stages' candidates (LIAO, 2026-12-17): "off" = the thresholds in
    # structure.py decide what is offered; "evidence" = wide candidate nets, every candidate listed with its
    # measurements, the LLM picks, and only the hard checks (solid, roof, pass marks, one DSM fit cap) undo.
    refine_agent: str = "off"
    # In evidence mode, "loose" also gives the LLM the old thresholds as rough guidance; "none" = measurements only.
    refine_guidance: str = "none"
    # How a prism's roof kind is chosen (LIAO, 2026-12-18): "list" = the closest kinds after the tier rules, the
    # LLM picks one; "best" = every kind the outline and face count allow, fitted, the lowest BIC offered alone.
    prism_pick: str = "list"
    # What keeps an edit (LIAO, 2026-12-20: the GT-free index as both the signal and the gate is circular):
    # "scores" = the rules as they were (DSM distance thresholds for the structure actions, a risen sub-score or
    # index for the others); "evidence" = the GT-free scores only find defects and act as hard checks (solid,
    # pass marks, roof), and an edit is kept only on evidence from the inputs: the fit to the DSM improves, or
    # the LLM, shown the roof image with the mesh before and after, finds the mesh after closer to the image.
    keep_by: str = "scores"
    # With keep_by "evidence", when the roof image is asked: "tie" = only where the DSM does not decide;
    # "always" = on every edit, and an edit the image speaks against is undone even where the DSM fit improved.
    picture_check: str = "tie"
    # The roof type rule (`roof_type`) on the structure actions too (move_line, split_surface, fit_prism,
    # clean_noise), which were free of it: on case07 a line move re-planed a level terrace as an 18 deg face,
    # the DSM distance fell (the DSM shows a step as a ramp) and the hidden score lost 0.13.
    roof_type_structure: bool = False
    # The terraced reading (terraces.py; LIAO 2026-12-20, case07): after noise, faces that the DSM shows as level
    # treads with a sloped strip on the downhill edge are offered one re-cut along the building's directions.
    terraces: bool = False


@dataclass(frozen=True)
class Limits:
    history_chars: int = 1500  # cap on the history digest given to the LLM
    max_parts: int = 8
    max_height_m: float = 500.0
