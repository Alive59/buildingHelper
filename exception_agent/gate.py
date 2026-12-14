"""Quality gate interface, a stand-in implementation, and the LLM-facing formatter.

The real gate lives in the bulk pipeline and must be reused unchanged: wrap it in
a class with the same `evaluate` signature that returns Check records, and the
formatter and harness work as they are. The gate checks topology and one
similarity score (BRICE); there is no geometric check against ground truth.
StandInGate's topology checks are real; its similarity score is a placeholder.
"""
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Callable, Protocol

from .config import GateThresholds, NO_FACE_LIMIT
from .diagnostics import stub_similarity
from .mesh import Mesh


@dataclass
class Check:
    name: str
    passed: bool
    value: float | None = None
    threshold: float | None = None
    data: dict = field(default_factory=dict)


@dataclass
class GateReport:
    passed: bool
    checks: list[Check]

    @property
    def failed(self) -> list[Check]:
        return [c for c in self.checks if not c.passed]

    def to_dict(self) -> dict:
        return {"passed": self.passed, "checks": [asdict(c) for c in self.checks]}


class Gate(Protocol):
    thresholds: GateThresholds

    def evaluate(self, mesh: Mesh, building: dict) -> GateReport: ...


class StandInGate:
    """similarity returns a score, None (not evaluated) or (score, data); data is kept on the
    check (e.g. BMQI sub-scores). score_name names the check: "brice" or "bmqi"."""

    def __init__(self, thresholds: GateThresholds = GateThresholds(),
                 similarity: Callable[[Mesh, dict], float | None | tuple] = stub_similarity,
                 score_name: str = "brice"):
        self.thresholds, self.similarity, self.score_name = thresholds, similarity, score_name

    @property
    def score_min(self) -> float:
        return getattr(self.thresholds, f"{self.score_name}_min")

    def evaluate(self, mesh: Mesh, building: dict) -> GateReport:
        th = self.thresholds
        checks = [Check("faces", len(mesh.faces) <= th.max_faces, len(mesh.faces), th.max_faces)]
        checks += self._topology(mesh)
        score, data = self.similarity(mesh, building), {}
        if isinstance(score, tuple):
            score, data = score
        # An unevaluated score fails: nothing is accepted on topology alone.
        checks.append(Check(self.score_name, score is not None and score >= self.score_min,
                            score, self.score_min, data))
        return GateReport(all(c.passed for c in checks), checks)

    @staticmethod
    def _topology(mesh: Mesh) -> list[Check]:
        undirected, directed = defaultdict(list), defaultdict(int)
        degenerate = []
        for fi, (a, b, c) in enumerate(mesh.faces):
            if len({a, b, c}) < 3:
                degenerate.append(fi)
                continue
            for u, v in ((a, b), (b, c), (c, a)):
                undirected[(min(u, v), max(u, v))].append(fi)
                directed[(u, v)] += 1
        open_faces = sorted({f for fs in undirected.values() if len(fs) == 1 for f in fs})
        n_open = sum(1 for fs in undirected.values() if len(fs) == 1)
        over = [fs for fs in undirected.values() if len(fs) > 2]
        flipped = sum(1 for n in directed.values() if n > 1)
        bad = sorted({f for fs in over for f in fs} | set(degenerate))
        return [
            Check("watertight", n_open == 0, n_open, 0, {"faces": open_faces[:6]}),
            Check("manifold", not over and not degenerate and flipped == 0,
                  len(over) + len(degenerate) + flipped, 0,
                  {"non_manifold_edges": len(over), "degenerate_faces": len(degenerate),
                   "inconsistent_edges": flipped, "faces": bad[:6]}),
        ]


def structure_defects(mesh: Mesh) -> dict:
    """What the watertight and manifold checks count, without a reference mesh: open edges,
    edges with more than two faces, faces with a repeated corner, edges that two faces run
    the same way. All zero on a mesh those two checks take."""
    tight, manifold = StandInGate._topology(mesh)
    return {"open_edges": tight.value, "non_manifold_edges": manifold.data["non_manifold_edges"],
            "degenerate_faces": manifold.data["degenerate_faces"],
            "inconsistent_edges": manifold.data["inconsistent_edges"]}


# --- Milestone 1: gate report -> short failure reasons for the LLM ---------------

def _faces(c: Check) -> str:
    faces = c.data.get("faces") or []
    return f" (e.g. faces {', '.join(map(str, faces))})" if faces else ""


def _manifold_reason(c: Check) -> str:
    bits = [f"{c.data[k]} {label}" for k, label in (
        ("non_manifold_edges", "non-manifold edges"),
        ("degenerate_faces", "degenerate faces"),
        ("inconsistent_edges", "edges with inconsistent face orientation")) if c.data.get(k)]
    return f"not manifold: {', '.join(bits) or 'failed'}{_faces(c)}"


_REASONS = {
    "faces": lambda c: f"{c.value:.0f} faces > {c.threshold:.0f}",
    "watertight": lambda c: f"not watertight: {c.value:.0f} open boundary edges{_faces(c)}",
    "manifold": _manifold_reason,
    "brice": lambda c: ("BRICE could not be evaluated" if c.value is None
                        else f"BRICE {c.value:.2f} < {c.threshold:.2f} (similarity too low)"),
    "bmqi": lambda c: _bmqi_reason(c),
}


def _bmqi_reason(c: Check) -> str:
    if c.value is None:
        return "BMQI could not be evaluated"
    subs = c.data.get("subscores") or {}
    low = sorted((v, k) for k, v in subs.items() if v < c.threshold)[:3]
    lows = ", ".join(f"{k} {v:.2f}" for v, k in low)
    return f"BMQI {c.value:.2f} < {c.threshold:.2f}" + (f" (lowest: {lows})" if lows else "")


def failure_reasons(report: GateReport) -> list[str]:
    """One short, specific line per failed check."""
    out = []
    for c in report.failed:
        fmt = _REASONS.get(c.name)
        out.append(fmt(c) if fmt else f"{c.name} failed: {c.value} vs threshold {c.threshold}")
    return out


SCORE_TEXT = {
    "brice": "BRICE similarity score (against the roof image) >= {:g}",
    "bmqi": ("BMQI index >= {:g}: the soft minimum of sub-scores in [0, 1] against a hidden "
             "reference model (q_position footprint placement, q_cubic volume, q_typeR roof type "
             "and pitch, q_geoR roof heights, q_topo / q_topoR closed solid and roof topology, "
             "q_semantic wall lean, q_reg degenerate or sliver faces); the lowest sub-score decides"),
}


def _passing_score(c: Check) -> str | None:
    if c.name not in ("brice", "bmqi") or not c.passed or c.value is None:
        return None
    line = f"{c.name.upper()} {c.value:.2f} >= {c.threshold:.2f} (passes"
    subs = (c.data or {}).get("subscores") or {}
    if subs:
        low = sorted((v, k) for k, v in subs.items())[:2]
        line += "; lowest sub-scores: " + ", ".join(f"{k} {v:.2f}" for v, k in low)
    return line + ")"


def report_lines(report: GateReport) -> list[str]:
    """Failure reasons, plus the similarity score when it passes: a mesh that fails only on
    topology but scores well has the right shape, and the LLM needs to know that."""
    return failure_reasons(report) + [line for c in report.checks if (line := _passing_score(c))]


def pass_conditions(th: GateThresholds, score_name: str = "brice") -> list[str]:
    return ["watertight (no open boundary edges)", "manifold (every edge shared by exactly 2 faces)",
            *([f"at most {th.max_faces} triangle faces"] if th.max_faces < NO_FACE_LIMIT else []),
            SCORE_TEXT[score_name].format(getattr(th, f"{score_name}_min"))]


SCORERS = ("stub", "bmqi", "bmqi-noref")


def make_gate(scorer: str = "stub", score_min: float | None = None, max_faces: int | None = None,
              intrinsic_min: float | None = None) -> StandInGate:
    """stub: placeholder height score ("brice" check); bmqi: BMQI LoD2 against the hidden GT
    mesh; bmqi-noref: BMQI LoD2 without a reference. score_min overrides the threshold."""
    from dataclasses import replace
    if scorer == "stub":
        name, sim = "brice", stub_similarity
    elif scorer in ("bmqi", "bmqi-noref"):
        from .bmqi_score import BMQIScore
        name, sim = "bmqi", BMQIScore(referenced=scorer == "bmqi")
    else:
        raise ValueError(f"scorer must be one of {SCORERS}, got {scorer!r}")
    th = GateThresholds()
    if score_min is not None:
        th = replace(th, **{f"{name}_min": score_min})
    if max_faces is not None:
        th = replace(th, max_faces=max_faces if max_faces > 0 else NO_FACE_LIMIT)     # 0: no limit
    if intrinsic_min is not None:
        if not 0.0 < intrinsic_min <= 1.0:
            raise ValueError(f"the GT-free pass mark must be above 0 and at most 1, got {intrinsic_min}")
        th = replace(th, intrinsic_min=intrinsic_min)
    return StandInGate(th, sim, name)
