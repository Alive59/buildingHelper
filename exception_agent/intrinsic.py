"""GT-free sub-scores of a mesh and the regime each one belongs to.

The repair loop is steered by these alone; nothing here reads the reference mesh.

  topology    q_topo, q_topoR   BMQI's intrinsic closed-solid and roof-topology scores
                                (watertight and manifold live here, not in a separate gate:
                                q_topo is held below 1 while the mesh has an open edge, an
                                edge with more than two faces or two faces wound against
                                each other, which is what the final gate counts)
  position    q_fitP            mesh against the footprint (fit.py)
  geometry    q_fitH            roof against the DSM (fit.py)
  walls       q_semantic        BMQI: wall lean
  regularity  q_reg             BMQI: sliver and degenerate faces
  face budget q_faces           1 at or under the face limit, limit / faces above it

A sub-score fails below the pass mark (GateThresholds.intrinsic_min); q_topo and q_faces fail
below 1, because the final gate takes no open edge and no face over the limit.
The signals are sequential: the lowest failing sub-score names the regime to look in first.
The index is BMQI's soft minimum over all of them; the loop keeps an edit when the index does
not drop.

Without the `bmqi` package the four BMQI sub-scores are replaced by one built-in stand-in,
q_topo = share of edge length used by exactly two faces, so the loop and its tests run; the
mode is recorded and real runs need bmqi.
"""
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .config import GateThresholds, NO_FACE_LIMIT
from .fit import FitParams, fit_height, fit_position, score_from_defect, soft_min
from .mesh import Mesh

REGIME_OF = {"q_topo": "topology", "q_topoR": "topology", "q_fitP": "position", "q_fitH": "geometry",
             "q_semantic": "walls", "q_reg": "regularity", "q_faces": "face budget"}
EXACT = ("q_topo", "q_faces")   # sub-scores that pass only at exactly 1
MEANING = {
    "q_topo": "closed solid: no open edges, no edge used by more than two faces, faces wound outward",
    "q_topoR": "roof topology seen from above: no inverted, doubled or crossing roof faces",
    "q_fitP": "position: the plan outline of the mesh against the footprint",
    "q_fitH": "geometry: roof heights against the DSM",
    "q_semantic": "walls are vertical",
    "q_reg": "no sliver or degenerate faces",
    "q_faces": "face count within the limit",
}


@dataclass
class IntrinsicReport:
    subscores: dict[str, float]
    index: float
    faces: int
    max_faces: int
    threshold: float
    mode: str                                   # "bmqi" or "builtin"
    data: dict = field(default_factory=dict)    # details of the fit measures, BMQI flags

    def mark(self, name: str) -> float:
        """Pass mark of one sub-score. q_topo and q_faces must be exactly 1: the final gate takes
        no open edge, no edge with more than two faces and no face over the limit, and q_topo is
        1 only for such a surface."""
        return 1.0 if name in EXACT else self.threshold

    def failing(self) -> list[tuple[str, float]]:
        """Sub-scores below their pass mark, lowest first."""
        bad = [(k, v) for k, v in self.subscores.items() if v < self.mark(k)]
        return sorted(bad, key=lambda kv: (kv[1], kv[0]))

    @property
    def passed(self) -> bool:
        return not self.failing()

    def regime_order(self) -> list[str]:
        """Regimes with a failing sub-score, the one with the lowest sub-score first."""
        order = []
        for name, _ in self.failing():
            if REGIME_OF[name] not in order:
                order.append(REGIME_OF[name])
        return order

    def lines(self) -> list[str]:
        out = []
        for name, value in sorted(self.subscores.items(), key=lambda kv: (kv[1], kv[0])):
            state = f"FAILS (needs {self.mark(name):g})" if value < self.mark(name) else "passes"
            extra = (f" ({self.faces} faces, " + (f"limit {self.max_faces})" if self.max_faces < NO_FACE_LIMIT else "no limit)")
                     if name == "q_faces" else "")
            out.append(f"{name} {value:.2f} {state} [{REGIME_OF[name]}] {MEANING[name]}{extra}")
        return out

    def brief(self) -> str:
        return "index %.3f (%s)" % (self.index, ", ".join(
            f"{k} {v:.2f}" for k, v in sorted(self.subscores.items(), key=lambda kv: (kv[1], kv[0]))))

    def to_dict(self) -> dict:
        return {"index": round(self.index, 4), "subscores": {k: round(v, 4) for k, v in self.subscores.items()},
                "faces": self.faces, "max_faces": self.max_faces, "threshold": self.threshold,
                "mode": self.mode, "failing": [k for k, _ in self.failing()], "data": self.data}


def _builtin_topo(mesh: Mesh) -> float:
    V = np.asarray(mesh.vertices, dtype=float)
    count = defaultdict(int)
    for a, b, c in mesh.faces:
        if len({a, b, c}) == 3:
            for u, v in ((a, b), (b, c), (c, a)):
                count[(min(u, v), max(u, v))] += 1
    if not count:
        return 0.0
    length = {e: float(np.linalg.norm(V[e[0]] - V[e[1]])) for e in count}
    total = sum(length.values())
    bad = sum(length[e] for e, n in count.items() if n != 2)
    return score_from_defect(bad / total) if total > 0 else 0.0


class IntrinsicScorer:
    """Callable (mesh, building) -> IntrinsicReport. `use_bmqi=None` uses bmqi when installed."""

    def __init__(self, thresholds: GateThresholds = GateThresholds(), fit: FitParams = FitParams(),
                 use_bmqi: bool | None = None):
        self.thresholds, self.fit = thresholds, fit
        self._noref = None
        if use_bmqi is not False:
            try:
                from .bmqi_score import BMQIScore
                self._noref = BMQIScore(referenced=False)
            except ImportError:
                if use_bmqi:
                    raise
        self.mode = "bmqi" if self._noref else "builtin"

    def __call__(self, mesh: Mesh, building: dict) -> IntrinsicReport:
        th = self.thresholds
        subs: dict[str, float] = {}
        data: dict = {}
        if not mesh.faces:
            subs = {"q_topo": 0.0}
        elif self._noref:
            _, bmqi = self._noref(mesh, building)
            subs.update(bmqi.get("subscores") or {"q_topo": 0.0})
            if bmqi.get("flags"):
                data["bmqi_flags"] = bmqi["flags"]
        else:
            subs["q_topo"] = _builtin_topo(mesh)
        if mesh.faces:
            try:
                subs["q_fitP"], data["q_fitP"] = fit_position(mesh, building, self.fit)
            except ImportError as e:               # no shapely: position is not measured
                data["q_fitP"] = {"reason": str(e)}
            except Exception as e:                 # an outline the overlay cannot handle scores 0, flagged
                subs["q_fitP"], data["q_fitP"] = 0.0, {"error": f"{type(e).__name__}: {e}"}
            height, data["q_fitH"] = fit_height(mesh, building, self.fit)
            if height is not None:
                subs["q_fitH"] = height
        n = len(mesh.faces)
        if n:
            # The final gate takes no open edge, no edge with more than two faces and no two
            # faces wound against each other. BMQI's q_topo can stay at 1 with a few of those,
            # so q_topo is held below 1 while any is left: the loop must not stop on such a mesh.
            from .gate import structure_defects
            counts = structure_defects(mesh)
            data["q_topo"] = counts
            if sum(counts.values()):
                subs["q_topo"] = min(subs.get("q_topo", 1.0), 0.9999)     # never exactly 1; BMQI's value otherwise
        if n and building.get("surfaces_mode"):
            # Valid surfaces in the DSM (valid.py): reported, not a sub-score. q_valid rises a little for
            # a plane that averages two real surfaces, so the surfaces regime judges per surface.
            from .valid import summary_of
            data["valid"] = summary_of(mesh, building)
        subs["q_faces"] = 1.0 if n <= th.max_faces else th.max_faces / n
        subs = {k: round(float(v), 4) for k, v in subs.items()}
        return IntrinsicReport(subs, soft_min(subs.values()), n, th.max_faces, th.intrinsic_min, self.mode, data)
