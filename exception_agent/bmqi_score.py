"""BMQI as the gate's similarity score (mesh only; no BRICE, no image).

    StandInGate(similarity=BMQIScore(), score_name="bmqi")

With a reference (`_gt_mesh` in the queue entry, written by import_cases from
gt_lod2.obj) it runs `bmqi.BMQILoD2`; without one, or with `referenced=False`,
`bmqi.BMQILoD2NoRef`. Both meshes are in the queue's local frame, z up, metres.
The reference is hidden from the LLM: only the score and its sub-scores reach it.

Needs the `bmqi` package (https://github.com/Alive59/BMQI, mesh-only install):
    pip install "bmqi @ git+https://github.com/Alive59/BMQI.git"
"""
from functools import lru_cache
from pathlib import Path

from .mesh import Mesh


def _bmqi():
    try:
        import bmqi
        import trimesh
    except ImportError as e:
        raise ImportError('the BMQI scorer needs the bmqi package: '
                          'pip install "bmqi @ git+https://github.com/Alive59/BMQI.git"') from e
    return bmqi, trimesh


def _trimesh(mesh: Mesh):
    _, trimesh = _bmqi()
    return trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces, process=False)


@lru_cache(maxsize=64)
def _load_ref(path: str):
    return _trimesh(Mesh.read_obj(Path(path)))


def ref_path(building: dict) -> Path | None:
    ref = building.get("_gt_mesh")
    if not ref:
        return None
    path = Path(building.get("_queue_dir", ".")) / ref
    return path if path.is_file() else None


class BMQIScore:
    """Callable (mesh, building) -> (index, data); data holds the sub-scores and the mode."""

    def __init__(self, referenced: bool = True):
        self.referenced = referenced
        _bmqi()  # fail at construction, not mid-run

    def __call__(self, mesh: Mesh, building: dict):
        bmqi, _ = _bmqi()
        if not mesh.faces:
            return 0.0, {"mode": "empty", "subscores": {}, "flags": ["empty mesh"]}
        ref = ref_path(building) if self.referenced else None
        if ref is not None:
            r = bmqi.BMQILoD2().score(_trimesh(mesh), _load_ref(str(ref)), pred_up_axis="z", ref_up_axis="z")
            mode = "referenced"
        else:
            r = bmqi.BMQILoD2NoRef().score(_trimesh(mesh), pred_up_axis="z")
            mode = "noref" if not self.referenced else "noref (no reference mesh)"
        subs = {k: round(float(v), 3) for k, v in r.subscores.items()}
        return round(float(r.bmqi), 3), {"mode": mode, "subscores": subs,
                                         "flags": list(r.flags), "valid": bool(r.valid)}
