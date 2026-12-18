"""GT-free sub-scores of every mesh in a queue, beside the hidden gate's verdict. No LLM.

    python -m exception_agent.calibrate <queue_dir> [--dsm-tolerance 1.0]

For each case it scores the pipeline mesh and, when the queue has one, the GT mesh with the
sub-scores the repair loop steers by (intrinsic.py), and prints the regime the loop would
open first. The GT mesh is the yardstick for the two fit measures: a GT mesh that fails
q_fitH or q_fitP means the input (DSM, footprint) and the reference disagree, or the
tolerance is too tight. The last columns give BMQI against the GT for the pipeline mesh, to
see how far the GT-free index is from the hidden one. Writes nothing.
"""
import argparse
import json
from pathlib import Path

from .analyze import md_table
from .bmqi_score import ref_path
from .config import GateThresholds, NO_FACE_LIMIT
from dataclasses import replace

import numpy as np

from .builder import build
from .fit import FitParams, building_height, dsm_residuals, fit_height, prefit_dsm, vertical_offset
from .gate import make_gate
from .intrinsic import IntrinsicScorer
from .mesh import Mesh
from .repair_loop import RepairHarness

COLS = ["case", "mesh", "faces", "index", "q_topo", "q_topoR", "q_fitP", "q_fitH", "q_semantic", "q_reg",
        "first_regime", "dsm_mean_m", "dsm_rmse_m", "uncovered_m2", "outside_m2", "gate_bmqi", "gate"]


TOLERANCES = (0.0, 0.5, 1.0)
OFFSET_COLS = (["case", "mesh", "offset_m", "rmse_raw_m", "rmse_fit_m"]
               + [f"qH_{n}@{t:g}" for n in ("raw", "fit") for t in TOLERANCES])


SHAPE_COLS = ["case", "mesh", "height_m", "relief_m", "offset_m", "rmse_m", "mean_abs_m", "median_abs_m", "p80_abs_m",
              "p95_abs_m", "share_over_1m", "share_over_2m", "flat_box_m", "share_of_flat_box", "q_fitH"]


def flat_box(b: dict) -> Mesh | None:
    """The footprint extruded to the median DSM height: what a flat rebuild gives. A yardstick
    for how well a height measure tells a roof shape from a box."""
    z = np.asarray([s[2] for s in b.get("dsm_samples") or []], dtype=float)
    if not len(z):
        return None
    try:
        return build({"parts": [{"name": "box", "footprint": None, "eave_height": max(float(np.median(z)) - b["ground_z"], 1.0),
                                 "roof": {"type": "flat", "rise": 0.0, "ridge_axis": None, "upslope_azimuth_deg": None}}]},
                     b["footprint"], b["ground_z"])
    except Exception:
        return None


def shape_rows(queue: Path, fit: FitParams) -> list[dict]:
    """Height error of the pipeline mesh, the GT mesh and a flat box, after each one's own
    vertical offset is removed: the numbers a roof-shape measure can be built from."""
    rows = []
    for path in sorted(queue.glob("*.json")):
        b = json.loads(path.read_text())
        b["_queue_dir"] = str(queue)
        gt = ref_path(b)
        for label, mesh in (("pipeline", RepairHarness._pipeline_mesh(b)), ("GT", Mesh.read_obj(gt) if gt else None),
                            ("flat box", flat_box(b))):
            if mesh is None:
                continue
            fitted, _ = prefit_dsm(mesh, b, replace(fit, dsm_offset="fit"))
            res = dsm_residuals(mesh, fitted)
            if res is None or not res["covered"].any():
                continue
            d, z = np.abs(res["diff"][res["covered"]]), res["dsm"][res["covered"]]
            q, hd = fit_height(mesh, fitted, fit)
            rows.append({"case": b["id"], "mesh": label, "height_m": round(building_height(fitted), 1),
                         "relief_m": round(float(np.percentile(z, 95) - np.percentile(z, 5)), 2),
                         "offset_m": fitted.get("dsm_offset_m"), "rmse_m": round(float(np.sqrt((d ** 2).mean())), 2),
                         "mean_abs_m": round(float(d.mean()), 2), "median_abs_m": round(float(np.median(d)), 2),
                         "p80_abs_m": round(float(np.percentile(d, 80)), 2), "p95_abs_m": round(float(np.percentile(d, 95)), 2),
                         "share_over_1m": round(float((d > 1.0).mean()), 3), "share_over_2m": round(float((d > 2.0).mean()), 3),
                         "flat_box_m": hd.get("flat_box_m"), "share_of_flat_box": hd.get("share_of_flat_box"),
                         "q_fitH": None if q is None else round(q, 3)})
    return rows


VALID_COLS = ["case", "mesh", "q_valid", "surfaces", "valid", "plane_off", "not_one_plane", "too_small",
              "valid_area_share", "parts_follow", "replanes_follow", "parts_keep_type", "replanes_keep_type"]


def valid_rows(queue: Path, fit: FitParams) -> list[dict]:
    """Valid surfaces in the DSM (valid.py) for the pipeline mesh and the GT mesh, each after its
    own vertical offset, and what the surfaces regime would offer on the pipeline mesh in each
    mode. Cases without a DSM grid are left out."""
    from . import valid as V
    from .roofmap import RoofMap, RoofMapError
    from .surfaces import build_model
    rows = []
    for path in sorted(queue.glob("*.json")):
        b = json.loads(path.read_text())
        b["_queue_dir"] = str(queue)
        if not b.get("dsm_grid"):
            continue
        gt = ref_path(b)
        for label, mesh in (("pipeline", RepairHarness._pipeline_mesh(b)), ("GT", Mesh.read_obj(gt) if gt else None)):
            if mesh is None:
                continue
            fitted, _ = prefit_dsm(mesh, b, replace(fit, dsm_offset="fit"))
            row = {"case": b["id"], "mesh": label}
            try:
                frame = V.frame_of(fitted)
                rm = RoofMap.from_model(build_model(mesh, b["ground_z"]))
                row.update(V.Val.of(frame, rm).summary())
                if label == "pipeline":
                    for mode, tag in (("follow-dsm", "follow"), ("keep-type", "keep_type")):
                        props = V.assess(rm, frame, mode).proposals
                        row[f"parts_{tag}"] = sum(1 for q in props if q.kind == "part")
                        row[f"replanes_{tag}"] = sum(1 for q in props if q.kind == "replane")
            except (V.ValidError, RoofMapError) as e:
                row["error"] = str(e)
            rows.append(row)
    return rows


def rows_for(queue: Path, scorer: IntrinsicScorer, gate) -> list[dict]:
    rows = []
    for path in sorted(queue.glob("*.json")):
        b = json.loads(path.read_text())
        b["_queue_dir"] = str(queue)
        meshes = [("pipeline", RepairHarness._pipeline_mesh(b))]
        gt = ref_path(b)
        if gt:
            meshes.append(("GT", Mesh.read_obj(gt)))
        for label, mesh in meshes:
            if mesh is None:
                continue
            raw = b
            b_fit, _ = prefit_dsm(mesh, raw, scorer.fit)
            r = scorer(mesh, b_fit)
            h, p = r.data.get("q_fitH") or {}, r.data.get("q_fitP") or {}
            row = {"case": b["id"], "mesh": label, "faces": r.faces, "index": round(r.index, 3),
                   **{k: r.subscores.get(k) for k in COLS[4:10]},
                   "first_regime": (r.regime_order() or ["-"])[0], "dsm_mean_m": h.get("mean_m"),
                   "dsm_rmse_m": h.get("rmse_m"), "uncovered_m2": p.get("uncovered_m2"), "outside_m2": p.get("outside_m2")}
            if label == "pipeline" and gate is not None:
                report = gate.evaluate(mesh, raw)
                score = next((c.value for c in report.checks if c.name == gate.score_name), None)
                row.update(gate_bmqi=score, gate="pass" if report.passed else "fail")
            off, info = vertical_offset(mesh, raw, scorer.fit)
            row.update(offset_m=info.get("offset_m"), rmse_raw_m=info.get("rmse_before_m"),
                       rmse_fit_m=info.get("rmse_after_m"))
            for name, bb in (("raw", raw), ("fit", prefit_dsm(mesh, raw, replace(scorer.fit, dsm_offset="fit"))[0])):
                for tol in TOLERANCES:
                    q, _ = fit_height(mesh, bb, replace(scorer.fit, dsm_tolerance_m=tol))
                    row[f"qH_{name}@{tol:g}"] = None if q is None else round(q, 3)
            rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="exception_agent.calibrate", description=__doc__.splitlines()[0])
    p.add_argument("queue", type=Path)
    p.add_argument("--dsm-tolerance", type=float, default=FitParams().dsm_tolerance_m)
    p.add_argument("--dsm-offset", choices=["fit", "none"], default=FitParams().dsm_offset,
                   help="fit: remove one vertical offset per mesh before q_fitH (default)")
    p.add_argument("--max-faces", type=int, help="face limit of the gate and of q_faces (default 256); 0 = no limit")
    p.add_argument("--pass-mark", type=float, help="pass mark of the GT-free sub-scores (default 0.8)")
    p.add_argument("--no-gate", action="store_true", help="skip BMQI against the GT")
    p.add_argument("--json", type=Path, help="also write the rows as JSON")
    from . import valid as V
    V.add_arguments(p)
    a = p.parse_args(argv)
    settings = V.configure_from(a)
    gate = make_gate("bmqi", max_faces=a.max_faces, intrinsic_min=a.pass_mark) if not a.no_gate else None
    th = gate.thresholds if gate else GateThresholds()
    if gate is None and a.max_faces is not None:
        th = replace(th, max_faces=a.max_faces if a.max_faces > 0 else NO_FACE_LIMIT)
    if gate is None and a.pass_mark is not None:
        th = replace(th, intrinsic_min=a.pass_mark)
    scorer = IntrinsicScorer(th, FitParams(dsm_tolerance_m=a.dsm_tolerance, dsm_offset=a.dsm_offset))
    rows = rows_for(a.queue, scorer, gate)
    print(f"sub-score mode: {scorer.mode}; DSM tolerance {a.dsm_tolerance:g} m; DSM offset {a.dsm_offset}; pass mark {th.intrinsic_min:g}\n")
    print(md_table(rows, COLS, 40))
    print("\nVertical offset pre-fit: offset_m = median(mesh top - DSM); RMSE before and after removing it; "
          "q_fitH without (raw) and with (fit) the pre-fit at tolerance 0, 0.5 and 1.0 m. Each mesh gets its own offset here.\n")
    print(md_table(rows, OFFSET_COLS, 40))
    shape = shape_rows(a.queue, scorer.fit)
    print(f"\nRoof shape: |mesh top - DSM| after each mesh's own offset is removed, for the pipeline mesh, the GT mesh and "
          f"a flat box at the median DSM height. relief_m = DSM 95th minus 5th percentile under the mesh; flat_box_m = mean error of a flat roof at the median DSM height over the same samples; share_of_flat_box = mean error / flat_box_m (q_fitH passes at {scorer.fit.flat_share_pass:g} or less).\n")
    print(md_table(shape, SHAPE_COLS, 40))
    valid = valid_rows(a.queue, scorer.fit)
    if valid:
        print("\nValid surfaces in the DSM (each mesh after its own vertical offset): q_valid = share of 0.25 m DSM cells "
              "within 0.15 m of the mesh roof; a surface is valid when 80 % of its inner DSM cells lie within 0.15 m of "
              "its plane; plane_off = the DSM under it is one plane the mesh plane misses; not_one_plane = a part of it "
              "is another surface. parts / replanes = regions the surfaces regime would offer on the pipeline mesh, "
              "following the DSM and keeping the roof type.\n")
        print(md_table(valid, VALID_COLS + (["error"] if any("error" in r for r in valid) else []), 60))
        print("\nSurfaces settings: " + ", ".join(f"{k} {v}" for k, v in settings.items()))
    if a.json:
        a.json.write_text(json.dumps({"scores": rows, "shape": shape, "valid": valid}, indent=1))


if __name__ == "__main__":
    main()
