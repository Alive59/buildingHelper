"""Deterministic mesh repair for near-miss meshes (code only, no LLM geometry).

Steps: weld near-duplicate vertices, drop degenerate and duplicate faces, drop
dangling faces, make face orientation consistent, fill boundary loops, orient
outward. Variants are tried in order of how much they change (larger weld
tolerance, then also dropping flap faces that stick into a hole on two open
edges). The variant with the fewest remaining defects is kept; ties go to the one
that invents the fewest fill triangles, then to the one that changes least. Remaining non-manifold edges are left alone:
the gate decides whether the result is acceptable.
"""
import math
from collections import defaultdict

from .mesh import Mesh

WELD_TOLERANCES_M = (1e-4, 0.05, 0.2)


def repair(mesh: Mesh) -> tuple[Mesh, list[str]]:
    """Returns the repaired mesh and short notes on what changed (empty = nothing to do)."""
    best = None
    for drop_flaps in (False, True):
        for tol in WELD_TOLERANCES_M:
            fixed, notes, n_fill = _repair_once(mesh, tol, drop_flaps)
            score = (_defects(fixed.faces), n_fill)
            if best is None or score < best[0]:
                best = (score, fixed, notes)
    return best[1], best[2]


def _edges(faces):
    table = defaultdict(list)
    for fi, (a, b, c) in enumerate(faces):
        for u, v in ((a, b), (b, c), (c, a)):
            table[(min(u, v), max(u, v))].append(fi)
    return table


def _defects(faces) -> int:
    directed = defaultdict(int)
    for a, b, c in faces:
        for e in ((a, b), (b, c), (c, a)):
            directed[e] += 1
    return (sum(1 for fs in _edges(faces).values() if len(fs) != 2)
            + sum(1 for n in directed.values() if n > 1))


def _repair_once(mesh: Mesh, tol: float, drop_flaps: bool) -> tuple[Mesh, list[str], int]:
    notes = []
    verts = list(mesh.vertices)

    # 1. Weld vertices closer than tol (union-find; meshes here have a few hundred vertices).
    parent = list(range(len(verts)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    order = sorted(range(len(verts)), key=lambda i: verts[i])
    for k, i in enumerate(order):
        for j in order[k + 1:]:
            if verts[j][0] - verts[i][0] > tol:
                break
            if math.dist(verts[i], verts[j]) <= tol:
                parent[find(j)] = find(i)
    welded = sum(1 for i in range(len(verts)) if find(i) != i)
    if welded:
        notes.append(f"welded {welded} near-duplicate vertices (within {tol:g} m)")

    # 2. Drop degenerate and duplicate faces.
    faces, seen, dropped = [], set(), 0
    for f in mesh.faces:
        f = tuple(find(i) for i in f)
        key = tuple(sorted(f))
        if len(set(f)) < 3 or key in seen:
            dropped += 1
            continue
        seen.add(key)
        faces.append(f)
    if dropped:
        notes.append(f"removed {dropped} degenerate or duplicate faces")

    # 3. Drop dangling faces: at least one open edge and no edge shared with exactly one other face.
    dangling = 0
    while True:
        table = _edges(faces)
        bad = set()
        for fi, (a, b, c) in enumerate(faces):
            counts = [len(table[(min(u, v), max(u, v))]) for u, v in ((a, b), (b, c), (c, a))]
            if 1 in counts and 2 not in counts:
                bad.add(fi)
        if not bad:
            break
        dangling += len(bad)
        faces = [f for fi, f in enumerate(faces) if fi not in bad]
    if dangling:
        notes.append(f"removed {dangling} dangling faces")
    if drop_flaps:  # one pass only, so an open sheet is not peeled away
        table = _edges(faces)
        keep = [f for f in faces if sum(len(table[(min(u, v), max(u, v))]) == 1
                                        for u, v in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0]))) < 2]
        if len(keep) < len(faces):
            notes.append(f"removed {len(faces) - len(keep)} flap faces with two open edges")
            faces = keep

    # 4. Consistent orientation: flood across edges shared by exactly two faces.
    table = _edges(faces)
    visited, flipped = [False] * len(faces), 0
    for start in range(len(faces)):
        if visited[start]:
            continue
        visited[start] = True
        stack = [start]
        while stack:
            fi = stack.pop()
            a, b, c = faces[fi]
            for u, v in ((a, b), (b, c), (c, a)):
                pair = table[(min(u, v), max(u, v))]
                if len(pair) != 2:
                    continue
                other = pair[0] if pair[1] == fi else pair[1]
                if visited[other]:
                    continue
                oa, ob, oc = faces[other]
                if (u, v) in ((oa, ob), (ob, oc), (oc, oa)):  # same direction = opposite winding
                    faces[other] = (oa, oc, ob)
                    flipped += 1
                visited[other] = True
                stack.append(other)
    if flipped:
        notes.append(f"flipped {flipped} faces to a consistent orientation")

    # 5. Fill boundary loops. A hole runs against the direction of its bordering faces.
    table = _edges(faces)
    nxt = defaultdict(list)
    for a, b, c in faces:
        for u, v in ((a, b), (b, c), (c, a)):
            if len(table[(min(u, v), max(u, v))]) == 1:
                nxt[v].append(u)
    existing = set(table)
    filled, skipped, used, n_fill = [], 0, set(), 0
    for start in list(nxt):
        if start in used:
            continue
        loop, v, ok = [], start, True
        while True:
            if len(nxt[v]) != 1 or v in used:
                ok = False
                break
            used.add(v)
            loop.append(v)
            v = nxt[v][0]
            if v == start:
                break
        if not ok or len(loop) < 3:
            skipped += 1
            continue
        tris = _triangulate_loop(loop, verts, existing)
        faces += tris
        n_fill += len(tris)
        existing |= set(_edges(tris))
        filled.append(len(loop))
    if filled:
        notes.append(f"filled {len(filled)} holes ({', '.join(map(str, sorted(filled)))} edges)")
    if skipped:
        notes.append(f"left {skipped} irregular boundaries open")

    # 6. Outward orientation (positive signed volume), then drop unused vertices.
    volume = sum(_dot(verts[a], _cross(verts[b], verts[c])) for a, b, c in faces)
    if volume < 0:
        faces = [(a, c, b) for a, b, c in faces]
        notes.append("turned all faces outward")
    index = {}
    out = Mesh()
    for f in faces:
        for i in f:
            if i not in index:
                index[i] = len(out.vertices)
                out.vertices.append(verts[i])
        out.faces.append(tuple(index[i] for i in f))
    return out, notes, n_fill


def _triangulate_loop(loop, verts, existing):
    """Ear clipping in the loop's best-fit plane; avoids diagonals that already exist as edges."""
    pts = [verts[i] for i in loop]
    n = [0.0, 0.0, 0.0]  # Newell normal
    for i, p in enumerate(pts):
        q = pts[(i + 1) % len(pts)]
        n[0] += (p[1] - q[1]) * (p[2] + q[2])
        n[1] += (p[2] - q[2]) * (p[0] + q[0])
        n[2] += (p[0] - q[0]) * (p[1] + q[1])
    idx = list(range(len(loop)))
    tris = []

    def turn(a, b, c):
        return _dot(_cross(_sub(pts[b], pts[a]), _sub(pts[c], pts[a])), n)

    for avoid_existing in (True, False):
        progress = True
        while len(idx) > 3 and progress:
            progress = False
            for k in range(len(idx)):
                a, b, c = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
                if turn(a, b, c) <= 0:
                    continue
                if avoid_existing and (min(loop[a], loop[c]), max(loop[a], loop[c])) in existing:
                    continue
                if any(turn(a, b, p) > 0 and turn(b, c, p) > 0 and turn(c, a, p) > 0
                       for p in idx if p not in (a, b, c)):
                    continue
                tris.append((loop[a], loop[b], loop[c]))
                del idx[k]
                progress = True
                break
    while len(idx) > 3:  # degenerate loop: fall back to a fan
        tris.append((loop[idx[0]], loop[idx[1]], loop[idx[2]]))
        del idx[1]
    tris.append((loop[idx[0]], loop[idx[1]], loop[idx[2]]))
    return tris


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
