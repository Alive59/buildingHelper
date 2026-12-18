import struct
import time
import zlib
from pathlib import Path

import numpy as np
import pytest

from exception_agent import region_render
from exception_agent.builder import build
from exception_agent.mesh import Mesh
from exception_agent.region_render import project_points, region_images, render_region, write_rgb_png
from exception_agent.surfaces import build_model

RECT = [[0, 0], [12, 0], [12, 8], [0, 8]]
SIZE = 200


def part(kind, ridge_axis=None, name="main", footprint=None, eave=5.0):
    return {"name": name, "footprint": footprint, "eave_height": eave,
            "roof": {"type": kind, "rise": 0.0 if kind == "flat" else 2.0,
                     "ridge_axis": ridge_axis, "upslope_azimuth_deg": None}}


def model_of(kind, ridge_axis=None, drop_last=0):
    mesh = build({"parts": [part(kind, ridge_axis)]}, RECT, 0.0)
    for _ in range(drop_last):
        mesh.faces.pop()
    return build_model(mesh, 0.0)


def read_png(path):
    """Decode an 8-bit RGB PNG whose rows all use filter 0 -> (h, w, 3) int array."""
    data = Path(path).read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos, idat, header = 8, b"", None
    while pos < len(data):
        length, kind = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + length]
        assert struct.unpack(">I", data[pos + 8 + length:pos + 12 + length])[0] == zlib.crc32(kind + body)
        if kind == b"IHDR":
            header = struct.unpack(">IIBBBBB", body)
        elif kind == b"IDAT":
            idat += body
        pos += 12 + length
    w, h, depth, colour = header[:4]
    assert (depth, colour) == (8, 2), "8-bit RGB expected"
    raw = np.frombuffer(zlib.decompress(idat), dtype=np.uint8).reshape(h, 1 + 3 * w)
    assert not raw[:, 0].any()
    return raw[:, 1:].reshape(h, w, 3).astype(int)


def render(model, tmp_path, name="a.png", **kw):
    path = tmp_path / name
    render_region(model, path, **{"size": SIZE, **kw})
    return read_png(path)


def reddish(img):
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    return (r > g + 60) & (r > b + 60)


def bluish(img):
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    return (b > r + 40) & (b > g + 20)


def magenta(img):
    return (img[..., 0] > 200) & (img[..., 2] > 200) & (img[..., 1] < 60)


def dark(img):
    return img.max(axis=2) < 50


def roof_toward(model, axis, positive):
    """The roof plane on the +/- side of the ridge along model axis 0 (x) or 1 (y)."""
    mid = (model.V[:, axis].min() + model.V[:, axis].max()) / 2
    return next(s for s in model.roofs() if (s.centroid[axis] > mid) == positive)


def test_png_is_rgb_with_requested_size(tmp_path):
    path = tmp_path / "deep" / "a.png"
    render_region(model_of("gable"), path, size=160)
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR"
    assert struct.unpack(">IIBBBBB", data[16:29]) == (160, 160, 8, 2, 0, 0, 0)
    img = read_png(path)
    assert img.shape == (160, 160, 3)
    assert (img[0, 0] == 255).all() and (img != 255).any()        # white background, something drawn


def test_write_rgb_png_round_trip(tmp_path):
    img = np.zeros((3, 5, 3))
    img[1, 2] = (300, 128.4, -7)                                   # clipped to 0..255
    write_rgb_png(img, tmp_path / "x.png")
    back = read_png(tmp_path / "x.png")
    assert back.shape == (3, 5, 3) and tuple(back[1, 2]) == (255, 128, 0) and back.sum() == 383
    with pytest.raises(ValueError):
        write_rgb_png(np.zeros((4, 4)), tmp_path / "gray.png")


def test_marked_roof_face_is_reddish_and_north_is_up(tmp_path):
    model = model_of("gable")                                      # ridge along x at y = 4
    north = roof_toward(model, 1, True)
    plain = render(model, tmp_path, "plain.png")
    assert not reddish(plain).any() and not bluish(plain).any()
    gray = plain[plain.min(axis=2) < 250]
    assert (np.ptp(gray, axis=1) == 0).all() and len(np.unique(gray[:, 0])) > 10    # gray shading

    img = render(model, tmp_path, "north.png", faces=north.faces)
    rows, cols = np.nonzero(reddish(img))
    assert len(rows) > 1500
    assert rows.max() <= SIZE / 2 + 2 and rows.min() < SIZE / 3    # the north slope is the upper half
    c, r = project_points(model, [north.centroid], size=SIZE)[0].astype(int)
    assert reddish(img)[r, c]
    assert len(np.unique(img[reddish(img)], axis=0)) > 10          # blended: the shading shows through

    south = render(model, tmp_path, "south.png", faces=roof_toward(model, 1, False).faces)
    assert np.nonzero(reddish(south))[0].min() >= SIZE / 2 - 2


def test_east_is_right_in_the_top_view(tmp_path):
    model = model_of("gable", "short")                             # ridge along y at x = 6
    img = render(model, tmp_path, faces=roof_toward(model, 0, True).faces)
    cols = np.nonzero(reddish(img))[1]
    assert len(cols) > 1500 and cols.min() >= SIZE / 2 - 2
    west, east = project_points(model, [(0, 4, 0), (12, 4, 0)], size=SIZE)
    south, north = project_points(model, [(6, 0, 0), (6, 8, 0)], size=SIZE)
    assert west[0] < east[0] and north[1] < south[1]


def test_edges_and_vertices_are_magenta_on_top(tmp_path):
    model = model_of("gable")
    ridge = next(f for f in model.features.values() if f.kind == "ridge")
    u, v = ridge.vertices[0], ridge.vertices[-1]
    every_face = list(range(len(model.F)))
    assert not magenta(render(model, tmp_path, "none.png", faces=every_face)).any()

    img = render(model, tmp_path, "edge.png", faces=every_face, edges=[(u, v)])
    c, r = project_points(model, [(model.V[u] + model.V[v]) / 2], size=SIZE)[0].astype(int)
    assert magenta(img)[r, c]                                      # on top of the marked faces
    rows = np.nonzero(magenta(img))[0]
    assert 2 <= len(np.unique(rows)) <= 3                          # a 2-3 px line along the ridge

    dots = render(model, tmp_path, "dots.png", vertices=[u])
    c, r = project_points(model, [model.V[u]], size=SIZE)[0].astype(int)
    assert magenta(dots)[r, c] and 25 <= magenta(dots).sum() <= 81
    render(model, tmp_path, "bad.png", faces=[-1, 999], vertices=[999], edges=[(0, 999), (3,)])   # ignored


def test_label_draws_dark_text_near_its_anchor(tmp_path):
    model = model_of("gable")
    roof = roof_toward(model, 1, False)
    c, r = project_points(model, [roof.centroid], size=SIZE)[0].astype(int)
    box = (slice(r - 12, r + 13), slice(c - 20, c + 21))
    assert not dark(render(model, tmp_path, "plain.png"))[box].any()
    img = render(model, tmp_path, "label.png", labels={"R1": roof.centroid})
    assert dark(img)[box].sum() > 40
    assert (img[box].min(axis=2) == 255).sum() > 100               # on a white box
    assert dark(img).sum() == dark(img)[box].sum()

    odd = render(model, tmp_path, "odd.png", labels={"r1 é#": roof.centroid, "é": (6, 6, 6), "X": None,
                                                     "NAN": (float("nan"), 0, 0)})
    assert dark(odd)[box].sum() > 40                               # unknown characters are skipped
    two = render(model, tmp_path, "two.png", labels={"AB-1": roof.centroid, "CD.2": roof.centroid})
    assert dark(two).sum() > 1.7 * dark(render(model, tmp_path, "one.png", labels={"AB-1": roof.centroid})).sum()


def test_font_covers_the_required_characters():
    need = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-. "
    glyphs = {ch: region_render._FONT[ch] for ch in need}
    assert all(g.shape == (7, 5) for g in glyphs.values())
    assert len({g.tobytes() for g in glyphs.values()}) == len(need)
    assert not glyphs[" "].any() and all(g.any() for ch, g in glyphs.items() if ch != " ")
    assert region_render._text_bitmap("R3").shape == (14, 22)      # 5x7 at x2 with a 2 px gap
    assert region_render._text_bitmap("é").shape[1] == 0


@pytest.mark.parametrize("view", ["oblique", "oblique_ne", "top"])
def test_back_faces_show_bluish_through_a_hole(tmp_path, view):
    assert not bluish(render(model_of("flat"), tmp_path, "closed.png", view=view)).any()
    open_box = model_of("flat", drop_last=1)                       # one roof triangle is missing
    assert open_box.holes
    assert bluish(render(open_box, tmp_path, "open.png", view=view)).sum() > 300


def test_inverted_face_is_bluish_and_striped_when_marked(tmp_path):
    mesh = build({"parts": [part("flat")]}, RECT, 0.0)
    a, b, c = mesh.faces[-1]
    mesh.faces[-1] = (a, c, b)                                     # a roof triangle wound inward
    model = build_model(mesh, 0.0)
    last = len(model.F) - 1
    assert bluish(render(model, tmp_path, "plain.png", view="oblique")).sum() > 300
    img = render(model, tmp_path, "marked.png", view="oblique", faces=[last])
    assert bluish(img).sum() > 150 and reddish(img).sum() > 150


def test_oblique_views_show_the_right_walls(tmp_path):
    model = model_of("flat")
    walls = {round(s.azimuth_deg): s for s in model.walls()}       # 0 north, 90 east, 180 south, 270 west
    for view, shown, hidden in (("oblique", (180, 270), (0, 90)), ("oblique_ne", (0, 90), (180, 270))):
        for az in shown:
            assert reddish(render(model, tmp_path, f"{view}{az}.png", view=view, faces=walls[az].faces)).sum() > 800
        for az in hidden:                                          # only the line around the region
            assert reddish(render(model, tmp_path, f"{view}{az}.png", view=view, faces=walls[az].faces)).sum() < 800
    up = project_points(model, [(6, 4, 0), (6, 4, 5)], view="oblique", size=SIZE)
    assert up[1][1] < up[0][1] and up[1][0] == pytest.approx(up[0][0])     # up stays up
    west, east = project_points(model, [(0, 0, 0), (12, 0, 0)], view="oblique", size=SIZE)
    assert west[0] < east[0]                                       # from the south-west: east is right
    west, east = project_points(model, [(0, 0, 0), (12, 0, 0)], view="oblique_ne", size=SIZE)
    assert west[0] > east[0]
    with pytest.raises(ValueError, match="unknown view"):
        render_region(model, tmp_path / "x.png", view="front")


def test_label_of_a_hidden_part_is_left_out(tmp_path):
    model = model_of("flat")
    north = next(s for s in model.walls() if round(s.azimuth_deg) == 0)
    assert not dark(render(model, tmp_path, "sw.png", view="oblique", labels={"W1": north.centroid})).any()
    assert dark(render(model, tmp_path, "ne.png", view="oblique_ne", labels={"W1": north.centroid})).sum() > 40
    assert dark(render(model, tmp_path, "top.png", labels={"W1": north.centroid})).sum() > 40


def test_zoom_box_enlarges_the_region_in_the_top_view_only(tmp_path):
    mesh = build({"parts": [part("flat"), part("flat", name="shed", eave=3.0,
                                               footprint=[[12, 0], [14, 0], [14, 2], [12, 2]])]}, RECT, 0.0)
    model = build_model(mesh, 0.0)
    small = next(s for s in model.roofs() if s.centroid[0] > 12)
    box = (12, 0, 14, 2)
    whole = render(model, tmp_path, "whole.png", faces=small.faces)
    zoom = render(model, tmp_path, "zoom.png", faces=small.faces, zoom_box=box)
    assert reddish(zoom).sum() > 8 * reddish(whole).sum() > 0
    assert 0.35 * SIZE ** 2 < reddish(zoom).sum() < 0.5 * SIZE ** 2        # the box plus a 25 % margin
    c, r = project_points(model, [small.centroid], size=SIZE, zoom_box=box)[0]
    assert abs(c - SIZE / 2) < 1 and abs(r - SIZE / 2) < 1
    a = render(model, tmp_path, "o1.png", faces=small.faces, view="oblique")
    b = render(model, tmp_path, "o2.png", faces=small.faces, view="oblique", zoom_box=box)
    assert (a == b).all()
    render(model, tmp_path, "point.png", zoom_box=(3, 3, 3, 3))    # a box without extent


def test_empty_and_degenerate_meshes_do_not_crash(tmp_path):
    line = Mesh([(0, 0, 0), (1, 0, 0), (2, 0, 0)], [(0, 1, 2), (0, 0, 1)])
    for i, mesh in enumerate((Mesh(), line, Mesh([(1, 2, 3)], []))):
        model = build_model(mesh, 0.0)
        for view in region_render.VIEWS:
            img = render(model, tmp_path, f"{i}{view}.png", view=view, zoom_box=(0, 0, 1, 1))
            assert img.shape == (SIZE, SIZE, 3)
            drawn = img[img.min(axis=2) < 255]                     # no surface; at most the thin dark
            assert len(drawn) <= (2 * SIZE if mesh is line else 0) and (drawn == 60).all()   # line of the sliver
            assert (render(model, tmp_path, f"{i}{view}n.png", view=view, outline=False) == 255).all()
        render(model, tmp_path, f"{i}marks.png", faces=[0], vertices=[0], edges=[(0, 2)], labels={"A": (0, 0, 0)})
    out = region_images(build_model(Mesh(), 0.0), tmp_path / "empty", bbox=(0, 0, 1, 1))
    assert len(out) == 2 and all(Path(p).is_file() for _, p in out)


def test_region_images_writes_top_zoom_and_oblique(tmp_path):
    model = model_of("gable", drop_last=1)
    hole = model.holes["H1"]
    ring = hole.vertices + hole.vertices[:1]
    marks = dict(faces=hole.faces, edges=list(zip(ring[:-1], ring[1:])), vertices=hole.vertices,
                 labels={"H1": hole.centroid})
    out = region_images(model, tmp_path / "run" / "step3", bbox=(1, 1, 3, 2), size=SIZE, **marks)
    assert [Path(p).name for _, p in out] == ["step3_top.png", "step3_zoom.png", "step3_oblique.png"]
    assert all(Path(p).is_file() and isinstance(p, str) for _, p in out)
    assert all(read_png(p).shape == (SIZE, SIZE, 3) for _, p in out)
    top, zoom, oblique = (caption for caption, _ in out)
    assert top.startswith("Top-down view of the current mesh, north up; the region is marked in red")
    assert "magenta lines are its edges" in top and top.endswith(":")
    assert zoom == "Zoom on the region (top-down, north up):"
    assert oblique.startswith("Oblique view from the ") and "faces seen from behind are bluish" in oblique

    wide = region_images(model, tmp_path / "wide", bbox=(0, 0, 12, 8), size=SIZE, **marks)   # as large as the building
    assert [Path(p).name for _, p in wide] == ["wide_top.png", "wide_oblique.png"]
    assert not (tmp_path / "wide_zoom.png").exists()
    assert len(region_images(model, tmp_path / "nobox", size=SIZE)) == 2


def test_region_images_looks_from_the_side_that_shows_the_region(tmp_path):
    model = model_of("flat")
    walls = {round(s.azimuth_deg): s for s in model.walls()}
    south = region_images(model, tmp_path / "s", faces=walls[180].faces, size=SIZE)[-1]
    north = region_images(model, tmp_path / "n", faces=walls[0].faces, size=SIZE)[-1]
    assert "from the south-west" in south[0] and "from the north-east" in north[0]
    assert reddish(read_png(north[1])).sum() > 800
    assert "from the south-west" in region_images(model, tmp_path / "none", size=SIZE)[-1][0]


def test_a_300_face_mesh_renders_fast(tmp_path):
    mesh = Mesh()
    for k in range(19):                                            # 19 hip parts of 16 faces
        x, y = 9.0 * (k % 5), 7.0 * (k // 5)
        mesh.add(build({"parts": [part("hip")]}, [[x, y], [x + 8, y], [x + 8, y + 5], [x, y + 5]], 0.0))
    model = build_model(mesh, 0.0)
    assert len(model.F) >= 300
    start = time.perf_counter()
    for view in region_render.VIEWS:
        render_region(model, tmp_path / f"{view}.png", faces=list(range(40)), view=view,
                      labels={s.id: s.centroid for s in model.roofs()[:10]})
    assert (time.perf_counter() - start) / 3 < 1.0
