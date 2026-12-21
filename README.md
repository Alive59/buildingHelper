# buildingHelper — exception-agent harness (prototype)

Harness for buildings that failed every tier of the bulk pipeline
(BldgXL → rule-based LoD2 → LoD1). The harness code runs the loop; an LLM (a local
model behind an OpenAI-compatible server, or Claude through the Claude API) chooses one action per step. Covers milestones 1–2 of the v0.1 spec, plus the
client for milestone 3.

## Run

```bash
python -m exception_agent --queue examples/queue --stub-script examples/stub_script.json --out runs/demo
```

```bash
python -m exception_agent --queue examples/queue --out runs/llm --llm openai --base-url http://localhost:8000/v1 --model <model>
```

```bash
python -m pytest -q
```

Requires Python 3.11+, `jsonschema` and `numpy`; the repair loop also needs `shapely`. Use `--json-mode object|none` if the
server does not support JSON-schema output; the harness validates either way.

## Real cases

```bash
python -m exception_agent.import_cases <cases_dir> data/queue12
```

Converts gen-model case folders (`meta.json`, `footprint.geojson`, `crop_model.png`,
`ndsm_pred.npy`, `ship_gen.obj`, `gt_lod2.obj`) into queue entries: footprint in a
local metric frame, the roof crop and predicted height map as images, the height
map as text hints, and the failed generation as the prior attempt, which the
harness re-gates. GT feeds only the placeholder scorer. `data/` is git-ignored.
Needs `numpy`.

## Server run (12 cases, real model)

On the server, with the model behind an OpenAI-compatible endpoint (vLLM,
llama.cpp server, Ollama, LM Studio) and the 12 case folders in `<cases_dir>`:

```bash
pip install -r requirements.txt
pip install "bmqi @ git+https://github.com/Alive59/BMQI.git"   # the gate score (private repo)
python -m exception_agent.server_run --cases <cases_dir> --model <served model name> --base-url http://localhost:8000/v1
```

This checks that the endpoint serves the model, imports the cases into
`data/queue12`, runs the harness into `runs/qwen12`, and writes
`runs/qwen12.zip` (run logs, meshes, renders, the queue and `run_info.json`
with model, settings and git commit). Bring back that one zip.

- `--model` must match the name in `GET <base-url>/models`; the default is
  `Qwen3.8-Flash-Next` and the preflight lists the served names if it differs.
- To turn off thinking on a Qwen chat template (vLLM), add
  `--extra-body '{"chat_template_kwargs": {"enable_thinking": false}}'`. With
  thinking on, raise `--max-tokens` (default 2048) so the JSON is not cut off.
- If the server rejects JSON-schema output, add `--json-mode object`.
- The gate score is BMQI (`--scorer bmqi`, default): `BMQILoD2` against the GT
  mesh, which the LLM never sees, mesh only, no BRICE. The pass mark is
  `bmqi_min = 0.8` in `config.py`, a guess (BMQI defines none); override with
  `--score-min`. `--scorer bmqi-noref` scores without the GT; `--scorer stub` is
  the old placeholder height score.
- `--dsm gt` feeds the LLM the GT roof surface instead of `ndsm_pred` (height samples, height
  map image and building height, labelled as ground truth); the footprint, roof image and gate
  do not change. Use it with its own `--out` and `--queue` to compare with the default `--dsm pred`.
- `--kit taito` imports the Taito over-256 kit (`eval12_over256/taito_inputs12_over256_1127`): GT
  footprint (regularized by default, courtyards kept as holes), the ortho cropped to it, the measured `dsm.tif` minus
  `dsm_ground_m` as the height samples and image, `gen_imageonly.obj` (the generative model's mesh) as the prior attempt. Needs Pillow.
- `--start-meshes DIR` (taito kit) starts from the plane-fitting pipeline's meshes instead of the
  generative model's: `DIR/<case>.obj`, z up, metres, +x east, +y north, and `DIR/origins.json` =
  `{"<case>": [e, n]}` or `[e, n, z0]` (vertex (x, y, z) stands at EPSG:6677 (e + x, n + y), z - z0 above
  the building base). The queue entry then lists that mesh alone (route `PF`).
- `--footprint regularized|gt|extracted` (taito kit) picks the outline the queue takes. Courtyard rings
  are kept as `footprint_holes`: the fit measure and clip / extend leave them open; `rebuild_full` and
  `snap_wall` see the outer ring only.
- `--max-faces N` sets the face limit of the gate and of `q_faces`; `0` switches the limit off. The
  default is 256, the generative model's sequence length, and no limit on the GT DSM branch
  (`--dsm gt`, `--kit taito`, `--start-meshes`; the plane-fitting meshes have 224 to 848 faces).
  `calibrate` takes the same option (default 256).
- `--pass-mark X` raises the pass mark of the GT-free sub-scores (default 0.8), so the repair loop
  keeps working on meshes whose sub-scores already pass 0.8 (the plane-fitting meshes: `q_fitH` 0.90 to
  0.98, `q_fitP` above 0.99). The final gate does not change, and it judges the last mesh whether or
  not the mark was reached. GT meshes reach `q_fitH` 0.84 to 0.96 on the Taito DSM, so a mark above
  about 0.96 asks for a closer fit to the DSM than the GT has.
- An existing `runs/qwen12` is never overwritten: `--fresh` moves it to
  `runs/qwen12.prev-<time>` first.

Then, on any machine:

```bash
python -m exception_agent.analyze runs/qwen12.zip
```

prints the case table and writes `runs/qwen12_analysis/`: `report.md` (run
info, totals, case and step tables), `cases.csv`, `steps.csv`, and
`cases/<id>.md` with each step's prompt, images sent, raw output, parsed action,
gate report and hints. Steps are classed `gated`, `give_up`, `invalid_output`
(not valid JSON or schema), `rejected` (valid, but the build or repair was
refused) or `endpoint_error`. The valid output rate is the share of steps that
are neither `invalid_output` nor `endpoint_error`. A run directory works in
place of the zip.

To score a finished run's meshes with another scorer, without calling the LLM
(unzip first; `--cases` re-imports the cases when the run's queue has no GT mesh):

```bash
python -m exception_agent.rescore runs/qwen12 --scorer bmqi --cases <cases_dir>
```

writes `runs/qwen12/rescore_bmqi/rescore.md` (per case: pipeline mesh score,
best agent step, first step the gate would accept) and `rescore.csv` (per mesh).

## Online run (Claude Opus, no GPU)

The same loop with Claude through the Claude API in place of the local model: the machine needs Python,
the case folders and network access to the API, nothing else.

```bash
pip install -r requirements.txt            # includes the anthropic SDK
ant auth login                             # or: export ANTHROPIC_API_KEY=...
python -m exception_agent.server_run --cases <cases_dir> --kit taito --start-meshes <dir> \
    --llm anthropic --out runs/opus12 --queue data/queue_opus12
```

Every other flag (`--steps`, `--minutes`, `--surfaces`, `--refine`, `--refine-agent`, `--prism-pick`, the
scorer) means what it means for the local model; regions, prompts, actions, keep rules and the gate are the
same code. What the online backend changes:

- `--model` defaults to `claude-opus-5-5`; the preflight asks the API for that model, which also checks
  the credentials. `--base-url` and `--api-key` are optional.
- Thinking cannot be turned off on this model. `--effort low|medium|high|xhigh|max` (default `high`) sets
  its depth and with it the time and tokens per step; `--extra-body` does not apply. `--max-tokens`
  defaults to 16000 because thinking counts against it. There is no temperature.
- `--json-mode schema` (default) sends the answer schema as a JSON output format, in a form inside the
  API's schema limits (`llm.wire_schema`: no array sizes, `params` always an object, `""` for a missing
  `target` or `diagnosis`, turned back into null before the harness validates). If the API refuses the
  schema, the client falls back to the prompt alone and says so in `run_info.json` (`llm_notes`).
- Pictures come before the turn's text, each under its label. The system prompt and the pictures that a
  building's steps share (roof image, height map) are cached, so later steps pay a tenth for them.
- A request the model declines is re-run on Anthropic's fallback model (beta
  `server-side-fallback-2026-07-01`); `--no-fallback` turns that off.
- `run_info.json` gets `llm_usage` (requests and tokens of the run: input, output, cache written, cache
  read); every step in `steps.jsonl` gets `llm_call` (model that answered, stop reason, seconds, tokens
  and the model's own summary of its thinking).
- A step takes longer than on a local model without thinking: raise `--minutes` (default 15 per building)
  with `--steps`.
- The roof image, the DSM pictures and the mesh renders of each case go to the Claude API.

## Repair loop (default for the server run)

`server_run` runs the repair loop unless `--loop legacy` is given (`python -m exception_agent --loop repair`
for a queue). Per building:

1. Start from the pipeline (plane-fitting) mesh, the entry's prior attempt.
2. Score it without the GT: BMQI's intrinsic sub-scores `q_topo`, `q_topoR`, `q_semantic`, `q_reg`,
   the fit to the inputs `q_fitP` (plan outline vs footprint) and `q_fitH` (mean height error against
   the DSM samples, as a share of the error of a flat box at the median DSM height; passes at 65 % or
   less), and `q_faces` (face limit). The index is their soft minimum.
   Before the DSM is used, one vertical offset per building is removed (`--dsm-offset fit`, default):
   the median of pipeline mesh top minus DSM, fitted once and kept for every step, so a terrain offset
   between the DSM and the mesh is not taken for a roof defect. `--dsm-offset none` uses the DSM as given.
3. The lowest failing sub-score picks the regime: topology, position, geometry, walls, regularity, face
   budget. A sub-score fails below `intrinsic_min = 0.8`; `q_topo` and `q_faces` fail below 1.
4. The localizer of that regime lists concrete defects (hole, crack, open run, over-shared edges,
   inverted faces, separate part, footprint not covered, wall outside the footprint, roof surface off
   the DSM, leaning wall, sliver faces). The worst one goes to the LLM with its numbers, the named
   surfaces and edges around it, and pictures with the region marked.
5. The LLM answers one local fix on that region (`close_hole`, `refit_plane`, `set_plane`,
   `set_edge_height`, `snap_wall`, `straighten_wall`, `merge_surfaces`, `remove_part`, `remove_faces`
   (with `by: "patch"` the gap it leaves is closed in the same step),
   `flip_faces`, `clean` (faces with no area are taken out and their neighbours re-stitched),
   `clip_to_footprint` (the part of the mesh that overhangs the footprint is pulled back to the
   footprint outline), `extend_to_footprint` (the mesh outline is pushed out over a part of the
   footprint it does not cover; both cut an edge where no vertex stands in the area)), or `dismiss` (not a defect), or `give_up`. The harness never edits by itself.
6. The edit is re-scored and kept only if it gains something: the index did not drop, no sub-score
   that passed now fails, and a sub-score rose, a counted defect (open edge, over-shared edge,
   degenerate or inverted face) went away, or a term of `q_fitP` (area, distance) rose by more than
   the other sub-scores lost. Otherwise it is rolled back. `q_topo` is held below 1 while the mesh
   has anything the final gate's watertight and manifold checks count (open edge, edge with more than
   two faces, repeated corner, two faces wound against each other), and an edit outside the topology
   regime that adds one is rolled back; an edit on a topology region may open edges on the way but may
   not add any of the other three. A surface whose faces are all wound against the surfaces around it
   is a topology region of its own (`flip_faces`); faces that only point against their surface but are
   wound like their neighbours are not offered for a flip. Position regions come in the order of
   what holds `q_fitP`: the farthest piece first when the distance term is the lower one. A region is set aside after
   `max_tries_per_region` edits (2).
   A change of roof type needs strong evidence (`--roof-type evidence`, default): an edit or a rebuild
   that turns more than 2 % of the roof from level to pitched or from pitched to level is kept only if
   the mean height error over the DSM samples of that part at least halves, with a level surface taken
   at its best height (so a level roof that merely stood too low does not make a tilt look like a
   gain). `refit_plane` on a level surface fits its height only unless a tilted plane leaves half the
   error or less. `--roof-type keep` always undoes such an edit; `free` lets the scores decide. Reason:
   on the Taito cases the DSM is rough over level roofs (equipment, noise), a fitted plane tilts by 6
   to 20 degrees, the height score rises a little and the hidden roof type score collapses.
7. `rebuild_full` is offered only when no region is left and a sub-score still fails; it is kept only
   if it beats both the pipeline mesh and the current mesh (at most `max_rebuilds`, 2; `--rebuilds 0`
   stops with the current mesh instead), and only if no sub-score is below the pipeline mesh's or the
   current mesh's.
8. Refining the rough model (`--refine structure`, the default; needs the DSM grid the Taito importer
   writes, and `--surfaces` not `off`): the pipeline gives a rough model and the loop fixes three kinds
   of defect, in this order (`structure.py`). (1) Topology: the failing intrinsic BMQI regimes
   (topology, walls, regularity) first. (2) Underfit faces: a roof face where the DSM has two surfaces.
   The DSM is taken as 0.25 m cells, medians over 1.25 m (equipment and single trees drop out); the
   distance is the mean |DSM - mesh roof| over the face. A face is offered a split when two planes along
   one straight line (the fold where they meet, or a step along one of the building's two directions),
   or up to four DSM planes meeting at their folds (taken when 0.05 m better than the best two),
   lower that distance by 0.15 m and to 60 % of what it was, each side at least 4 m2 and 1 m wide and
   the new side 0.3 m off the face's plane; a face at most 3 m wide whose neighbours, extended until
   they meet over it, fit it by the same margins is a rounded edge and is offered to them. The LLM sees
   the face and the line in the mesh pictures, the DSM close-up and the roof image, and answers
   `split_surface` or `dismiss`; kept when the distance falls by half of what was offered, no pass mark
   is lost and the solid stays closed. (3) Ridge, hip, valley and step positions: where two faces share a
   border at least 2 m long, the ridge, hip or valley (the line where their DSM planes meet, in any
   direction, so a hip line turned about one end is caught) or the step (also where the mesh hardly steps but the two faces'
   DSM planes are parallel and 0.3 m or more apart; profiles across the longest straight run of the
   border, out to 3 m, each DSM cell going to the plane it is closer to; spread at most 0.5 m) is compared with the mesh line; 0.3 m to 3 m off in
   plan (farthest point of the mesh line) and 0.03 m better distance is offered as `move_line` or
   `dismiss` (regime `lines`). Only the parts of the two faces next to their border change hands. A level face stays
   level unless its DSM plane rises 1 m across it; a face with under 2 m2 of DSM of its own takes the
   plane of its DSM together with the strip it gains.
   Edge directions: a step, or an edge between prisms that is neither a ridge, hip nor valley, with a
   straight run of 2 m or more, running 1 to 25 deg off the direction of the nearest outline edge (edges
   of 2 m or more; GT level lines follow the edge they run along, not one mean direction; an edge within
   1 deg of the building's direction counts as that direction, which the prism fits use) is offered a
   turn about its middle onto it (each face keeps its plane), kept while the distance near it gets at
   most 0.03 m worse. Shorter edges are left as they are (LIAO 2026-12-17: only long edges).
   A prism fit whose kind would leave a face under 2 m2 or nowhere 1 m wide gives it to the face of the
   kind it shares most border with.
   Hip kinds (hip, irimoya, pyramid): after the fit, each end plane is turned about the top of its hips
   so that a hip line the built roof has (the end plane and the side are the roof just inside the
   outline there; level ends are left) reaching the outline within 1 m of a real corner runs into it
   (LIAO 2026-12-17; `roofkinds.snap_hips`). Tying the eave heights instead aims the hips at the corners
   of the bounding rectangle, which on notched outlines lie off the roof (tried in a5ef304).
   `structure.find_lines(rm, frame, report)` lists every border checked and why nothing was offered.
   Noise (regime `noise`, first after topology): a roof face under 2 m2, or a part of a face narrower
   than 0.5 m (a sliver along a border, a spike where three faces meet; found by opening the face's
   outline), is offered as `clean_noise`: each part goes to the neighbour it shares most border with
   (a whole small face or a spike at a junction: to the neighbour whose plane fits its DSM best),
   on that neighbour's plane; kept while the distance around it gets at most 0.03 m worse. Pointed arms
   (a corner under 35 deg) up to 1 m wide and 1.5 m2 where faces meet are spikes, noise too. All the
   noise of the roof is offered in one step; a piece is not given back to the plane an earlier step took
   it from (no back and forth), but may be cleaned again onto another face.
   Order `--refine-order parts` (default, LIAO 2026-12-16 "one part one time"): after underfit and the
   other failing sub-scores, one prism at a time, largest first: the lines between its own faces, then
   the prism itself (region `prism`, its listed kinds and the kind pictures for it alone), then the next
   prism; a prism is done when its fit is kept, dismissed or set aside. A line on a prism's outline goes
   with the first prism it touches, so a prism's extent is set before its roof kind. Kinds with a face
   steeper than 60 deg are not listed or built, and an edit whose roof, read back from the new mesh,
   leaves more of the footprint without a roof face is refused. A prism is known by its area: once
   done, a prism that covers half its area again is done too, whatever its faces are called now, and
   lines touching it stay. A prism of level faces is offered only the flat kind, or a simple kind
   (shed, gable, hip, pyramid) that rises 1 m or more over it; never a complex kind.
   `--refine-order regimes` is the earlier order (every line, then the whole roof's shape).
   `--refine-agent evidence` (LIAO 2026-12-17, "too many thresholds, not a true agent loop"): the candidate
   nets are widened (noise faces under 4 m2, parts under 0.75 m, arms under 1.5 m; edge turns from 0.5 deg
   and 1 m; lines 0.15 m off; four roof kinds per prism), every candidate is listed with its measurements
   (noise pieces numbered: clean_noise `params.faces` picks them) and the LLM decides. An edit is undone
   only by the hard checks: the solid breaks, roof is lost, a pass mark is lost, or the DSM distance over
   the area rises more than 0.05 m. Hips still run into corners within 1 m. `--refine-guidance loose` adds
   the old thresholds to the prompt as rough guidance; `none` (default) gives measurements only.
   `--prism-pick best` (LIAO 2026-12-18, "pick only the optimal one without hard threshold"): every roof
   kind the prism's outline corners and face count allow is fitted, and the one with the lowest BIC
   (mean |DSM - roof| with the DSM's own 0.05 m noise, against its free numbers; one sample per 1.25 m
   median window) is offered alone, when it beats the mesh as it is (3 numbers a face) and differs from
   it. Only faces over 60 deg and the level-prism rule still leave kinds out; no tier or look-alike
   rules, no DSM-plane refusals in fit_prism. `list` (default) is the earlier listing.
   `--prism-pick rule` (LIAO 2026-12-18, "provide with the full list and tell the rule"): every candidate
   is listed with its distance, free numbers and BIC, and the mesh as it is as a row; the prompt states
   the rule (lowest BIC, the simpler kind within about 2, dismiss when the mesh is lowest) and the LLM
   picks any listed kind, following the roof image where it clearly shows another. No 0.05 m cut-off.
   The BIC sample count is no longer raised to the kind's free numbers.
   `--keep-by evidence` (LIAO 2026-12-20, "intrinsic BMQI as a signal and BMQI as the gate seems
   circular"): the GT-free scores only find the defects and act as hard checks (the solid stays closed,
   no pass mark is lost, no roof is lost); a higher index or sub-score keeps nothing, and a lower index
   by itself undoes nothing. An edit is kept only on evidence from the inputs: the mean DSM distance over
   the area it changed falls (for an edit outside the structure stages: the roof height error or the
   plan area off the footprint falls, or a counted defect of the solid goes away), with no fit lost
   beyond 0.05 m. Where the DSM does not decide, the LLM gets a second, blind call: the roof image and
   the mesh from above before and after the edit as versions A and B, no numbers, and it answers which
   agrees better with the image (`keep_evidence` in the step log). `--picture-check always` asks that on
   every edit and undoes an edit the image speaks against even where the DSM fit improved. `scores`
   (default) is the rule as it was. The hidden score and the GT stay out of the loop either way.
   `--roof-type-structure`: the roof type rule (an edit that turns level roof pitched or pitched roof
   level is undone unless the DSM height error over that part at least halves) also holds for
   move_line, split_surface, fit_prism and clean_noise, which were free of it. On case07 a line move
   re-planed a level terrace as an 18 deg face: the DSM distance fell (one plane laid over two treads
   of a staircase lies closer than one level) and the hidden score lost 0.13.
   `--terraces` (`terraces.py`): a regime after noise that reads the DSM under the roof as terraces,
   level treads with a sloped strip along the downhill edge of a tread that ends at a drop or at the
   outline. A strip is only read where a 5 x 5 cell plane rises 5 to 45 deg toward the tread, in a band
   at least 0.75 m wide and 2 m long along one of the building's directions, with a riser of 0.4 m or
   more (or the outline) below it and roof at its top height above it that does not fall away (past a
   ridge it does). A band with only the outline below it counts only when it rises the way the bands
   with a drop below them rise. A tread no window classes as level (roof equipment, small steps) is
   taken from the connected roof at the height of the strip's top; treads never grow over evenly sloped
   roof. Faces the reading covers
   for 70 % and contradicts on 4 m2 or 15 % (a pitched face through a strip and its tread, a level face
   over a strip or over two treads), and faces that cut one tread into several, are offered as one
   region; `fit_terraces` cuts them again into one level face per tread and one sloped face per strip,
   borders along the building's directions, each tread at its DSM level and each strip on its DSM plane
   meeting the tread at its top edge. The LLM sees the roof image, the mesh and the offered reading
   from above with the slope drawn, and takes or dismisses it. The roof-type rule does not apply to
   this action (it turns level roof pitched and pitched roof level on purpose, on the riser evidence),
   and with `--keep-by evidence` it is kept unless the DSM distance gets worse by more than 0.05 m (a
   plane through strip and tread lies as close to the DSM as the two do, so no gain is asked). The faces
   of a kept step are not offered other roof kinds, nor as underfit faces (a strip reads as a narrow
   face between two neighbours and was given away again on case07).
   All numbers are a first choice and not yet tuned on real roofs.
   (4) What other sub-scores still fail (geometry, position).
   (5) Shape consistency: one region for the whole roof, with the roof image and a nadir view of the
   mesh in the same window (each face in its own colour with its id). The LLM names the faces that
   make one prism (one face or many) and its kind, `fit_prism` with `params.surfaces` and `params.by` (a listed roof kind), or dismisses when every part is a consistent prism. The prisms themselves come from the DSM: faces whose DSM planes meet at a ridge or hip (each
   plane passes above the other face) or lie in one plane are one prism; a step (the DSM jumps across
   the border by 0.4 m or more), a valley or a bend separates them. The list goes to the LLM, and
   fit_prism takes all faces of one such prism and no others. For each prism the harness fits every roof kind of the PLATEAU code list
   (bldg:roofType, Building_roofType.xml) that is made of planes (`roofkinds.py`: gable, hip, pyramid,
   flat, shed, half-hip, irimoya, shikoro, mansard, monitor, offset gable, lean-to, butterfly,
   sawtooth, hexagonal and octagonal pyramid, M, offset gable with lean-to, split ridge, overlapping
   slopes, gambrel; arch and dome as flat facets; left out: corner-clipped, shell, catenary,
   membrane, other, unknown) along the building's directions, the ridge across the direction the
   DSM planes rise in, and lists the three closest to the DSM. Two kinds are not in the code list
   (codes 101 and 102 are the harness's own): `terrace`, a level roof with a sloped strip along one
   edge (its level, the fold's place, the strip's pitch: 3 numbers), and `stepped`, two to four level
   roofs in a row, each with or without such a strip (a level per step, a wall place between steps,
   two numbers per strip; the count of steps and which steps carry a strip are whichever gives the
   lowest BIC). They are fitted, listed and ranked with the other kinds, with no test of their own:
   a terrace is taken where its row wins the table and the LLM picks it. A staircase the start mesh
   cuts with tilted faces falls into several prisms. Neighbouring prisms are therefore also offered
   once together, first, where one terraced roof over both (the best of flat, terrace and stepped
   fitted over all their faces) has a lower BIC than the two apart, each apart being the better of
   its own terraced fit and its faces as they are; the pair that gains the most is joined first,
   and so on until no pair gains. The region lists the three kinds over all the faces and the faces
   as they are as a row; dismissed, the prisms come one by one. The simple kinds (flat, shed, gable,
   hip, pyramid) are closed-form fits; every other kind is refined after its first fit (all its
   slopes, heights and line places moved together by Powell search, its lines kept). A more
   complex kind is listed only when its distance is at most 92 % of, and 0.002 m below, the best
   simpler one; only kinds whose face count lies between one less than the fewer
   and one more than the more of the prism's mesh faces and DSM planes are listed (a hexagonal or
   octagonal pyramid also needs that many outline corners). For the three largest prisms of several
   faces a picture shows the mesh now and each listed kind built. The LLM picks one of those
   from the roof image; any other kind is refused. The faces are cut where the kind's planes meet,
   with steps where it has them; kept unless the mean
   distance over the area rises by more than 0.05 m (`--shape-slack`; a gable, hip or shed flatter than 5 deg is refused as a box; the DSM planes under the area are counted first, and a shed over two opposite slopes, a gable or hip over one plane, or a box over one pitched plane is refused, the count told to the LLM), a pass mark is lost or the
   solid breaks. `--split-gain` sets the 0.15 m of the split. `--llm accept` builds every split and
   dismisses the shape region. All numbers are my choice, not tuned on the 12 cases yet.
   `--refine surfaces` runs the surfaces regime below instead; `--refine off` neither.
9. Surfaces regime (`--refine surfaces`; `--surfaces`, needs the DSM grid the Taito importer writes): when every sub-score
   passes, the loop compares the roof with the DSM surface by surface (`valid.py`). A roof surface is
   valid when 80 % of the DSM cells at least 0.3 m inside its border lie within 0.15 m of its plane, at
   0.25 m and at the DSM's own pixel size. Two kinds of region are raised, worst first: a part the mesh
   lacks (mesh and DSM differ by more than 0.5 m over a connected area, across surface borders, and the
   DSM there is one plane: a terrace step, a skirt roof under a gable wall) and a surface whose DSM cells
   are one plane that the mesh plane misses. The LLM sees the part or the surface outlined in the mesh
   pictures, in a close-up of the DSM and in the same window of the roof image, and answers `build_part` (the part is cut out along the
   DSM's line and stands level or on the DSM plane), `replane_surface`, or `dismiss` (equipment, a tree).
   Both edits work on a 2.5D roof map of the mesh (`roofmap.py`): the solid is made again from plan
   cells and planes, so neighbours keep their planes and walls appear where heights differ. Keep rule:
   q_valid (share of DSM cells within 0.15 m of the mesh roof) rises on the cells tested before and
   after, the surface built or re-planed is valid, what is left of a cut surface does not fit its plane
   worse, the index does not drop and the solid stays closed. q_valid alone never decides: it also
   rises for a plane that only averages two real surfaces. Only regions whose edit this rule would keep
   are raised. `--surfaces follow-dsm` builds every valid part and plane as the DSM has it;
   `keep-type` builds a part on a level roof level when a level plane is valid too, asks 1.25 m of
   width for a sloped part, and keeps level surfaces level and sloped ones sloped in a re-plane;
   `auto` (default) is `follow-dsm` for a measured or ground-truth DSM and `keep-type` for a predicted
   one; `off` never raises the regime. The loop then stops when no such region is left.
   `--llm accept` runs the loop without a model, answering every surfaces region with what it offers:
   a yardstick for what the regime does when everything the DSM proposes is built, not a way to repair.
   Only primary structures are offered by default (`--surfaces-detail primary`): the difference
   between mesh and DSM is replaced by its median over 1.25 m before the finder and a place loses
   tails and bridges narrower than 1 m; a part stands at least 0.8 m off the mesh (median over the
   place), covers 4 m2, and is cut as a rectangle along the building's two directions (the rectangle
   around the place where it fills one, else the largest rectangle that fits inside it).
   `--surfaces-detail fine` offers every valid part of 2 m2 with the outline of its DSM cells.
   Single values: `--surfaces-denoise`, `--surfaces-min-area`, `--surfaces-min-width`,
   `--surfaces-min-share`, `--surfaces-min-step`, `--surfaces-outline raw|regular|rectangle`, and
   `--surfaces-min-rise M` (off by default: a surface that is level in the mesh takes a tilted DSM
   plane only if that plane rises at least M over the surface).
   `calibrate` takes the same switches. The 0.8 m comes from the 12 Taito cases (noise parts reach
   0.79 m there, the wanted ones start at 0.81 m): check it on a new case set.
10. The final mesh goes once to the gate (faces, watertight, manifold, BMQI vs GT). The LLM never sees
   the gate or any GT-based number; the result is in `outcome.json` under `final_gate`.

```bash
python -m exception_agent.calibrate <queue_dir>
```

prints, without the LLM, the GT-free sub-scores of the pipeline mesh and of the GT mesh of every case,
the first regime, the DSM and footprint residuals, and the gate BMQI of the pipeline mesh. A second
table gives the vertical offset of each mesh to the DSM, the RMSE before and after removing it, and
`q_fitH` without and with the pre-fit at tolerance 0, 0.5 and 1.0 m. A third table gives the height
error statistics of the pipeline mesh, the GT mesh and a flat box at the median DSM height, with each
one's share of the flat box's error. Use it to check the pass mark and
the DSM tolerance on a new case set. For cases with a DSM grid a fourth table gives the valid surfaces
of the pipeline mesh and the GT mesh (q_valid, surfaces valid / plane off / not one plane) and how many
parts and re-planes the surfaces regime would offer in each mode.

`analyze` shows for a repair run, per case: provenance (`pipeline`, `agent_local`, `agent_rebuild`),
edits kept / rolled back / dismissed, the index at start and end, the sub-scores still failing and the
final gate; per step: regime, region, action, result and the sub-scores that moved.

## Layout

| file | role |
|---|---|
| `harness.py` | loop, budget, outcomes, per-step logging, run summary |
| `actions.py` | action schema, validation, permission check, `fix_part` |
| `builder.py` | parametric spec → closed mesh (flat / shed / gable / hip) |
| `repair.py` | code-only topology repair behind `fix_part` with target `mesh` |
| `gate.py` | gate interface (topology + BRICE), stand-in gate, failure-reason formatter |
| `diagnostics.py` | placeholder scorer; optional DSM and footprint hints (not gate conditions) |
| `prompt.py`, `guidance.md` | per-step prompt; edit `guidance.md` for the guidance |
| `llm.py` | stub LLM, OpenAI-compatible client and Claude API client (text + images) |
| `render.py` | top-down render of each build, sent back to the LLM |
| `import_cases.py` | case folders → queue entries |
| `server_run.py` | one command on the server: preflight, import, run, zip |
| `analyze.py` | returned run or zip → case and step tables, per-case detail |
| `bmqi_score.py` | BMQI (mesh only) as the gate score |
| `rescore.py` | re-score a finished run's meshes with another scorer |
| `config.py` | thresholds, budget, limits (frozen) |
| `repair_loop.py`, `guidance_repair.md` | repair loop: pipeline mesh first, one region per step, re-score, keep or roll back, hidden final gate |
| `intrinsic.py` | GT-free sub-scores and index, regime order |
| `fit.py` | `q_fitP`, `q_fitH`: fit of a mesh to the footprint and the DSM samples |
| `surfaces.py` | mesh → named roof surfaces, walls, edges, holes, parts |
| `localize.py` | per regime: concrete defect regions, worst first |
| `repair_actions.py` | schema and region check of the repair loop's actions |
| `local_fix.py` | the local fix actions (plane edit → vertex re-solve) |
| `footprint_fix.py` | the two position actions: clip to footprint, extend to footprint |
| `region_render.py` | pictures of the mesh with the region marked |
| `calibrate.py` | GT-free sub-scores of pipeline and GT meshes, no LLM |
| `valid.py` | valid surfaces in the DSM: per-surface test, q_valid, finder, keep rule, proposals |
| `roofmap.py` | 2.5D roof map of a mesh: cut a part, re-plane a surface, rebuild the closed solid |

## Input and output

Queue entry (`examples/queue/*.json`): `id`, `footprint` ([[x, y], …] in metres),
`ground_z`, `height_m` and `height_source` (prediction or LoD1),
`refs.roof_image` (path, relative to the queue directory), optional `dsm_samples`
([[x, y, z], …], only where a 3D reference exists),
`attempts` (per route: `reasons`, `failed_checks`, or a `mesh_path` to re-gate).

Run directory: `<id>/steps.jsonl` (prompt, raw output, parsed action, mesh path,
gate report, hints, seconds), `<id>/step_NN.obj` and `.png`, `<id>/outcome.json`, `results.jsonl`,
`summary.json` (rescue rate, steps, rescue by prior failure type).

Outcomes: `accepted`; `human_review` (`stopped_by` = `give_up` or `budget`);
`unrecoverable` (bad queue entry, building already passed, or LLM endpoint down).

## Placeholders to replace

- **Gate:** topology (watertight, manifold, 256 faces) plus one similarity score.
  The topology checks are real. The score is BMQI against the GT mesh (`--scorer
  bmqi`) or the placeholder height score (`--scorer stub`, **not BRICE**). Neither
  is BRICE against the roof image; scoring against GT is an evaluation set-up, not
  something production has. Wrap the real pipeline gate in a class with
  `evaluate(mesh, building) -> GateReport` when it exists.
- **Thresholds:** `bmqi_min` and `brice_min` in `config.py` are guesses.
- **Guidance:** `guidance.md` has TBD sections for the guideline criteria.
- **Build format:** option (a), parametric parts. Parts are separate closed
  shells with no boolean union; gable and hip need a 4-vertex footprint.
- **Budget:** N = 5 steps, T = 10 minutes.
