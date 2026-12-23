# vc_notebook: experiment notebooks

A pure-Python package on [vc_reader](../../vc_reader/README.md), which provides its TIFF and PNG codecs.

Use one folder per hypothesis. The viewer reads Jupyter v4 files, Markdown and images from disk.
It displays saved code and outputs without a kernel. Save in your editor or Jupyter to refresh an
open page. The service binds to the IPv4 loopback address and has no write or execution endpoint by default.

## Run

Install it beside vc_reader, for example as vc_tomography's `notebook` extra, or with
`uv pip install -e foundation/vc_notebook`. Both commands also work as `vc_notebook`, and in
vc_tomography's environment as `python -m vc_tomography.notebook` or `vc_tomography_notebook`.

```sh
python -m vc_notebook ./study --check
python -m vc_notebook ./study --port 8624
```

To enable opt-in cell execution in the notebook reader using local Python/Jupyter environments,
pass `--allow-exec` (and optionally `--python [LABEL=]PATH` for extra interpreters):

```sh
python -m vc_notebook ./study --port 8624 --allow-exec
```

Give `ssh://[user@]host/path/to/python` to run cells on another machine:

```sh
python -m vc_notebook ./study --allow-exec --python "GPU=ssh://me@gpubox/home/me/venv/bin/python"
```

The path may name a script that sets up variables and ends in `exec python "$@"`. The machine needs Python and a
login without a password. Cells start in its home directory, and the notebook and its outputs stay here.

The environment bar stays above the page as it scrolls. Each code cell has **Run** and **From here**, and a wheel
turns at the running cell and at the closed sections around it. Output appears while the cell runs, **Stop** interrupts the cell and
keeps the variables, and **Restart** ends the kernel. Below the source the reader shows where the cell ran, when and
for how long, and marks a cell that was edited since. To run a whole notebook in a new kernel without a browser:

```sh
python -m vc_notebook ./study --run EXPERIMENT --env GPU --python "GPU=ssh://me@gpubox/home/me/venv/bin/python"
```

`EXPERIMENT` is an experiment's ID or the notebook's path in the study. The command stops at the first cell that
fails and exits with status 1.

The kernels run in a process of their own, so they outlive the viewer: close or restart it and the next viewer of the
same study shows the running cell again. The process ends after ten minutes without a kernel. `--stop-kernels` ends the
kernels first, which is also how they get the code of a newer `vc_notebook`. Closing the viewer does not free the memory
that a kernel holds; **Restart** does.

### Functions for cells

Every kernel, also on another machine, has these functions. The other machine does not need `vc_notebook`.

| Function | What it does |
| --- | --- |
| `display(value, ...)` | Shows figures, images, tables and anything else. Figures left open in pyplot appear by themselves. |
| `markdown(text)` | Shows Markdown. |
| `table(rows, columns=None, digits=4)` | Shows a table: from a list of dicts or of lists, a dict with one row per key, a 2-D array or a pandas table. `columns` picks and orders the columns, or names those of plain lists, and `{"key": "Heading"}` renames them. Numbers are right-aligned, with `digits` significant digits. |
| `check(label, value, low, high)` | Shows green if the value, or every value of an array, lies within the limits, and red if not. Without limits the value itself must be true. A failure stops the cells that follow, unless `stop=False`. |
| `publish_image("images/a.tif", array)` | Saves an array with `save_image`, whose `pixel_um`, `pyramid`, `scale` and `offset` it takes. A `uint8` array may also go to `images/` or `previews/` as PNG. |
| `publish_file("results/a.json", value)` | Saves text, bytes, a list or dict as JSON, or the file that a `pathlib.Path` names. |
| `publish_comparison(id, label, images, window=..., regions=...)` | Shows published images side by side in the viewer: writes `results/ID.json` and enters it in the notebook. The same ID replaces the comparison. |
| `gpu(free_gb)` | Waits for the GPU of the machine the cell runs on, see below. |

```python
gpu(20)
volume = reconstruct(scan)
check("noise over expected", noise(volume), .9, 1.1)
table([{"method": "FBP", "error": .1234}, {"method": "fit", "error": .0987}])
publish_image("images/01-fbp.tif", volume[0], pixel_um=2.4)
publish_comparison("fbp", "FBP", ["images/01-fbp.tif"], window={"level": .1, "width": .4})
```

Files are copied to the notebook's folder on the viewer's machine. Only `images/`, `previews/` and `results/` can be written.

`gpu(free_gb)` takes a turn, which the cell keeps until it ends, and then waits until that much memory is free. It says what it
is waiting for, and **Stop** ends the wait. Jobs outside notebooks join the same queue through `cells.py`, which needs only Python:

```sh
python src/vc_notebook/cells.py --free 20 -- python train.py
```

A job that does neither is seen only by the memory it holds, and can still take memory after the turn began. Memory that a
kernel keeps after its cell counts as used for everyone else.

Without `--allow-exec` or `--votes` (see [Blind voting](#blind-voting)), the server remains strictly
read-only (`POST` returns `501`). With `--allow-exec`,
the server discovers local `.venv`/`venv` interpreters and registered Jupyter kernelspecs, runs
environments with `ipykernel` through a full Jupyter kernel (falling back to a stateful Python
worker otherwise), persists cell outputs atomically back into `.ipynb`, and enforces loopback
`Host`, loopback `Origin`, and a per-startup CSRF token (`X-VC-Token`).

The **Edit** button at the top right of every page then edits it in place: each cell of a notebook, or each
section of a Markdown file, becomes a text box that saves as you type. The same button, now **Done**, shows the
finished page. Drag a block by its handle (or press ↑ or ↓ on it) to move it, click ✕ to delete it, and **+ Text** or
**+ Code** to add one. A deletion can be undone until you click **Done**. Notebook cells cannot be moved, added or
deleted while cells run. Outputs are kept, and a cell or file that was changed elsewhere in the meantime is not overwritten.

Open [the index](http://127.0.0.1:8624/notebook). The reader links to the comparison viewer and
back to the selected experiment. The server polls for saved changes while the page is visible.
Any explicitly registered extension runs with access to the same local server. Use a dedicated
study directory containing only files you intend to share with the browser.

## Organize a study

```text
study/
  NOTEBOOK.ipynb
  conclusions/                   finished answers, listed on the Conclusions tab
  notes/                         supporting Markdown and notebooks
  scripts/                       shared source linked from cells
  experiments/
    reconstruction/
      2026-01-04_1400_filter/
        experiment.ipynb
        images/                  quantitative slices or standalone illustrations
        previews/                windowed PNGs for embedding in prose
        results/                 CSV and JSON, including optional comparison definitions
        data/                    private inputs, excluded from discovery
    calibration/
      2026-01-05_0930_geometry/
        experiment.ipynb
```

Use `experiments/<family>/<experiment>/` to group studies by family. The folder name supplies
the family. Keep the family directory itself free of pages and images. Discovery stops at a
published experiment and never treats its subdirectories as additional experiments. The flat
`experiments/<experiment>/` layout still works, including alongside family folders.

When families are present, [the index](http://127.0.0.1:8624/notebook) lists the experiments
within each family, newest first. Search across families or bookmark a filtered view such as
[`reconstruction`](http://127.0.0.1:8624/notebook?family=reconstruction). Select a title to read
the notebook, or the comparison count to open its images. **Read index notebook** opens the
saved top-level document. The family link in a reader or viewer returns to that family.

Set a collection title with `metadata.vc_tomography.title` in `NOTEBOOK.ipynb`. (The metadata
key keeps the name of the package the viewer started in, so published notebooks stay valid.) Give each
experiment a stable `metadata.vc_tomography.id` to keep its reader and comparison URLs when
moving folders. The server also resolves old flat file links for unique directory names.
Update relative links and analysis paths in the saved notebooks for use outside the server.

Link the experiment from the top notebook with a relative Markdown link such as
`[Filter comparison](experiments/reconstruction/2026-01-04_1400_filter/experiment.ipynb)`.
State the question, conditions, inputs and interpretation. Introduce each code cell with its
purpose, preserve its output, and link the CSV or JSON used in the analysis. The reader supports
syntax highlighting, tables, raster attachments, text, errors and saved plots. Raw HTML and
JavaScript outputs cannot run. For inline images, use relative links to PNGs.

To show only a summary when a notebook opens, make `## Summary` the first level-two heading.
Start each later section with `##` at the beginning of a Markdown cell. Use `###` at the
start of a cell for a nested section. The reader collapses these groups, including their
code and outputs. Heading links open the relevant groups. An open page keeps its expanded
sections when the notebook is saved. The same headings work within a Markdown file.

Set `metadata.vc_tomography.require_summary` to `true` in the study's top notebook to require
a four-part summary on every published page, including the index and Markdown notes, but not on
pages under `conclusions/`.
`--check` then requires the following opening in the first Markdown cell or file.
The title is optional. Write each field on one source line and separate paragraphs with blank lines.

```markdown
# Experiment title

## Summary

**Hypothesis.** State the prediction and why it matters.

**Measurement.** Identify the comparison, reference, metric and any decision threshold.

**Result.** Report what changed and by how much.

**Interpretation.** Explain whether the evidence supports the hypothesis and what remains uncertain.
```

For an unfinished test, state which results are missing and what cannot yet be concluded.

A single directory with an `.ipynb`, `.md` or just images works too. Preferred page names in
order are `NOTEBOOK.ipynb`, `experiment.ipynb`, other notebooks, `README.md` and other Markdown.
With no comparison metadata, the viewer groups images by parent directory and sorts file names
lexically. Use a numeric prefix for the tab order. Preview folders never add tabs. Hidden files
and symlinks are skipped. Use a link to a file in `scripts/` to display its source as plain text.

## Image policy

Keep the measurement and the display window separate. The shared writer creates parent
directories and publishes a completed file atomically.

| Purpose | Format | Contract |
| --- | --- | --- |
| Quantitative 2D slice | `.tif` or `.tiff` | One grayscale plane. Preserve the original integer or floating-point dtype. Lossless Zstd with Deflate fallback when Zstd is unavailable. Use a horizontal predictor for integers and a floating-point predictor for floats. Optional reduced-resolution pages (`pyramid=True`) must each halve the one before. |
| Display or figure | `.png` | Explicit uint8 gray, gray with alpha, RGB or RGBA. Use a shared, documented window for images under comparison. |
| Original inputs | `data/` | Keep original files and acquisition metadata intact. No publication rules apply here. |

```python
from pathlib import Path
import numpy as np
from vc_reader import images
import vc_notebook as notebook

folder = Path("study/experiments/reconstruction/2026-01-04_1400_filter")
plane = np.linspace(-0.1, 0.3, 512 * 512, dtype=np.float32).reshape(512, 512)
target = folder / "images" / "01-input.tif"
notebook.save_image(target, plane, pixel_um=8.139)
notebook.check_image(target)
decoded = images.read(target)
assert decoded.shape == plane.shape and decoded.dtype == plane.dtype
assert decoded.tobytes() == plane.tobytes()

# Use the same physical range for every display image in this comparison.
preview = np.round(np.clip((plane + 0.1) / 0.4, 0, 1) * 255).astype(np.uint8)
notebook.save_image(folder / "previews" / "input.png", preview)
notebook.validate(folder)
```

Call `notebook.validate(folder)` before publishing a staged experiment. Use `--check` on the
full study to catch duplicate IDs, invalid image headers, invalid comparisons or missing image
paths. The viewer applies the same image policy during discovery and on file access. Checks
read headers. To verify numerical fidelity, compare the decoded samples to the source as above.
The viewer requests bounded TIFF regions through vc_reader and applies the display window
in the browser. The TIFF download preserves the original sample values.

TIFFs over 4096 pixels on a side must be tiled and have reduced-resolution pages. `save_image` writes
both by itself and refuses `pyramid=False`; `--check` reports files from other writers that lack them.
The viewer still shows such files, slowly.

For smaller slices, `save_image(..., pyramid=True)` appends 2 x 2 box-averaged reduced-resolution
pages down to 2048 pixels, which the viewer reads for overviews and coarse tiles. `to_uint16`
quantizes a float slice explicitly and returns the `scale` and `offset` to record with it; the
viewer then shows physical units. The calibration is stored in the first page's ImageDescription
as `{"vc_tomography": {"scale": s, "offset": o}}`.

Writing, header checks and reads go through vc_reader (`images.write_tiff` with `overviews`,
`images.tiff_pages`, level selection on `images.open`'s source). It needs a vc_reader with those;
rebuild an older one.

### Mark the state of an experiment

`metadata.vc_tomography.state` is one of:

- `active`, `paused`, `archived` or `abandoned`;
- `completed:positive`, when the results support the hypothesis, or `completed:negative`, when they do not;
- `completed`, without an outcome;
- `inconclusive`, when the work is done but the data cannot answer the question.

The experiments page shows it next to the title and filters by it; the filter `completed` includes both outcomes. A server started with `--allow-exec` also changes it: choose a state on the experiments page or
at the top of the experiment, and it is written to the notebook.

### Pass/fail rule

An experiment can hold one rule that judges its published results. Write it before there are results: **Add pass/fail rule** at
the top of the experiment, on a server started with `--allow-exec`, or a code cell with the cell tag `rule`. It is a formula

```python
results["scores"]["fit"]["fidelity"] > 1.1 * results["scores"]["fbp"]["fidelity"]
```

or Python that calls `check`, and passes if every check does:

```python
scores = results["scores"]
check("detail over FBP", scores["fit"]["fidelity"] / scores["fbp"]["fidelity"], low=1.1)
check("brightness at the edge", image("images/02-fit.tif")[:, :32].mean() / image("images/01-fbp.tif")[:, :32].mean(), .98, 1.02)
```

`results["scores"]` is `results/scores.json`, or the rows of `results/scores.csv`. `image`, `np`, `math`, `display` and `markdown`
are there too, and other modules can be imported. The rule runs in the viewer's own Python and sees files, not the variables of
the kernel, so the cells must publish what it needs with `publish_file`.

It is checked after the cells have run without an error, with its **Check** button, or with `--check-rule EXPERIMENT`, which
exits with status 1 unless it passes. The experiments page shows and filters by the verdict. The notebook records when the rule
got its present text and whether there were results by then. A verdict no longer counts once the rule or a file it read has changed.

### Tag an experiment

`metadata.vc_tomography.tags` on an experiment notebook puts tags next to its title on the experiments page.
A tag is a label, or an object with a `label`, a `color` (`gray` by default, `red`, `amber`, `green` or `blue`)
and a `note` that is shown below the title. With `"hide": true` the experiment is left out of the lists until the
**Show** checkbox of the experiments page is ticked. The browser remembers the choice. Links to the experiment keep working.

```json
"tags": ["baseline", {"label": "misleading", "color": "red", "note": "Half of the input is also in the reference.", "hide": true}]
```

The search field finds experiments by the text of their tags and notes.

## Specify the comparison

The optional `metadata.vc_tomography` object on an experiment notebook controls the menu and
tabs. A date with an explicit UTC offset keeps the experiment in place when the file is edited.
Otherwise the viewer uses the last modification time. Each experiment ID must be unique.

```json
{
  "id": "filter",
  "title": "Filter comparison",
  "date": "2026-01-04T14:00:00-06:00",
  "question": "Does filtering preserve the same edges?",
  "comparisons": [
    {
      "id": "slices",
      "label": "Input and filtered slice",
      "window": {"level": 0.1, "width": 0.4, "unit": "cm⁻¹"},
      "regions": [{"id": "edge", "name": "Edge", "box": [256, 256, 128, 128]}],
      "images": [
        {"src": "images/01-input.tif", "label": "Input", "ct": {"pitch": 8.139}},
        {"src": "images/02-filtered.tif", "label": "Filtered", "ct": {"pitch": 8.139}}
      ]
    }
  ]
}
```

The example assumes both slices have been saved. Alternatively, put the comparison body
(`images`, `window`, `regions`, optional `table` and `extensions`) in `results/slices.json` and
use `{"id":"slices","label":"Input and filtered slice","source":"results/slices.json"}`.
All image paths are relative to the experiment directory. Each image may declare a stable `"id"`
(defaulting to the file stem); `vc_notebook --check` rejects duplicate IDs within a comparison,
conflicting labels for the same explicit ID across comparisons, and conflicting explicit IDs on
the same hardlinked file. The viewer shows each image's ID badge on its tab and supports `?image=ID`
URL links. The optional `original` field selects
a separate download, for example the original TIFF behind a PNG. The optional `start` field
selects a one-based tab. A region's box is center x, center y, width and height in comparison
coordinates. By default one unit is one pixel. For registered grids use `size: [width, height]`
and per-image `ct.origin` (top-left x and y), `ct.ratio` (comparison units per pixel) and
`ct.pitch` (µm per pixel). The index notebook can set `home` to an experiment ID and
`start` to `"viewer"` to open its images at `/`. The index always remains at `/notebook`.

### Images from other pages

An image can be a reference to one that another comparison publishes. Nothing is copied. It keeps
that image's label, `ct` grid and other fields unless the entry sets its own:

```json
{"ref": {"experiment": "filter", "run": "slices", "image": "02-filtered"}, "label": "Filtered"}
```

`image` is the image's ID (by default its file stem). The window, `size` and regions are those of the
comparison that holds the reference. A reference must name an image that the other comparison
publishes from its own files, not a further reference.

## Blind voting

`--votes DIR` turns any comparison into a blind test and stores the votes in `DIR`, which should lie
outside the study. The study itself is never written.

```sh
python -m vc_notebook ./study --port 8624 --votes ./study_votes
```

Use **Blind vote** in the comparison viewer, or link to a vote from any page:

```md
[Vote on the slices](/blind?experiment=filter&run=slices)
[Only these two, at the edge](/blind?experiment=filter&run=slices&image=01-input&image=02-filtered&spot=edge)
```

Repeat `image` and `spot` to limit the images and regions. To vote on images of several pages, make
a comparison of references. A comparison can set its own defaults, all optional:

```json
"blind": {"question": "Which slice is sharper?", "images": ["01-input", "02-filtered"], "regions": ["edge"]}
```

Each vote shows two images as 1 and 2, in random order, at the same position, zoom and window.
Press **Space** to switch (or click a tab), **1** or **2** to vote and **S** to skip a pair you can't
tell apart, which is stored as no preference. Voting opens once both images are loaded and seen, and
the next pair loads meanwhile. TIFFs without reduced-resolution pages are averaged on the fly, so that
they look like the others when zoomed out. The server draws among the pairs with
the fewest votes, so every pair is judged once per round, and rotates the regions of each pair.
Names, captions and file paths stay on the server. **Show results** reveals them, with each image's
score and the tally of each pair. Texture file names in `ct` and the file type are not disguised.

The page says when images keep losing and offers to cut them, without naming them. An image qualifies
when a fair coin would do as badly at most 1 time in 20, over its decided votes against the images
still in: no win in 5, 1 in 8, 2 in 11 and so on. Cut images are listed in
`DIR/<experiment>--<run>.cut.json` and marked in the results; their votes are kept, and **Bring them
back** returns them. At least two images always remain.

Votes are appended to `DIR/<experiment>--<run>.csv` with the columns `time`, `image_1`, `image_2`,
`winner` (empty for no preference) and `region` (empty for the whole slice), by image ID. Delete both
files to start over, for example after replacing an image under the same ID.

## Export to share

`--export DIR` writes the study to a new folder. The recipient opens `DIR/index.html` in a browser;
no server or installation is needed. The folder shows notebooks with their code and saved outputs and
the comparison viewer. Cells cannot run and there is no blind voting.

```sh
python -m vc_notebook ./study --export ./share                          # the whole study
python -m vc_notebook ./study --export ./share --family sparse-2p4um    # one family; repeatable
python -m vc_notebook ./study --export ./share --experiment my-id       # one experiment; repeatable
python -m vc_notebook ./study --export ./share --page conclusions/x.md  # one page and the experiments it links to; repeatable
```

On a server started with `--allow-exec`, the **Export** button at the top of each page does the same for the open experiment or page, its
family or the whole study. It writes to a new folder in `STUDY_exports` next to the study, or in `--exports DIR`, and shows the
command's output. An export that is stopped or fails leaves no folder.

`--small` (**Small** in the button's box, which is its default) stores the images as JPEG over 1.5 times their display
window, several times smaller. The level and width sliders still work. Shapes and layers look the same, but the finest
grain changes, so measure on the originals. Images shown without a window and exact integers stay as below.

`--first PAGE` (**Opens on** in the box, for the whole study) is the page that `index.html` opens on, such as a conclusion.

`--threads N` (**Threads** in the box) sets how many CPU cores the export uses. The default is half of them, up to 8.

The study is only read. TIFF values are rounded to steps of 0.0005 in their physical unit (`--step`),
or to 1/500 of the narrowest display window of an image where that is finer; unscaled integers stay
exact. Each error is at most half a step, and the viewer's text states the steps. PNGs are copied
unchanged. `content/data/images.json` lists each image's step and the SHA-256 of its original.

Only published files, scripts linked from exported pages and the pages themselves are included. Links
to anything else become plain text, and prepared `--textures` are left out. The command ends with a
list of home folders, e-mail addresses and private network addresses found in the exported text; it does
not remove them. The page needs a browser from 2023 or later.

## CT controls and extensions

Drag to pan, scroll or pinch to zoom, press **0** to fit, **1–9** or the arrow keys to switch
images, **R** to reset the window and **F** to toggle fullscreen. The camera and window persist
across tabs. PNGs show their saved window. Native TIFFs use level and width. A prepared CT
texture set can also supply display sharpening (**S**) and aligned, native or raw variants.
Use `--textures DIR` only with an existing cache of display textures and tiles.

Register a trusted ES module with `--extension marks=./marks.js`. Enable it per comparison
with `"extensions": {"marks": {"color": "#ffbb44"}}`. The file path comes from the command
line. A notebook can only select an already registered module.

```js
export function mount(api, config) {
    let visible = true;
    const toggle = document.createElement('button');
    toggle.textContent = 'Toggle center';
    toggle.onclick = () => { visible = !visible; api.redraw(); };
    api.controls.append(toggle);
    api.onDraw((ctx, {frame}) => {
        if (!visible) return;
        ctx.fillStyle = config.color;
        ctx.fillRect(frame.w / 2 - 2, frame.h / 2 - 2, 4, 4);
    });
}
```

The extension receives `controls`, `panel`, `canvas`, `regions`, `state()`, `redraw()`,
`choose(zeroBasedIndex)`, `selectRegion(id)` and `replaceImage(index, image)`.
Use `onChange(state => …)`, `onDraw((ctx, state) => …)` and `onKey((key, state) => …)`
to follow the viewer. Return true from a key handler to consume the key.
