# vc_notebook: experiment notebooks

A pure-Python package on [vc_reader](../../vc_reader/README.md), which provides its TIFF and PNG codecs.

Use one folder per hypothesis. The viewer reads Jupyter v4 files, Markdown and images from disk.
It displays saved code and outputs without a kernel. Save in your editor or Jupyter to refresh an
open page. The service binds to the IPv4 loopback address and has no write or execution endpoint.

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

Without `--allow-exec`, the server remains strictly read-only (`POST` returns `501`). When enabled,
the server discovers local `.venv`/`venv` interpreters and registered Jupyter kernelspecs, runs
environments with `ipykernel` through a full Jupyter kernel (falling back to a stateful Python
worker otherwise), persists cell outputs atomically back into `.ipynb`, and enforces loopback
`Host`, loopback `Origin`, and a per-startup CSRF token (`X-VC-Token`).

Open [the index](http://127.0.0.1:8624/notebook). The reader links to the comparison viewer and
back to the selected experiment. The server polls for saved changes while the page is visible.
Any explicitly registered extension runs with access to the same local server. Use a dedicated
study directory containing only files you intend to share with the browser.

## Organize a study

```text
study/
  NOTEBOOK.ipynb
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

For large slices, `save_image(..., pyramid=True)` appends 2 x 2 box-averaged reduced-resolution
pages down to 2048 pixels, which the viewer reads for overviews and coarse tiles. `to_uint16`
quantizes a float slice explicitly and returns the `scale` and `offset` to record with it; the
viewer then shows physical units. The calibration is stored in the first page's ImageDescription
as `{"vc_tomography": {"scale": s, "offset": o}}`.

Writing, header checks and reads go through vc_reader (`images.write_tiff` with `overviews`,
`images.tiff_pages`, level selection on `images.open`'s source). It needs a vc_reader with those;
rebuild an older one.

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
