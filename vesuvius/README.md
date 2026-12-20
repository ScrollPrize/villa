# vesuvius
From [Vesuvius Challenge](https://scrollprize.org), a Python library for : 
- Accessing CT data of Herculaneum Scrolls
- Training 2d or 3d semantic segmentation models, with support for multi-task and multi-class
- Training 2d or 3d models on regression tasks
- Inferring with models trained with the trainers provided in the package or with pretrained nnUNetv2 models
  - Inference can be performed on remote data (http, s3) stored as Zarr arrays
- Rendering .obj segments with local or remote data
- Voxelizing tifxyz surfaces for use as 3d labels
- Preprocessing labels of fiber-like structures
- Interactive labeling and model training through a Napari based trainer
- Proofreading large arrays of image/label pairs and saving approved chunks
- Computing structure tensors on large Zarr arrays, and deriving eigenvalues and eigenvectors from them

`vesuvius` also comes prepackaged with: 
- extensive data augmentation
- Dataset orchestrator with streaming adapters for image (tif/png/jpg), zarr, and napari-backed sources

_this package is in active development_


### Entrypoints: 

| Name                          | Script                             | Description                                                                                                                                                                                               |
| ----------------------------- | ---------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `vc_wgraph` | `wgraph` | [imports fibers, extracts constraints and runs reusable winding-graph stages](docs/wgraph.md) with named profiles or JSON settings and input/output overrides |
| `vesuvius.predict`            | `models.run.inference`             | outputs logits from a pretrained nnUNet-v2 model or one trained within the Vesuvius training framework; currently only works on Zarr data and can be fully distributed with `--num_parts` and `--part_id` |
| `vesuvius.blend_logits`       | `models.run.blending`              | blends the logits from `vesuvius.predict` using Gaussian blending                                                                                                                                         |
| `vesuvius.finalize_outputs`   | `models.run.finalize_outputs`      | performs softmax / argmax / none on the blended array and writes a final `uint8` volume                                                                                                                   |
| `vesuvius.fiber_spline_generator` | `fiber_spline_generator.cli`       | [predicts fibers](docs/fiber_spline_generator.md) in a zone of a Zarr volume and writes their polylines in a fiber object store (`.vcobj`) for VC3D                                                       |
| `vesuvius.compute_st`         | `structure_tensor.run_create_st`   | computes structure tensors on input data and derives eigen-values/vectors                                                                                                                                 |
| `vesuvius.napari_trainer`     | `napari_trainer.main_window`       | launches a Napari window for interactive training and inference                                                                                                                                           |
| `vesuvius.voxelize_obj`       | `label_processing.voxelize_objs`     | voxelizes tifxyz surfaces with bicubic interpolation into OME-Zarr pyramids or TIFF stacks |
| `vesuvius.refine_labels`      | `label_processing.refine_labels`  | refines surface or fibre labels with a custom Frangi-based filter                                                                                                                                         |
| `vesuvius.train`              | `models.training.train`            | main entry point for training models                                                                                                                                                                      |
| `vesuvius.blend_and_finalize` | `models.run.blending`              | fused `vesuvius.blend_logits` + `vesuvius.finalize_outputs` in a single pass |
| `vesuvius.find_patches`       | `models.preprocessing.patches.cli` | scans a Zarr dataset and writes the valid-patch cache used by training |




### Tifxyz voxelization

The historical `vesuvius.voxelize_obj` command now accepts a tifxyz directory
(`x.tif`, `y.tif`, `z.tif`, `meta.json`) or a folder of those directories.
Use `--recursive` to include nested directories. It reads geometry and optional
masks with `vc_reader.tifxyz`, sampling bicubic patches without triangulation.
Use a current `vc_reader` build with `Surface.points_at(..., tangents=True)`.

```bash
python -m vesuvius.label_processing.voxelize_objs /data/surfaces \
  --spatial-shape 1000 2000 2000 --output_path labels.zarr --num_workers 4
```

`--format tifs` writes a complete TIFF stack. Existing affine, normals, surface
frame, dtype and chunk options remain available; output filename defaults retain
their historical `mesh_` prefix. Normals and frames use XYZ components, with
increasing stored columns defining `t_u` and increasing rows defining `t_v`.
Frames are orthonormalized from the transformed bicubic derivatives; normals
follow `dP/du × dP/dv`, including under reflections.

Sorted surface paths receive labels 1 through N. Later surfaces win overlaps,
including their normal/frame values. Within each surface, the nearest sampled
point to the voxel centre wins, with deterministic ties. Points round to the
nearest voxel, with half ties upward. Sampling density is estimated from the
longest transformed grid edge along each axis, targeting quarter-voxel spacing.
This approximates coverage and can miss small corner intersections; it is not an
exact patch/voxel intersection. Invalid patches and out-of-volume points are
discarded. UV metadata scale does not rescale XYZ coordinates. Surface grids and
sparse voxel results must fit in memory; interpolation queries are batched.

Regression checks use synthetic planes, curved patches, masks and affines:
`python -m pytest tests/test_voxelize_tifxyz.py` from `vesuvius/`.

## 📓 Introductory notebooks
To get started, we recommend these notebooks that jump right in:

1. 📊 [Scroll Data Access](https://colab.research.google.com/github/ScrollPrize/villa/blob/main/vesuvius/src/vesuvius/examples/notebooks/example1_data_access.ipynb): an introduction to accessing scroll data using a few lines of Python!

2. ✒️ [Ink Detection](https://colab.research.google.com/github/ScrollPrize/villa/blob/main/vesuvius/src/vesuvius/examples/notebooks/example2_ink_detection.ipynb): load and visualize segments with ink labels, and train models to detect ink in CT.

3. 🧩 [Volumetric instance segmentation cubes](https://colab.research.google.com/github/ScrollPrize/villa/blob/main/vesuvius/src/vesuvius/examples/notebooks/example3_cubes_bootstrap.ipynb): how to access instance-annotated cubes with the `Cube` class, used for volumetric segmentation approaches.

## `vesuvius` does:
- **Data retrieval**: Fetches volumetric scroll data, surface volumes of scroll segments, and annotated volumetric instance segmentation labels. Remote repositories and local files are supported.
- **Data listing**: Lists the available data on [our data server](https://dl.ash2txt.org).
- **Data caching**: Caches fetched data to improve performance when accessing remote repositories.
- **Normalization**: Provides options to normalize data values.
- **Multiresolution**: Accesses and manages data at multiple image resolutions.

## `vesuvius` doesn't do:
- **Remote data modification**: The read-only library does not support modifying the original data.
- **Complex analysis**: While it provides access to data, it does not include built-in tools for complex data analysis or visualization.

## Installation

`vesuvius` on `main` requires Python 3.14 and reads data through `vc-reader`,
which is built from this monorepo (it is not on PyPI yet). The first two notebooks
above need only `vc-reader` (CPU-only build):
```sh
$ pip install "vc-reader @ git+https://github.com/ScrollPrize/villa.git#subdirectory=vc_reader" \
    --config-settings=cmake.define.VC_READER_ENABLE_CUDA=OFF
```
`vc-reader` needs its native libraries first (Ubuntu/Debian: `libblosc-dev libblosc2-dev
libboost-dev libconcurrentqueue-dev libzstd-dev liblz4-dev libsqlite3-dev nlohmann-json3-dev
libcurl4-openssl-dev zlib1g-dev libtiff-dev libpng-dev libjpeg-dev pkg-config`). With
`vc-reader` installed, install `vesuvius` from the monorepo:
```sh
$ pip install "vesuvius[volume-only] @ git+https://github.com/ScrollPrize/villa.git#subdirectory=vesuvius"
```
The `vesuvius` release on PyPI (0.2.x) predates the `vc-reader` migration and has a
different API.

For monorepo development, `uv sync --extra models`, `uv sync --extra all`, and
`uv sync --all-extras` build the local `volume-cartographer` and `vc-object-store`
Python bindings from C++ source. Install their [native build prerequisites](../volume-cartographer/README.md#python-source-builds)
first, including **Qt6 Core development files** (`qt6-base-dev` on Ubuntu/Debian,
`qt` in Homebrew), even for headless use. `uv` does not install these system
libraries. This requirement does not apply to the base `vesuvius` installation
shown above.

To run the neural Copy script (`vesuvius.neural_tracing.inference.infer_rowcol_triplet_wraps`)
without building `volume-cartographer` (for example on Windows), skip that package:
`uv sync --frozen --extra models --no-install-package volume-cartographer`. The script then
reads the volume with zarr-python and keeps no disk chunk cache (`--volume-cache-dir` and
`--volume-chunk-cache-gb` are not used). Without uv's monorepo sources, `vesuvius[models]`
does not resolve, because `volume-cartographer` is not on PyPI.

### AMD GPUs (ROCm)

Ink detection training and inference run on AMD GPUs with the ROCm build of PyTorch. Tested on a Radeon
RX 7900 XTX (24 GB) under WSL2, Ubuntu 24.04, ROCm 7.2, `torch 2.12.1+rocm7.2`.

`uv.lock` pins the CUDA build of PyTorch. Install everything else from the lock, then the ROCm wheels on top:

```sh
EXCLUDE=$(grep -E '^name = "(nvidia-[a-z0-9-]+|cuda-[a-z0-9-]+|triton)"' uv.lock \
          | sed -E 's/name = "(.*)"/--no-install-package \1/' | sort -u | tr '\n' ' ')
uv sync --frozen --extra models --no-install-package torch --no-install-package torchvision $EXCLUDE
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/rocm7.2 \
  "torch==2.12.1+rocm7.2" "torchvision==0.27.1+rocm7.2"
.venv/bin/python -c 'import torch; print(torch.version.hip, torch.cuda.is_available())'
```

- Give the PyTorch index alone (`--index-url`). With PyPI as an extra index, uv stops at PyPI's `torch`,
  which has no `+rocm7.2` build, and reports no solution.
- Run scripts with `uv run --no-sync ...` or `.venv/bin/python -m ...`. A plain `uv run` re-syncs the
  environment and puts the CUDA wheels back.
- `vc-reader` builds without CUDA: CMake turns its CUDA parts off when no CUDA compiler is found.
- Windows: use WSL2. AMD's native Windows ROCm wheels stop at Python 3.12, and `vesuvius` needs 3.14.
- WSL2: install AMD's `rocdxg` bridge from the same ROCm generation as the wheel (`rocdxg-roct` 1.2.0 for
  ROCm 7.2; a newer bridge writes past the runtime's buffers), and set `HSA_ENABLE_DXG_DETECTION=1` (without it
  `torch.cuda.is_available()` is `False`) and `HSA_TOOLS_DISABLE_REGISTER=1` (without it the bundled profiler
  finds no KFD node and aborts the process at the first GPU call).

On ROCm, large stride-1 3D convolutions are split into depth slabs (see
`vesuvius.models.utilities.rocm_conv3d`): MIOpen otherwise picks a very slow algorithm for some of them, such
as the full-resolution decoder convolution of the ink U-Net. Set `VESUVIUS_ROCM_NATIVE_CONV3D=1` to turn this
off.

## Data licence

Using the data that `vesuvius` reads means agreeing to these terms:

All Vesuvius Challenge datasets are released under CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/legalcode.txt), except Scrolls 1–4 and Fragments 1–6, which are bound by the following terms:

By registering for downloads from the EduceLab-Scrolls Dataset and Vesuvius Challenge Discord Server, I agree to license the data from Vesuvius Challenge* under the following licensing terms:
- I agree that all points below apply to both the EduceLab-Scrolls Dataset downloaded from our webserver, as well as any data (e.g. text, pictures, code) downloaded from the Vesuvius Challenge Discord Server.
- I will not redistribute the data without the written approval of Vesuvius Challenge (if I am working in a team, every team member will sign this form separately).
Vesuvius Challenge reserves the right to use in any way, including in an academic or other publication, all submissions or results produced from this dataset.
- I will not make public (outside of Discord) any revelation of hidden text (or associated code) without the written approval of Vesuvius Challenge.
- I agree all publications and presentations resulting from any use of the EduceLab-Scrolls Dataset must cite use of the EduceLab-Scrolls Dataset as follows:
- In any published abstract, I will cite "EduceLab-Scrolls" as the source of the data in the abstract.
- In any published manuscripts using data from EduceLab-Scrolls, I will reference the following paper: Parsons, S., Parker, C. S., Chapman, C., Hayashida, M., & Seales, W. B. (2023). EduceLab-Scrolls: Verifiable Recovery of Text from Herculaneum Papyri using X-ray CT. ArXiv [Cs.CV]. https://doi.org/10.48550/arXiv.2304.02084.
- I will include language similar to the following in the methods section of my manuscripts in order to accurately acknowledge the data source: "Data used in the preparation of this article were obtained from the EduceLab-Scrolls dataset [above citation]."
- I understand that all submissions will be reviewed by the Vesuvius Challenge Review Team, and that prizes will be awarded as the sole discretion of Vesuvius Challenge.
When I post or upload data in Discord (e.g. text, pictures, code), I agree to license it to other participants under these same terms.

* All EduceLab-Scrolls data is copyrighted by EduceLab/The University of Kentucky. Permission to use the data linked herein according to the terms outlined above is granted to Vesuvius Challenge.

___
**Note:** 

The model framework utilized by `vesuvius` is _heavily_ inspired by [nnUNetv2](https://github.com/MIC-DKFZ/nnUNet). The default configuration will use the same blocks and construct the same encoders/decoders as the default nnUNetv2 ResEncUNet. As such, a significant portion of the code from the nnUNetv2 repository is duplicated here, with modifications to enable multi-task support with dynamic decoder branches, as well as other data formats. 

Training augmentations come from `vc_reader.transforms`.

Copying the modules directly into `vesuvius` was a choice of end-user friendliness, as we were using highly modified branches of both libraries, which created conflicts if an end user were to attempt to run any of our models.

_**Detailed documentation for training and inference are located in [the docs folder](docs)**_
___


### Napari based training

1. Run `vesuvius.napari_trainer`
2. Add an image to the viewer
3. Add a label layer, with the suffix as the name of your target (ex : `32_ink`)
4. Optionally, add a label layer with the suffix `_mask` (ex : `32_mask`)
5. Set your training configuration and hit `run training`
6. Infer on the same layer, or another by importing an image, selecting it in the inference widget, and hitting `Run Inference`


![alt text](docs/images/napari_trainer.png)

___

### Proofreading labels

1. The proofreader is no longer a `vesuvius` entrypoint; it lives in [`segmentation/vc_proofreader`](../segmentation/vc_proofreader/main.py)
2. Run `python segmentation/vc_proofreader/main.py --config <config.json or config.py>` from the repository root
3. Select your desired patch size and min labeled percentage 
4. Click `run` 
5. Approve patches with `a` or by checking the box
6. Skip patches or continue with `spacebar` or `next pair`
7. Patches are saved in the output dir, and their locations in the .json progress file

![alt text](docs/images/proofreader.png)

### Training with `vesuvius.train`

Supported model types:
- Single task, single class semantic segmentation / regression
- Single task, multi-class semantic segmentation / regression
- Multi-task, single-class semantic segmentation / regression
- Multi-task, multi-class semantic segmentation / regression

By default, when provided with a single channel (binary) input label, the model will output 2 channels (fg/bg), but can adapt to any number of input channels.

**Place your data in the following format:** 
```
data/
  images/
    volume1.zarr (or .tif, .png, .jpg)
    volume2.zarr
  labels/
    volume1_ink.zarr (or tif, .png, .jpg) 
    volume1_hz_fiber.zarr ( if you want an additional task for the same volume )
    volume2_ink.zarr
   ```
**Begin training with:**
```bash
 vesuvius.train -i /path/to/data --batch-size 4 --patch-size 128,128,128 --model-name /path/to/save/checkpoints --config-path /vesuvius/models/configuration/multi-task_config.yaml
```
There are a number of other optional parameters, which you can find with `--help`

When this command is run: 
- a ConfigManager class will be instantiated, which will take the arguments given and the configuration file, and store these as properties.
- The trainer class will execute its class method `__build_model`, which will create an instance of `NetworkFromConfig`
- `NetworkFromConfig` will dynamically determine the number of pooling operations, stages, feature map sizes, operation dimensionality, and other specified parameters
- The trainer class will execute its `_configure_dataset` method, instantiating the `DatasetOrchestrator` with the adapter that matches `data_format`
- The trainer class will execute the rest of the setup required for training, through the following additional class methods:
  - `_build_loss`
  - `_get_optimizer`
  - `_get_scheduler`
  - `_get_scaler`
  - `_configure_dataloaders`

- The training loop will begin

Training will output the current losses in the `tqdm` progress bar, and will save a "debug" png or gif (depending on dimensionality) in the checkpoint directory. 

By default, the last 10 checkpoints are saved. This is not a smart way to do it, and will be changed to just store the last 3 + last 2 best validation. 

Training will run for 1,000 epochs by default, with 200 batches/epoch. This can be modified through the configuration file, which can be optionally provided to `vesuvius.train`, and some examples are provided in the [models folder](src/vesuvius/models/configuration/)

### Rendering and Flattening objs
Documentation is provided in [the rendering folder](src/vesuvius/rendering/README.md)
