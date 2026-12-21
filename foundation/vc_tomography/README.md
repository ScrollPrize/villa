# vc_tomography

vc_tomography reconstructs volumes from the raw projections of synchrotron X-ray scans. It reads the detector's
frames and the acquisition record directly, measures the scan's geometry and intensity from the frames, and
writes slices or OME-Zarr volumes.

It is a C++20 library with Python bindings (nanobind). Every image operation has a CPU implementation
(OpenMP, FFTW) and a CUDA implementation (cuFFT) that agree; the exceptions (such as the CUDA gridrec, which is not
bit-reproducible between runs) are noted in [Reconstructing a scan](docs/reconstruction.md). Calibration uses Ceres.

The [3D projector](docs/projector.md) predicts individual detector measurements in the recorded geometry.
Its matched transpose supports iterative volume reconstruction, bounded geometry refinement and prediction
tests on withheld frames, from both C++ and Python. The [joint reconstruction API](docs/projector.md#reconstruct-a-shared-volume-from-different-scans)
fits one volume to registered scans with different detector pitches, trajectories and weights.
For a compact continuous model, [fit anisotropic 3D Gaussians](docs/projector.md#fit-a-continuous-gaussian-volume)
directly to calibrated measurements and check the fit on excluded exposures.
The [persistent Gaussian field](docs/projector.md#persistent-sampled-gaussian-fields)
keeps parameters and optimizer state on the CPU or GPU across updates. It accepts
custom loss gradients and supports independent amplitude and geometry updates.
A [directional total-variation penalty](docs/projector.md#smooth-along-sheets-not-across-them) smooths a voxel
volume along its local layering and only weakly across it.
For nearly parallel beams, opt into [Fourier projection](docs/projector.md#fourier-projection-for-nearly-parallel-beams)
or [a calibrated single-pass estimate](docs/projector.md#a-calibrated-single-pass-estimate).
The direct estimator can [balance two scans by prediction error](docs/projector.md#balance-the-two-scans-by-prediction-error),
[split a filter across detector rows and Fourier lines](docs/projector.md#split-the-filter-across-detector-rows-and-fourier-lines)
and optionally [correct the remaining sparse detector error](docs/projector.md#correct-the-remaining-sparse-detector-error).
For the dense starting volume, the mosaic canvas also supports
[Fourier backprojection of calibrated parallel rows](docs/projector.md#fourier-backprojection-of-a-dense-starting-slice).

## Scans it can reconstruct

| Scan | Source format | Reconstructed as |
|---|---|---|
| ESRF BM18 helical pair (`HA` + `TA`): two helical scans of one sample, the rotation stage moved sideways between them to cover a field wider than the detector | BLISS master (`.h5`) with plain or JPEG 2000 frames | one merged volume |
| ESRF BM18 multi-column scan (`HA`, `TA`, `TA2`, `TA3`, ...): more scans moved sideways in the same way | BLISS master | one merged volume |
| Diamond I12 grid: circular (non-helical) scans at several positions across the beam and several heights | NeXus NXtomo (`.nxs`, written by GDA) | one merged volume |
| ESRF BM18 mosaic: helical scans of one sample at different positions on the rotation stage (tiles) | BLISS master | each tile on its own, or all tiles as one slice by exposure-weighted whole-canvas FBP |

Frames can also be read at 1/2, 1/4 or 1/8 resolution, either from the JPEG 2000 files directly or from a
projection store (a multiscale Zarr copy of the frames).

Scans can be read straight from a [public S3 bucket](docs/reconstruction.md#reading-the-scans-from-a-public-s3-bucket).
Use a [shared projection cache](docs/projection_cache.md) to reuse detector ranges across calibration,
reconstruction and separate experiments. Existing sparse mirrors and processed projection strips can be
indexed in place. Without a cache, a run keeps temporary frame files only while later slices still need them.

## Apps

| Command | What it does |
|---|---|
| `vc_tomography_calibration` | Calibrates an acquisition: `geometry` measures the detector distortion and the position of every scan, `intensity` reduces darks and flats and builds the weight maps, `reference` measures where a coarser scan of the whole sample stands against a mosaic, `check-record` checks the acquisition record against itself and the frames. |
| `vc_tomography_reconstruct` | Reconstructs single slices or a range of slices to TIFF or OME-Zarr. |
| `vc_tomography_composite` | Renders max and mean composites along a tifxyz surface, from a reconstructed volume or directly from the projections. |
| `vc_tomography_download_projections` | Downloads the frames for a slab of a scan, optionally at reduced resolution, optionally straight into a projection store. |
| `vc_tomography_projections_zarr` | Combines downloaded reduced-resolution copies into one multiscale projection store. |
| `vc_tomography_notebook` | Checks experiment images and serves saved Jupyter notebooks, Markdown and linked CT comparisons locally. The viewer uses the `notebook` extra. |
| `python -m vc_tomography.fetch_band` | Fetches a thin band of slices at full resolution over SFTP, as a sparse mirror of the scans' raw data (only the frame chunks holding the band's rows; of plain, uncompressed frames only those rows). |

`networks/denoising/` holds a Noise2Inverse denoiser for reconstructed volumes (needs the `denoise` extra; see
[Denoising](docs/denoising.md)). `evaluation/` holds scripts that compare reconstruction methods and
measure resolution.

## Documentation

- [Building and testing](docs/build.md)
- [Reconstructing a scan](docs/reconstruction.md)
- [Calibration and alignment](docs/calibration.md)
- [3D projection and geometry refinement](docs/projector.md)
- [Experiment notebooks, CT controls and lossless image storage](docs/notebook.md)
- [Denoising](docs/denoising.md)
- Worked examples, one real scan each, as standalone HTML pages (open them in a browser): [helical pair](docs/explained/helical_pair.html),
  [multi-column scan](docs/explained/multi_column.html), [I12 grid](docs/explained/i12_grid.html), [mosaic](docs/explained/mosaic.html)
