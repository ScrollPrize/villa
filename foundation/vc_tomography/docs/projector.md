# 3D projection and geometry refinement

Use `vc_tomography::projection` or `vc_tomography.projector` for measurements in the original detector frame.
Each observation retains its own scan, exposure, detector row and column. A single volume can be observed by
several scans in one [joint calibration](calibration.md). The operator supports rectangular patches, an
individual pixel and disjoint windows of the same shape. It does no turn merging or angle binning.

## Predict a measurement

The following function predicts one flat-fielded measurement from a volume whose attenuation is in
inverse centimetres. Supply the position of the centre of `volume[0,0,0]` and the signed voxel steps in
stored pixels, and a sighting `(scan, stretch, frame, row, col)`. The example uses 2.396 µm pixels.

```python
from pathlib import Path
import numpy as np
from vc_tomography import projector as P

def predict_one(path, masters, volume, origin_xyz, spacing_xyz, sighting):
    acquisition, geometry, gates = P.from_calibration(Path(path).read_text(), masters)
    density = np.ascontiguousarray(volume, dtype=np.float32)
    grid = P.Grid(density.shape, origin_xyz, spacing=spacing_xyz, length_unit=2.396e-4)
    detector = P.Detector([sighting], (1, 1), samples=(2, 2, 3), exposure=gates)
    plan = P.Projector(acquisition, geometry, grid, detector, device="auto")
    return plan.transmission(density)[0, 0, 0]
```

The optional master paths relocate a calibration in its original scan order. Loading the calibration
reads encoder records and checks scan identity, detector shape, pixel size and recorded frame ranges.
A stretch marked as helical requires per-frame axial encoder positions in the master. A turn at
rest can use the recorded fixed motor position.
It needs no projection intensities. For a synthetic acquisition, pass the same acquisition and
parameter dictionaries as `vc_tomography.geometry.rays`. `P.rays(acquisition, geometry, sightings)`
returns the instantaneous 3D point and direction for every sighting, with shape `(N, 2, 3)`.

* All indices are zero based. Scan and stretch index the calibration layout. Frame is local to
  that stretch. The stretch's `index` field selects a series in the raw master and can differ from
  its position in the layout.
* Volume shape is `(Z, Y, X)`. Origin and spacing are `(X, Y, Z)` in the calibrated sample frame.
  At zero encoder angle a ray goes along positive Y towards the source and increasing detector column
  goes along positive X. Increasing detector row goes along positive Z before roll and tilt.
  Account for the sign of each array axis when using an existing reconstruction.
* To fit one geometry at separated heights, use `Grid(..., slab_origins=[z0, z1, ...])`. Pack
  equal-depth slabs consecutively along array Z. For example, shape `(48, 512, 512)` and three
  origins describe three 16-plane slabs. Each origin is the physical Z coordinate of a first plane
  in stored pixels. The first equals `origin[2]`. The rest follow the sign of `spacing[2]` without
  overlap. Gaps are empty. The projector integrates through every slab intersected by a ray before
  exponentiating for transmission. Allow enough margin around each band of measured rows to include
  the full path through the sample. A gap cutting through the sample along a measured ray biases
  the prediction.
* Detector data are `(window, row, column)`. Row and column in a sighting give the centre of the
  first sample. `step=(row_step, col_step)` gives the bin size and spacing. For 2 by 4 binning
  beginning at the detector edge, start at `(0.5, 1.5)` and use `step=(2, 4)`.
* `samples=(row, column, time)` selects midpoint quadrature within each bin and exposure.
  The default `(1, 1, 1)` is one ray at the centre time. Use at least two time samples to
  integrate over the shutter gate. Each supplied gate is a fraction of a frame period for one scan.
  The loader uses the median valid exposure duration from the master, or zero if unavailable.
  For binned data use one sample per original row to include each row's own timing.
* `forward` averages line integrals. `adjoint` applies its transpose with the same quadrature.
  `transmission` averages the exponential of each **negative** integral, which can differ from
  exponentiating the mean. It predicts contact-plane intensity relative to an open beam.
  Dark level, gain, scatter and noise require separate modelling or preprocessing.
  `predict` returns both quantities as `(line_integrals, transmission)` in one traversal.
  Supply attenuation per stored pixel with `length_unit=1` or per physical length with
  `length_unit` equal to the pixel pitch in that unit.

## Propagation and detector blur

For a homogeneous object, apply the optional first-order phase-contrast response to a window
of native transmission measurements. The following example uses a Gaussian point spread with
a standard deviation of 1.5 pixels. Use the effective propagation distance, object-space pixel
size and energy of the acquisition and a separately estimated optical response.

```python
response = P.detector_response((64, 512), energy_kev=76, distance_m=0.25,
                               pixel_size_m=2.396e-6, delta_beta=1000,
                               sigma=1.5, device="auto")
propagated = response.apply(transmission)  # float32 array of shape (windows, 64, 512)
```

The C++ function `detector_response_spec` in `vc_tomography/filters.hpp` returns a
`FourierFilterSpec` for `make_fourier_filter` on either device. Set `det_rows` and
`det_cols` to the window dimensions. Both APIs use the discrete five-point Laplacian of the
Paganin model, followed by an optional detector modulation transfer function. Use `sigma` in
pixels or the `mtf_paganin` radial table format for `mtf`. Omitting both gives unit detector gain.
This response assumes one energy, one ratio of refractive decrement to absorption index
and one detector response across the stack. It operates on intensity, before taking logarithms.
It can amplify noise and voxel interpolation artifacts. Values are left unclipped.

Padding uses symmetric extension. Include real neighbouring pixels in the projection and discard
the affected edges for individual pixel comparisons. Choose padding and physical margins large
enough for the spread of the response. With a rolling shutter, applying a spatial filter after
gate integration approximates propagation across rows sampled at different times.

### Coherent propagation of absorption and refraction

Use `P.fresnel_response` or `projection::FresnelResponse` in
`vc_tomography/fresnel.hpp` for scalar angular-spectrum propagation. Given a
refractive index `1 - delta + i beta`, project both fields in the same length
units as the wavelength. Multiply each line integral by `4 pi / wavelength`.
This gives dimensionless absorption `a` and refraction `b`. The exit wave
is `exp(-(a + i b) / 2)`, so at zero distance the intensity is `exp(-a)`.

```python
wave = P.fresnel_response((64, 512), energy_kev=99., distance_m=1.635,
                          pixel_size_m=8.139e-6, padding=24, device="auto")
intensity = wave.apply(a, b)
d_intensity = wave.jvp(a, b, da, db)
grad_a, grad_b = wave.adjoint(a, b, intensity - measured)
```

The adjoint transposes the Jacobian at the supplied fields, including the
crop and symmetric boundary extension. Backproject each gradient with the
same projector and include the channel scaling in the chain rule. The
`apply_into`, `jvp_into` and `adjoint_into` methods take separate caller-owned
outputs on the plan device. Use contiguous float32 arrays with matching
trailing detector dimensions. For finite exposure, average intensities
after propagating each coherent sample. Propagating averaged line integrals
is an approximation because intensity formation is nonlinear.

Both direct and Fourier plans expose the unaveraged integrals needed for this calculation.
Fourier plans share the plane transforms across all quadrature points. Each
point still uses its own detector coordinates and depth interpolation.
The Fourier approximation is unchanged. Use direct rays for independent scoring.
The leading dimension of `forward_samples` runs over the quadrature grid,
in row, time, column order with column changing fastest. The remaining
dimensions are view, detector row and detector column. Use a subset of views
per plan if the full sample stack would be too large.

```python
a = plan.forward_samples(absorption)
b = plan.forward_samples(refraction)
predicted = wave.apply(a, b).mean(axis=0)
residual = (predicted - measured) / plan.samples
weights = np.broadcast_to(residual, a.shape).copy()
ga, gb = wave.adjoint(a, b, weights)
grad_absorption = plan.adjoint_samples(ga)
grad_refraction = plan.adjoint_samples(gb)
```

The transpose sums its inputs. The division above accounts for averaging
over the exposure. Use `forward_samples_into` and `adjoint_samples_into`
with resident arrays to reuse buffers and avoid device transfers.

### Calibrating an asymmetric column response

A lateral offset that depends on spatial frequency can bias geometry fits. To test for it,
compare same-direction overlaps and horizontally reversed, near-opposite views. Use training
frames only. For a helical scan, predict the row and column of the second patch from the
two recorded poses at the same object height and assumed feature depth. Remove the predicted
subpixel offset from the cross spectrum. With matching object projections and a common
response `H`, the phase of the first spectrum times the conjugate of the reversed second
spectrum is twice the part of the phase of `H` that is odd in horizontal frequency.
Parallax, evolution of the sample and residual geometry errors can also affect this estimate.

The optional `column_phase` parameter models that part of the phase using displaced Gaussian
lobes. Each slash-separated entry gives `weight:dx:sigma_x:sigma_y`. Weights are positive,
spreads are nonnegative and lengths are in native detector pixels. Positive `dx` shifts content
towards larger column indices. The parameters below illustrate the format.

```python
from vc_tomography import FourierFilter

phase = dict(column_phase="1:-0.2:0:0/0.4:1.2:1.7:0.8", phase_cutoff=0.3)
physical = dict(energy_kev=76., distance_m=0.25, pixel_size_m=2.4e-6)
response = P.detector_response((64, 512), delta_beta=1000., **physical, **phase)
chain = [dict(type="correct_column_phase", **phase), dict(type="paganin", delta_beta=1000.)]
recovery = FourierFilter.from_chain(chain, 192, 512, det_rows=192, det_cols=512, **physical)
```

For spatial frequencies `u, v` in cycles per pixel, the forward multiplier has unit modulus
and the phase of the sum of
`weight * exp(-2π² ((sigma_x u)² + (sigma_y v)²) - 2πi u dx)`.
The magnitude of the detector transfer must be estimated separately. Use lobes with a
well-defined phase over the passband. A raised cosine tapers the phase to zero between
`phase_cutoff` (default 0.3) and column Nyquist. The reconstruction filter removes the same
phase on intensity, with a fixed vertical kernel truncated to the available margin. It fuses
with adjacent intensity Fourier filters. Use the same calibration at prediction time.
Compare both raw and phase-retrieved errors on excluded exposures. A constant column shift
can trade off with the rotation axis, so an apparent improvement alone cannot establish
absolute ray positions.

As a separate check, register overlapping patches of the measured intensities using the
same geometry before and after correction. Apply the inverse to each image in its original
detector frame **before** flipping the second image. Use the same patch positions, report
how many matches pass the acceptance cuts in each case and compare the subset that passes
both times. Include same-direction tile overlaps as a control. A reduction in the pooled
phase error can coexist with larger displacements of individual features. Check signed
offsets by tile pair, angle and spatial frequency before enabling the correction for
reconstruction. An opposing pair measures a two-view separation, and its error cannot in
general be divided by two to obtain the error of either ray.

The C++ functions `projection::predict_opposed` and `projection::opposed_bins` in
`vc_tomography/projection_matching.hpp` prepare measurements for
`calibration::fit_column_phase` in `vc_tomography/calibration/transfer.hpp`.
The ray correspondence calculation runs on the host. The interpolation, taper and
spectral accumulation support both CPU and CUDA.

Supply two lists of native detector windows from one scan. For each target, choose a
source frame near the opposing angle and use the encoder height to locate the overlapping
material. A half turn can move the sampled row by hundreds of pixels. Each source view
specifies the middle frame of an odd stack of at least seven consecutive frames with the
same top-left pixel. Allow extra margins for the warp and the six-tap Lanczos kernel.
No target exposure may appear in any source stack, even in a different window.

The solver uses the recorded poses and row clock to match the horizontal direction and
the transverse position and height at the target ray's intercept. It interpolates in
frame, row and column. A local affine approximation is checked at the centre, edge
midpoints and corners of each tile. The default tolerances are 0.01 pixel for position
and 0.01 nominal frame angles for direction. Reduce the tile size if this check fails.
The two rays can still differ in vertical slope. For a horizontal distance `depth` in
pixels from the intercept plane, inspect `position_error + depth * slope_error` at the
probes. This estimates a separation under the supplied model. It cannot certify the
accuracy of the acquisition geometry.

`opposed_bins` takes corresponding stacks of flat-normalized intensities, subtracts
each patch's Hann-weighted mean and applies a separable Hann taper. It sums
`A * conj(B)` and the two power spectra over views. The six output columns are
horizontal and vertical frequency in cycles/pixel, real and imaginary cross spectrum,
and the two powers. It selects positive horizontal frequencies below Nyquist, a radial
band and minimum magnitude coherence. The input from `predict_opposed` is already
aligned and reversed. Use only training exposures for both sides of this fit.

```python
def fit_phase(acq, geometry, target, source, observed, blocks, depth, tolerance):
    # observed[view, row, col] and blocks[view, frame, row, col] are float32.
    aligned = P.predict_opposed(acq, geometry, target, source, blocks)
    if aligned["position_error"] + depth * aligned["slope_error"] > tolerance:
        raise ValueError("Opposing beams separate too far inside the object")
    bins = P.opposed_bins(observed, aligned["prediction"],
                          frequency=(.015, .26), min_coherence=.2)
    result = P.fit_column_phase(
        bins, start=[-.8, .9, .5, .95, .6, .6, 2.4, 2.5, 3.],
        lower=[-1.25] + [.01, -1.25, .03, .03]*2, upper=[1.25] + [4., 5., 6., 6.]*2,
    )
    if not result["usable"]:
        raise ValueError(result["message"])
    return dict(column_phase=result["column_phase"], phase_cutoff=.3)
```

The fit uses a point lobe with weight one and two wider lobes. Common amplitude
and symmetric blur cancel in phase. The fitted residual is the wrapped phase of the
measured cross spectrum relative to
`H²`, weighted by the square root of cross-spectrum magnitude times coherence, with
mean squared weight one. `rms` is in radians. The fit checks the rank of the nine-parameter
Jacobian before and after optimization. Include vertical as well as horizontal frequencies.
The bounded problem can have local minima. Check performance on a separate validation set
before fixing parameters for a held-out comparison. Keep evaluation targets out of
calibration, reconstruction and every source stack across all calls. For a common
response, apply the phase twice to an aligned opposed prediction and once to an
object prediction. Use the phase alone for the opposed check, as the measured
source already includes propagation and detector blur.

### Checking periodic motion after phase correction

A small pooled phase residual can hide shifts that reverse with rotation angle.
Measure individual registrations and check their signed offsets by angle and height.
For training windows with approximately opposing beams and small detector distortion,
`projection::fit_opposed_stage` proposes a correction to the shared stage motion.
It leaves the constant axis position, encoder rates, row clock and detector response
fixed. The proposal uses a first-order model in native detector pixels.

At the centre row of each window let `a` and `b` be the target and source angles
at their respective shutter times. For the source use the middle frame of its stack.
The predicted displacement in rows is the **difference** of the vertical stage
displacements at `a` and `b`. The displacement in columns is the **sum** of horizontal
axis movements because the source was reversed. The fit uses sine and cosine of the
angle for height and twice the angle for the horizontal axis. A radial Huber weight
acts on each registration. A single angle or other rank-deficient coverage cannot
determine all four coefficients.

```python
def stage_candidate(acq, geometry, target, source, blocks, observed, phase, physical):
    # Use training pairs only. phase comes from fit_phase above.
    pred = P.predict_opposed(acq, geometry, target, source, blocks)["prediction"]
    camera = dict(physical, distance_m=0., delta_beta=0.)
    op = P.detector_response(pred.shape[-2:], **camera, **phase)
    aligned = op.apply(op.apply(pred))
    stat = P.score(target, aligned, observed, margin=2, min_correlation=.5)
    return P.fit_opposed_stage(acq, geometry, target, source, stat["shifts"],
                               stat["accepted"], limit=.25, huber=.25)
```

The C++ function takes the `positions` member of `PredictionScore`. Only accepted
registrations enter the small host solve. `limit` bounds each coefficient change
in pixels, and `at_limit` flags a constrained solution. `rms_before` and `rms_after`
describe training shifts under the linear approximation. Evaluate `geometry` by
running the full ray mapping again on reserved pairs. Include different heights,
report the registration success count, compare shift magnitudes on common matches
and score unregistered intensities on **all** targets. A stage harmonic can absorb
other errors over a limited range of the helix. Check transfer before applying it
beyond the fitted range.

To isolate the effect of motion on reconstruction, compare three models on the same
validation windows. Use the original calibration, the fitted detector response alone,
then the same response with the proposed stage terms. Rebuild each volume using only
the training exposures. Use its corresponding geometry for both reconstruction and
prediction. Undo detector phase on the training intensities before phase retrieval
and restore it once on the forecast. Keep filtering, exposure integration, solver
settings and scoring masks fixed. Reserve whole blocks of adjacent exposures for the
final test, including all their detector rows. A motion proposal that improves
opposing registrations can still increase the error of the 3D prediction.

For a horizontal displacement diagnostic, pass the measured and predicted intensity
windows directly to `opposed_bins`. They already share an orientation. For bins with
horizontal frequencies `u` in a narrow band and cross spectra `C`, maximize
`real(sum(C * exp(2πi * u * dx)))` over small shifts `dx` in detector pixels. Positive
`dx` moves the prediction toward increasing columns. Check coherence, repeat by
height and angle, and keep the original unshifted forecasts for scoring. Variation
with frequency can indicate a response error that a single axis shift cannot absorb.

### Varying the phase across one detector

Use `phase_profile` in place of `column_phase` when the residual phase varies with column.
Each knot pairs a strictly increasing column coordinate in the original detector image
with a lobe string in the format above. The first pixel centre has coordinate zero.
For a cropped input, set `first_column` to the original coordinate of its leftmost pixel.
The following values illustrate the interface. Fit each acquisition independently.

```python
from vc_tomography import projector as P

profile = [(159.5, "1:-0.2:0:0/0.4:1.2:1.7:0.8"),
           (479.5, "1:-0.1:0:0/0.3:1.0:1.5:0.8")]
options = dict(energy_kev=76., distance_m=0., pixel_size_m=8e-6, delta_beta=0.,
               phase_profile=profile, first_column=64, phase_halo=48)
predict = P.detector_response((64, 512), **options)
correct = P.detector_response((64, 512), reverse_phase=True, **options)
# Frames have shape (..., 64, 512) and dtype float32.
predicted_intensity = predict.apply(simulated_intensity)
corrected_intensity = correct.apply(measured_intensity)
```

In C++, include `vc_tomography/detector_response.hpp` and construct a
`vc_tomography::DetectorResponseField` with a `FilterContext`, shared `FilterParams`,
a vector of `PhaseKnot` pairs and a `Device`. Both backends take contiguous host spans
of complete frames in `apply(input, output)`. The spans may be identical. Reuse a plan
across calls and keep one plan per concurrent call.

The operator linearly blends the filtered **intensities** at the two enclosing knots
and holds the nearest response outside the profile. Each local FFT includes up to
`phase_halo` extra real columns on each side before symmetric FFT padding. Compare with
`phase_halo` equal to the input width when selecting a margin. Include real margins
at the edges of a crop as well. A constant profile uses one full-width filter.

`reverse_phase=True` conjugates the phase of each filter. This is an approximate
correction for a spatially varying response. It keeps any propagation and blur gains,
so use zero distance, zero blur and no MTF table for a phase-only correction. Check
positivity before taking a logarithm. For a reconstruction test, correct training
intensities in native detector coordinates, reconstruct and apply the forward response
to simulated intensities. Keep the withheld measured intensities unchanged.

An opposed pair constrains the **sum** of the two local phases after horizontal reversal.
When pooling mirror-related columns, assigning the mean to both sides is a symmetry
assumption. Check it against unused angles and heights of the same helix. Record residuals
by detector region as well as the pooled score. This test alone cannot separate a common
phase ramp from an axis error or recover the difference between the two phases.

## Native interface

```cpp
#include <vc_tomography/projection_matching.hpp>

namespace p = vc_tomography::projection;

void predict(const p::AcquisitionData& data, const p::Grid& grid, p::View sighting,
             const float* volume, float* value) {
    p::Detector detector{{sighting}, 1, 1};
    detector.exposure = data.exposure;
    detector.time_samples = 3;
    p::Projector plan(data.acquisition, data.geometry, grid, detector);
    plan.forward(volume, value);
}
```

`p::from_calibration(json_text, masters)` creates the acquisition data. A plan takes CPU pointers by
default. With `vc_tomography::Device::CUDA` it takes device pointers. Use distinct contiguous float32
input and output buffers. Reuse a plan for repeated projections with fixed geometry. Python
`forward`, `adjoint` and `filtered_backproject` accept host NumPy arrays and stage CUDA transfers.
For resident optimization loops, `plan.forward_into(volume, out)`, `plan.adjoint_into(integrals, out)`
and `plan.filtered_backproject_into(integrals, out, gain)` take two nonoverlapping, contiguous
float32 arrays on the plan's device. The output must be writable. Use ZYX for volumes and
(view, row, column) for detector arrays. CUDA inputs and outputs support DLPack tensors on the
current CUDA device. Calls synchronize at the Python boundary. Supply a host gain sequence for
Fourier filtering. Native `refine`, `joint_reconstruct` and `score` take host arrays on both
backends. The CGLS iteration keeps its volume and detector buffers on the selected device.

## Fast slice estimate for a 3D solve

`p::slice_rows` and `P.slice_rows` use the same calibrated ray geometry to gather parallel
rows for filtered backprojection (FBP). Supply native, unit-step detector windows with at
least two rows and columns, one midpoint sample per axis, and heights in the projector's
sample coordinates. Include enough rows to cover the detector displacement and interpolation
support. Each input row uses its own shutter time and the corresponding angular and axial
encoder positions. The two views a half-turn apart usually require different detector rows.

At each angle the gather intersects the 3D rays with the vertical plane through
`reference_xy` normal to the central beam's horizontal direction. It inverts that mapping to
find the detector position for each output column and height. The gather interpolates measured
line integrals bilinearly. Missing, non-finite and unresolved samples have zero weight.
The resulting 2D backprojection neglects changes in direction and height away from the plane.
The error grows with beam tilt, divergence and distance from the plane. Use the full 3D
projector for prediction and assess positioning on unseen exposures.

The following example assumes a complete turn in angular order, one window of full detector
width beginning at column zero per exposure, equal counts per tile, tile-major order and a
common sector ordering. The input line integrals already include intensity corrections.
Use the acquisition's pixel pitch in metres.

```python
from vc_tomography import MosaicCanvas

def preview(acq, g, detector, measurements, height, reference_xy, pixel_m, roi, device):
    rows = P.slice_rows(acq, g, detector, measurements, [height],
                        reference_xy=reference_xy, device=device)
    tiles = [(s["axis"], -s["d"][0], s["d"][1], measurements.shape[2])
             for s in g["scans"]]
    angles = rows.angles[0].reshape(len(tiles), -1)
    n = angles.shape[1]
    canvas = MosaicCanvas(n, tiles, pixel_m, device=device, levels=False,
                          rebin_kernel="measured", clip_to_tiles=False)
    canvas.begin(1)
    for angle in angles:
        canvas.add_view_angles(0, angle)
    for k, angle in enumerate(angles):
        group = slice(k * n, (k + 1) * n)
        canvas.add(k, 0, rows.values[0, group], rows.weights[0, group], angle)
    return canvas.slice(0, roi=roi), canvas.half
```

Canvas coordinates are `(column, row) = (half + X, half - Y)` in the projector's
sample frame. For an ROI `(x0, x1, y0, y1)` and an ascending stack starting at height
`z0`, use origin `(x0 - half, half - y0, z0)` and spacing `(1, -1, dz)`. The
usual canvas mask sets pixels outside the tiles' coverage discs to zero.
`clip_to_tiles=False` retains estimates there for reprojection. Treat those pixels as
partially constrained. Check that the ROI includes the material along the rays.
For several heights, gather all rows in one call and reuse the canvas. Bound
host and device memory by gathering batches of exposures.

### Keep projection rows and FBP on the same device

For iterative reconstruction, allocate contiguous float32 arrays for the measured
windows, row values, row weights and image. Use disjoint buffers on one device.
`P.slice_rows_into` returns the small angle table as a host NumPy array. A CUDA
canvas accepts rows and weights directly on the current CUDA device, or stages
both from host memory. `slice_into` requires an output on the canvas device.
For example, with one detector tile, a matching canvas, and a contiguous
`(len(heights), y1-y0, x1-x0)` output stack, use the same allocations for
successive slabs.

```python
# values and weights have shape (len(heights), n_views, detector_cols)
angles = P.slice_rows_into(acq, g, detector, lines, heights, values, weights,
                           reference_xy=reference_xy)
for j, angle in enumerate(angles):
    canvas.begin(1)
    canvas.add_view_angles(0, angle)
    canvas.add(0, 0, values[j], weights[j], angle)
    canvas.slice_into(0, stack[j], roi=roi)
```

The Python bindings accept CPU arrays or CUDA tensors via DLPack and synchronize
external CUDA arrays at the call boundaries. The native calls are
`p::slice_rows_into`, `MosaicCanvas::add` and `MosaicCanvas::slice_into`.
Pass the output element count to the latter. C++ callers own the buffers and
must respect the default CUDA stream. Use the ordinary `slice` call for host
output and sinogram diagnostics.

For repeated Paganin filtering of strips, reuse the native `FilterPipeline` and a
`make_fourier_filter` built from its `step_spec`. In Python,
`FourierFilter.from_chain(chain, h, w, margin, **context, device=device)`
prepares one fused intensity Fourier step. Apply the same instance to each
stack of shape `(..., h, w)` with `filter.apply(stack)`. Supply the original
detector dimensions in `context`. Discard the margin rows after filtering.

### Filter raw strips along a helix

When a calibration session provides raw counts, keep the full detector dark,
gain and filter on the selected device. Pass the first physical row for
**each** exposure to both the reader and the filter. This avoids taking
the logarithm and immediately exponentiating it before phase retrieval.

```python
# session is a CalibrationSession. Build this once per detector.
f = FourierFilter.from_chain(chain, h, w, margin, **context, device=device)
strips = f.for_detector(session.dark(scan), session.gain(scan), margin)
starts = np.ascontiguousarray(first_rows, dtype=np.int32)
raw = session.read_rows(scan, stretch, frames, starts, h)
lines = strips.apply(raw, starts, scale=frame_scale, level=level, column_offset=offsets)
```

The input is a contiguous uint16 array of shape `(n, h, w)`. Use full detector
width and in-bounds strips. The returned float32 array has shape
`(n, h - 2*margin, w)` and starts at detector rows `starts + margin`.
The filter computes `max((raw - dark) / gain, 1e-6)`, multiplies by an
optional positive per-frame scale of shape `(n,)`, runs the intensity
filter, crops and takes the negative logarithm. Nonpositive filtered
intensities yield non-finite values. Check the returned values before use.
The optional scalar level and `(n, w)` column offsets are then subtracted
in log space. All corrections must be in the original detector order.
Taking the logarithm only at the end can change floating-point rounding.
The C++ entry point is `calibration::StripFilter` in
`vc_tomography/calibration/strip_filter.hpp`. Reuse each plan sequentially.
Use `strips.apply_into(raw, starts, lines, scale=frame_scale, level=level)`
or `StripFilter::apply_into` to write into a contiguous float32 array of that
output shape on the filter device. Raw input, start rows, scales and offsets
stay on the host. When passing these lines to `slice_rows_into`, account for
the cropped margins in the detector windows.

If a coarse solve estimates an additive correction to a fine FBP, use
`vc_tomography.add_resampled(correction, m, volume, interp="linear", device=device)` to
apply it in place. Both arrays must be disjoint C-contiguous float32 volumes. The output
must be writable. The 3 by 4 affine matrix maps output indices `(z, y, x, 1)` to correction
indices in the same axis order. For instance, if each coarse voxel averages a 4 by 24 by 24
block and both grids start at the same voxel **edge**, use:

```python
scale = 1 / np.array([4., 24., 24.])
m = np.column_stack((np.diag(scale), 0.5 * (scale - 1)))
```

This gives the result of `volume += resample_affine(correction, m, volume.shape, "linear", device)`
without storing a second full volume. Samples outside the correction grid are zero. Include a
coarse halo if necessary. C++ has `cpu::add_resampled`, `cuda::add_resampled` (device volumes)
and `cuda::add_resampled_host` in `block_spectra.hpp`. The last stages up to 64 MiB of output at
a time and uploads the complete input once.

Check axial second differences of the projected transmission when modelling phase
contrast. Linear interpolation can introduce changes in slope at the coarse planes
that propagation amplifies in the detector prediction. For a shallow slab where the
coarse correction represents a slowly varying background, one control is to fit a
line in physical height to the correction at each coarse XY location before resampling.
Keep the fine FBP unchanged. Compare both choices on reserved angles. Extending that
constraint over a thick volume could suppress genuine axial detail.

## Reconstruct a shared volume from different scans

Use `projection::joint_reconstruct` in `vc_tomography/projection_matching.hpp` or
`P.joint_reconstruct` with one `JointScan` for each fixed projector. This solves for a
single 3D array. Each step projects a search direction into every detector and sums
the weighted backprojections of the residuals. The scans can have different detector
sizes, frame counts, trajectories, pitches and exposure quadrature. All plans must
use the same device and describe the same voxel indices in the same order.

For a linear detector response in line-integral space, supply
`response=filter` to `P.joint_reconstruct` or pass the corresponding
`FourierFilterSpec` pointer after the proximal options in C++. Each window
must have the filter shape. The solver uses `R A x` for the prediction and
`Aᵀ Rᵀ W (R A x - y)` for the data gradient, including the filter's padding
and crop. This works with CGLS and proximal steps. The optional Gram
preconditioner still approximates the projector alone. A unit-modulation
column phase filter can be made with `P.detector_response` using zero
distance, zero blur and the fitted `column_phase`.

Register the scans before constructing the projectors. For example, suppose the
voxel centres are 2.396 µm apart along each positive axis, the acquisition axes are
aligned, and the voxel at index zero has known coordinates in each scan. Use
`P.Grid(shape, origin_hi, length_unit=2.396e-4)` for the 2.396 µm scan and
`P.Grid(shape, origin_lo, spacing=(2.396 / 8.139,) * 3, length_unit=8.139e-4)`
for the 8.139 µm scan, with attenuation in inverse centimetres. Each origin is
in that scan's stored pixel units. Account for axis directions and orientation
in the grids and calibrations. Shape checks alone cannot verify registration.
Use each scan's encoder positions, including the axial motion between views.
Choose detector quadrature that resolves the voxel grid across each footprint.

For a scan whose detector pitch is several times the reconstruction pitch, the
optional `P.Projector(..., xy_bin=3)` projects transverse 3 × 3 block averages.
In C++ pass the block width after the device argument. The block width defaults
to one and must divide both X and Y sizes. The plan traces rays through the
block centres, retains the original Z spacing and distributes each transposed
value equally over the contributing fine voxels. Its public input and output
shapes stay the same. Use this approximation only on the coarser acquisition.
With a 2.396 µm reconstruction, the effective XY pitch of that projector is
7.188 µm. A block mean approximates part of the detector footprint and changes
the forward model. Validate it against unbinned projection with finer detector
quadrature, particularly near sharp edges or with large tilt.

The following example uses unmasked line integrals and gives the sparse scan
60% of the total measurement weight, independent of the number of pixels acquired.

```python
def reconstruct_pair(high_plan, high, low_plan, low, share=0.6):
    high = np.ascontiguousarray(high, dtype=np.float32)
    low = np.ascontiguousarray(low, dtype=np.float32)
    total = high.size + low.size
    scans = [
        P.JointScan(high_plan, high, weight=total * share / high.size),
        P.JointScan(low_plan, low, weight=total * (1 - share) / low.size),
    ]
    return P.joint_reconstruct(scans, iterations=6, ramp_limit=16.)
```

For plan `A_s`, data `b_s`, scan multiplier `a_s`, pixel weights `w_s` and initial
volume `x0`, the objective is
`sum_s a_s * sum_i w_s[i] * (A_s x - b_s)[i]^2 + ridge * ||x - x0||²`.
Weights default to one and the initial volume defaults to zero. A zero pixel
weight masks even a non-finite measurement. Each scan must have positive total
weight. Omit a scan to exclude it. To use per-pixel weights in the example,
pass them as `weights=` and replace each pixel count by the sum of that array.
Keeping the total fixed preserves the strength of a given ridge penalty.
The optional ramp preconditioner uses the first plan's grid.

The caller supplies line integrals on a common attenuation scale and handles
energy, phase and detector response differences. For a local solve, subtract
the predicted exterior from each scan or solve for a correction to a fixed full
volume by subtracting its entire projection and adding the correction back once.
The returned `training_rms` and per-input `scan_rms` exclude the ridge penalty.
For validation, reserve entire exposures before calibration, registration and
reconstruction, then forward project the solution into separate held-out plans.

### Fit a continuous Gaussian volume

The experimental API in `vc_tomography/gaussians.hpp` and
`vc_tomography.projector` fits a fixed number of anisotropic components on
the CPU or CUDA. Use the same registered `JointScan` inputs as for CGLS.
Each plan must use a contiguous grid. The default analytic integrals require
the calibrated ray operator with `xy_bin=1`. Detector sampling, exposure
integration and the helical trajectory are shared with the voxel projector.

Each row of the float64 component table represents one `projection::Gaussian`.
The ten entries are peak attenuation, centre X, Y, Z and the lower triangle
of a Cholesky factor L in the order xx, yx, yy, zx, zy, zz. Coordinates and
lengths use continuous voxel indices. Each plan maps these indices into that
scan's frame. The covariance is `L @ L.T`. All three diagonal entries must
be positive. Changing the off-diagonal entries lets the ellipsoid rotate.

```python
import numpy as np
from vc_tomography import projector as P

def fit_region(grid, train_scans, held_plan, xyz, peak, device):
    # Supply approximate centres and positive peak attenuations from
    # training data. Start with axis-aligned widths in voxel units.
    seed = np.zeros((len(xyz), 10), dtype=np.float64)
    seed[:, 0] = peak
    seed[:, 1:4] = xyz
    seed[:, [4, 6, 9]] = [2., 2., 1.5]
    result = P.fit_gaussians(train_scans, seed, positive=True,
                             position_limit=1.5, shape_limit=.7, iterations=15)
    g = result["components"]
    predicted = held_plan.forward_gaussians(g)
    sampled = P.gaussian_volume(grid, g, device=device)
    return result, predicted, sampled
```

For a local fit, first subtract the fixed exterior from each measurement.
Add its prediction back when scoring a complete detector reading. For a
correction to an entire starting volume, subtract its projections instead
and use signed peaks (the default). Set `peak_scale` to the expected size
of a change in attenuation. The fit uses limited-memory BFGS on half the
weighted sum of squared line residuals. The returned costs use the original
measurement weights. Check the termination status and compare predictions
on excluded angles before increasing the number of components or steps.

The centre update is L times a shift bounded by `position_limit` along each
initial local axis. The new factor is L times a lower triangular matrix with
log diagonal and shear entries bounded by `shape_limit` (0 through 10).
Zero freezes that parameter group. With `positive=True`, the peak is the
positive initial value times a squared factor, so it can reach zero.

For an overlapping lattice, supply centres in **all three** coordinates.
The pitch controls the number of unknowns. The width controls overlap.
For example, on a small 24 × 24 × 24 grid, this gives 64 components at
pitch 6 or eight at pitch 12. A fixed lattice with signed peaks makes
the predictions linear in the unknown amplitudes.

```python
pitch = 6
xyz = np.indices((24 // pitch,) * 3).reshape(3, -1).T * pitch + (pitch - 1) / 2
seed = np.zeros((len(xyz), 10), dtype=np.float64)
seed[:, 1:4] = xyz
seed[:, [4, 6, 9]] = 0.6 * pitch
result = P.fit_gaussians(train_scans, seed, position_limit=0, shape_limit=0)
```

Every detector row and exposure sees the same components along its own
ray. Include detector rows spanning the depths you intend to estimate.
The spacing and width are in voxel units, so scale both when comparing
physical lengths across different grids.

`project_gaussians` integrates the continuous density analytically. For a
ray with intercept p and direction d, let w and u be the whitened offset
`solve(L, p - centre)` and direction `solve(L, d)`. The integral equals the
peak times `sqrt(2*pi) * exp(-||h||²/2) / ||u||`, scaled by the physical
path length per ray parameter. Here h is the part of w perpendicular to u.
The first and second moments of the density on that line give the centre
and shape derivatives returned by `gaussian_loss`.

Components extend outside the rendering box. Allow a margin around a
local fit. Projecting a sampled volume can differ because of clipping and
voxel interpolation. By default the integration skips lines more than six
standard deviations from a centre. Rendering uses the corresponding point
cutoff. Set `cutoff=0` for untruncated reference calculations and derivative
checks. Without a cutoff every component visits every ray or voxel.
For repeated evaluations, `cached_float=True` on the loss or fit stores
24 additional bytes per detector subray. It recentres calibrated lines in
double precision, then evaluates their geometry and exponential in float32.
Detector sums use fixed-point accumulation and the gradient reduction uses
double precision. Use the default double-precision evaluation to check
held-out predictions, especially on large grids or with very narrow axes.

For overlapping components, `footprint=True` on `forward_gaussians`,
`gaussian_loss` or `fit_gaussians` caches distorted detector offsets and
physical ray speeds (12 bytes per subray). It projects each centre into
each instantaneous row in double precision, then evaluates the line
integral and partial derivatives using float32 offsets relative to that
centre. Each column retains its own beam direction. Detector sums use
fixed-point accumulation and row derivatives are combined in double
precision. This mode requires a positive cutoff and is mutually exclusive
with `cached_float` and `sampled`. For widely dispersed components compare
against `cached_float` on the target workload.

#### Fixed Gaussian peaks and their gradients

For amplitude-only updates on a regular grid, `GaussianLattice` uses three
one-dimensional passes. The input contains one float32 peak per site.
Centres and widths stay fixed, so the plan stores one set of weights per
axis and reuses scratch space on the chosen device. Keep a mask separately
to constrain which peaks the optimizer updates.

```python
import numpy as np
from vc_tomography import projector as P

def lattice_gradient(grid, peak, d_density):
    lattice = P.GaussianLattice(grid, pitch=(1, 1, 2), sigma=(.6, .6, 1.2), device="cpu")
    assert peak.shape == tuple(lattice.centres.shape)
    density = np.empty(grid.shape, dtype=np.float32)
    d_peak = np.empty_like(peak)
    lattice.render_into(peak, density)
    lattice.adjoint_into(d_density, d_peak)
    return density, d_peak
```

Pitch and standard deviations are XYZ triples in voxels. The lattice is
centred as in `gaussian_lattice_grid`. The coefficients are unnormalized
peak attenuations and may be signed. Each axis is truncated at six standard
deviations with no renormalization at boundaries. The adjoint uses the
transpose of those same sampled weights. This separable float32 convention
can differ slightly from a `GaussianField` with spherical support and
fixed-point summation. The linear reconstruction solver below uses its own
change of basis.

Both arrays must be disjoint, contiguous float32 arrays in ZYX order on
the plan device. For CUDA, pass device arrays supporting DLPack. Reuse the
plan across updates. To fit projections, use `Projector.forward_into` on
the rendered density, differentiate a detector loss, then use
`Projector.adjoint_into` followed by `GaussianLattice.adjoint_into`.
The same operations are available in C++ in
[gaussians.hpp](../include/vc_tomography/gaussians.hpp).

#### Fitting through a sampled 3D volume

For large component counts, set `GaussianOptions::sampled` or pass
`sampled=True` to `fit_gaussians` or `gaussian_loss`. Each evaluation samples
the current mixture once at voxel centres. It then applies each scan's
voxel projector, including any transverse binning or Fourier approximation.
The solver backprojects the weighted residual through the same plans and
differentiates the sampled density with respect to every component's peak,
three centre coordinates and six shape parameters. The scans share a
single 3D density. Each ray still uses its own helical height.

```python
result = P.fit_gaussians(train_scans, seed, sampled=True, positive=True,
                         position_limit=.7, shape_limit=.42, iterations=6)
volume = P.gaussian_volume(grid, result["components"], device=device)
predicted = held_ray_plan.forward(volume)
```

Use the same cutoff when fitting and rendering. Sampling clips tails at
the volume boundaries and can miss a peak substantially narrower than a
voxel. Allow room in all three axes for the largest components near the
field of interest. Check the result with an independent ray plan on held
exposures. `held_ray_plan.forward_gaussians` gives a separate check of the
continuous model. The sampled path does not use the subray cache, so
combining it with `cached_float=True` raises an error.

#### Persistent sampled Gaussian fields

Use [GaussianField and GaussianBatch](../include/vc_tomography/gaussian_field.hpp)
to keep a sampled model, its derivatives, and the optimizer history on one
device. The field can render and differentiate a volume or a projection
without any measurements. A batch adds measured data and a choice of loss.
It stages the measurements and effective weights once. Calibrated voxel ray
and Fourier plans can share a field if their grid shapes and devices match.
Each plan supplies its own registration. Use a contiguous grid and omit
`fourier_gaussian` on the plans, since the field already renders the Gaussians.

The entire field is the sum of terms
`peak * exp(-0.5 * ||solve(L, xyz - centre)||²)`, sampled at voxel centres
with the chosen cutoff. Peaks have units of attenuation. For positive
components the untruncated model is a scaled Gaussian mixture, with each
component's integrated mass proportional to `peak * det(L)`. The model
does not enforce unit total mass. Signed peaks also allow cancellation.

```python
import numpy as np
from vc_tomography import projector as P

def update_slab(grid, fbp, scans, refine):
    field = P.GaussianField.from_volume(
        grid, fbp, pitch=(2, 2, 3), sigma=(1.2, 1.2, 1.8),
        threshold=.02, positive=True, average_z=False, device=scans[0].plan.device,
    )
    batch = P.GaussianBatch(scans)
    # refine receives the current component count and returns a Boolean row mask.
    mask = np.full(len(field), P.GAUSSIAN_AMPLITUDE, dtype=np.uint8)
    mask[refine(len(field))] = P.GAUSSIAN_ALL
    field.set_trainable(mask)

    optimizer = P.GaussianOptimizer("adam", amplitude=.001, position=.01,
                                    covariance=.004, positive=True)
    schedule = [P.GAUSSIAN_AMPLITUDE, P.GAUSSIAN_GEOMETRY] * 2
    history = batch.optimize(field, optimizer, schedule)
    return field.render(), history
```

The pitch and standard deviations are in XYZ voxel units. Thresholds and
amplitude rates depend on the attenuation units. The values above illustrate
the API. Choose the schedule and rates on separate validation measurements.
Each entry takes one gradient step. History contains **pre-update** costs,
including the initial cost. There is no line search or convergence claim.
Call `batch.differentiate(field)` to evaluate the returned iterate.

**Initialization.** Pass an arbitrary float64 component table to
`P.GaussianField(grid, components, device=...)`, or use `from_volume` with a
float32 ZYX volume. The latter centres each axis as in
`gaussian_lattice_grid(grid, pitch)`. It averages voxel centres in each
half-open cell, clipped at grid boundaries. With `average_z=False` it uses
one nearest plane, breaking ties toward the lower index. Keep cells with
absolute mean above `threshold`, or only positive means above the threshold
when `positive=True`. Each peak equals that mean times the cell volume
divided by `(2*pi)**1.5 * sigma_x * sigma_y * sigma_z`. This normalization
accounts for overlap in the interior. It is an initialization, without an
additive background or an exact interpolation guarantee. Rows follow ZYX
order. At least one component must remain.

**Derivatives.** The default batch objective is half the weighted sum of
squared line residuals. A callable can replace it on each call. The callable
receives the prediction, target and effective weights for one scan in
detector shape. Missing weights are `None`. Return a finite scalar and its
contiguous float32 derivative with respect to the prediction. Combine
scan contributions by summation. A custom objective is responsible for
masking the target before arithmetic wherever the weight is zero.

```python
def cpu_objective(prediction, target, weights):
    w = 1. if weights is None else weights
    error = np.where(w > 0, prediction.astype("d") - target, 0.)
    return .5 * (w * error**2).sum(), (w * error).astype("f")

def one_step(batch, field, optimizer, objective):
    cost = batch.differentiate(field, loss=objective, groups=P.GAUSSIAN_ALL)
    field.step(optimizer)
    return cost
```

Python receives borrowed NumPy views on CPU and DLPack objects on CUDA.
Treat them as read-only for the duration of the callback. Consume each
CUDA argument once, for example with `torch.utils.dlpack.from_dlpack`.
Return the derivative on the same GPU. External Python array operations
synchronize at the call boundary. The native loss avoids that callback.
In C++, supply a `GaussianObjective` which returns the scalar and writes
to `GaussianPrediction::derivative` on the plan's device when that pointer
is non-null. Keep the C++ projector plans alive for the lifetime of the
batch and its saved projections. Python retains the plans automatically.

**Repeating a loss experiment.** Keep the field and batch alive between
trials. `batch.project(field)` and `batch.project_volume(volume)` each
return a `GaussianProjection` with its own float32 predictions. It keeps
the original predictions even when the field changes. Calling `score`
touches only detector data. A Python callback may return just a scalar
when scoring. A C++ scoring callback receives a null derivative pointer.
For a loss derivative, `adjoint_into` evaluates the loss and backprojects
without rerendering. Use the corresponding field state for its pullback.

```python
def compare_losses(field, batch, image_derivative, work, objectives):
    # work is a separate contiguous float32 volume on the field device.
    # image_derivative is used only to evaluate candidate directions.
    start = field.snapshot()
    predictions = batch.project(field)
    field.backward_volume(image_derivative)
    reference = field.snapshot(include_gradient=True)
    trials = []
    try:
        for loss in objectives:
            field.restore(start)
            value = predictions.adjoint_into(work, loss=loss)
            field.backward_volume(work)
            alignment = field.compare_gradient(reference, positive=True)
            branch = field.snapshot(include_gradient=True)
            for rate in (.0001, .0005):
                field.restore(branch)
                field.step(P.GaussianOptimizer("sgd", amplitude=rate, positive=True))
                trials.append((rate, value, batch.project(field).score(loss), alignment))
        return trials
    finally:
        field.restore(start)

mixed = P.GaussianDetectorLoss(line=.015, differences=[(1, .5), (4, 1.)])
robust = P.GaussianDetectorLoss(line=1., huber=.002)
```

`GaussianDetectorLoss` uses double arithmetic for the residuals and cost
and writes a float32 cotangent. The point term applies `line` times the
pixel weight to the penalty on `prediction - target + offset`. Each
`(lag, coefficient)` applies the coefficient times the smaller endpoint
weight to a difference of unshifted residuals within the same detector
row. Use `differences_2d` for `(row_lag, column_lag, coefficient)` triples.
The row lag must be nonnegative. The column lag can have either sign
for a positive row lag and must be positive for a zero row lag. Each
edge is counted once, wholly within one detector window. Zero weights
mask both points and incident edges. The two lists together support up
to eight positive difference weights. Lags must fit every scan.
The default penalty is half the squared residual. For a positive `huber`
threshold it becomes linear beyond that magnitude, with continuous slope.
Weights and thresholds are nonnegative and at least one term must be active.

`GaussianDetectorResponse` applies a fixed 2D Fourier filter to the
prediction before evaluating the detector loss. It leaves the targets,
weights and cached projections unchanged. Use a filter matching the
batch device and the window shape of every scan. For example, to model
blur alone on phase-retrieved line integrals, disable propagation.

```python
strips = P.GaussianDetectorLoss(
    line=.005, differences=[(1, 2.), (4, 1.)],
    differences_2d=[(1, 0, 2.), (2, 0, 1.)], huber=.008)
response = P.detector_response(
    (19, 280), energy_kev=100., distance_m=0., pixel_size_m=8.139e-6,
    delta_beta=0., sigma=.8, padding=16, device=device)
objective = P.GaussianDetectorResponse(response, strips)
value = batch.differentiate_volume_into(volume, work, loss=objective)
```

The transpose first zero-extends the derivative through the crop,
applies the conjugate transfer and sums halo contributions back into
their source pixels before backprojection. This includes repeated
reflections for halos wider than a strip. `FourierFilter.adjoint` exposes
the same operation on a stack. In C++, construct `GaussianDetectorResponse`
with the device, a `FourierFilterSpec` and a `GaussianDetectorLoss`.
The objective reuses device buffers and FFT plans across calls. Use
separate instances for concurrent evaluations.

For large stacks of short, heavily padded windows, CUDA can precompute
the vertical transform, padding and crop as a small complex matrix at
each horizontal frequency. Only the native rows then need FFTs. This
uses the full filter and the same boundary conditions. Rounding can
differ slightly from a single-window 2D FFT. If two detector tiles have
different responses, evaluate them in separate batches and sum their
objective values and volume derivatives.

A `GaussianCheckpoint` preserves parameters, trainable masks, row order,
and Adam moments and ages. Restore on the original field, even after a
topology change. A plain snapshot discards pending gradients on restore.
Use `snapshot(include_gradient=True)` after differentiation to branch
from the same gradient as well. Restoring rewinds only the field. The
caller controls the optimizer settings, schedule, and any external state
such as a separately rendered background.

`compare_gradient` requires a fresh gradient and a gradient checkpoint
from the same state, including the same masks. It returns a dictionary
for each of `amplitude`, `position` and `covariance`, containing `dot`,
`norm`, `reference_norm`, `max_abs`, and `cosine` (undefined as `None`
for a zero norm). C++ returns dot products, squared norms and maximum
magnitudes in this order of groups. With `positive=True` or an explicit
`min_diagonal`, the calculation zeros components of the proposed descent
direction that point out of bounds at an active constraint. A positive
dot product predicts a first-order reduction of reference error for
small gradient descent steps in the group's native coordinates. Check
actual updates separately, especially for Adam.

For a fixed lattice, pass a rendered density to
`batch.differentiate_volume_into(volume, out, loss=...)`, then apply
`lattice.adjoint_into(out, peak_gradient)`. The batch finishes projection
before writing the volume derivative, so that first call can reuse the
input as its output. Keep the lattice input and output disjoint.

The batch and its projections share scratch. Use them serially on the
same device. Check `nbytes` on snapshots and predictions for the storage
owned by each saved state. Drop unused handles to release that memory.
These objects are in-process branch points. A component table alone does
not capture optimizer history.

For other objectives, `field.forward(plan)` and `field.render()` provide
independent predictions. Call `field.backward(plan, d_prediction)` or
`field.backward_volume(d_volume)` to replace the gradient with the
corresponding vector-Jacobian product. Both take an optional `groups`
mask. `field.gradients()` reports the masked derivatives in the same layout
as `field.components()`. A step consumes the current gradient. A mask change
or a topology edit invalidates it. Compute a fresh gradient before stepping.

The Python accessors return host snapshots. The methods `render_into(out)`,
`forward_into(plan, out)`, `components_into(out)` and `gradients_into(out)`
write to caller-owned contiguous arrays on the field device. Volumes and
projections use float32. Component and gradient tables use float64 with
shape `(len(field), 10)`. CUDA arrays can also supply the starting volume,
training mask and backward derivatives. C++ uses device pointers for
rendering and derivatives. Use fields, batches and their plans serially
with the same current CUDA device.

**Updates.** An update intersects the scheduled groups with each row of
`field.trainable()` and the nonzero learning rates. Masks are contiguous
uint8 arrays. Zero freezes a component while retaining all of its density.
Combine `GAUSSIAN_AMPLITUDE` (1), `GAUSSIAN_POSITION` (2), and
`GAUSSIAN_COVARIANCE` (4) by bitwise OR. `GAUSSIAN_GEOMETRY` is 6 and
`GAUSSIAN_ALL` is 7. Every row starts fully trainable.

Use `"sgd"` for a direct gradient step or `"adam"` for bias-corrected Adam.
Specify group rates or supply ten individual `rates` in component order.
Give at least one scheduled coordinate a positive rate on each step. Updates
act on the peak, XYZ and the six entries of L. Updated diagonal entries are
bounded below by `min_diagonal`. The optimizer's `positive=True` projects
updated amplitudes onto the nonnegative half-line. Use positive seeds as well
for a nonnegative field throughout. Adam stores independent moments and
step counts for each updated coordinate. Frozen entries keep their history.
Changing the method or Adam decay constants resets the history, as does
`field.reset_optimizer()`. Changing rates alone preserves it.

**Caching a fixed background.** When zero-mask rows will stay frozen,
`n = field.extract_frozen_into(background)` renders just those rows into
a contiguous float32 volume on the field device and removes them from
the field. It returns the number removed. Surviving rows keep their order,
masks and optimizer history. Refresh external row indices and gradients
after removal. To restore the full image, add the background to subsequent
renders. For a linear projector, add its projection to the prediction
before evaluating the loss. Only the active field needs a backward pass.

The frozen contribution is accumulated directly with the original field's
fixed-point scale. Subtracting two float32 renders can lose a weak peak
under a stronger one. Adding the two independently rendered fields can
still differ slightly from a single render due to rounding. A field with
no frozen rows writes zeros. Extraction rejects an entirely frozen field
because it would have no survivors. Keep the original field if you need
to reactivate removed components.

**Adaptive edits.** Between steps call
`field.adapt(prune_below=..., split_above=..., merge_within=..., max_components=...)`.
Every criterion is optional and disabled by default. Only fully trainable
rows are eligible. The operation first removes absolute peaks below the
threshold, then splits rows whose longest column of L exceeds the split
threshold. Remaining same-sign nonzero peaks can merge when they are mutual
nearest neighbours within the distance threshold. Ties use input row order.
Both lengths are in voxels. The result reports counts of pruned rows, split
parents and merged pairs. Empty results and edits exceeding a nonzero cap
are rejected. Survivors keep their order, masks and optimizer history.
Children and merged rows start with fresh history. Refresh external row
indices after edits.

A split offsets the two children along the chosen column by
`±displacement` times that column and contracts it by
`sqrt(1 - displacement**2)`. Splits and merges match mass, mean and
covariance of the continuous untruncated mixture. Sampling and clipping
can change those moments. To retain a fixed component count, omit edits.

The field uses double-precision Gaussian parameters and the same fixed-point
voxel accumulation as the sampled renderer. Repeated grid footprints share
a table while they remain aligned. For moving ellipsoids, short Z runs
can reuse the ratio between successive Gaussian values, re-evaluating
the exponential in double precision at least every 16 samples. Cutoff
membership is evaluated at voxel centres. The evaluation and summation
order can differ from `gaussian_volume`, particularly in derivatives.
Use the direct renderer and `gaussian_loss(..., sampled=True)` for
independent checks.

#### Choose a stopping point on validation exposures

`fit_gaussians`, `joint_reconstruct` and `gaussian_lattice_reconstruct`
can expose intermediate solutions from an uninterrupted solve. This
preserves the L-BFGS history or the CGLS direction across checkpoints.
Use a separate validation plan to select an iteration. Keep the final
test exposures out of the initialization, geometry fit, solver and
stopping decision.

```python
history = []

def measure(step, training_rms, volume):
    residual = validation_plan.forward(volume) - validation_values
    validation_rms = np.sqrt(np.mean(np.square(residual, dtype=np.float64)))
    history.append((step, training_rms, validation_rms))

result = P.joint_reconstruct(train_scans, initial_volume=start, iterations=64,
                             checkpoint_steps=[4, 8, 16, 32, 64], checkpoint=measure)
```

Supply strictly increasing one-based steps within the iteration limit.
With a callback and an empty schedule, every completed step is reported.
Convergence can end the solve before a requested step. Returning `False`
stops at the current solution. Returning `True` or `None` continues.
Without a callback the solver skips checkpoint work.

Both CGLS paths report the weighted training RMS and the complete
float32 density on the output grid, including any starting density in
the chosen basis. The nonlinear Gaussian callback receives the original
half weighted sum of squared residuals and an `(n, 10)` component table
after an accepted step. It skips the initial state and line search trials.
For a sampled fit, render this table with the original grid and cutoff.
Add any fixed background before checking the full measurements.
Python snapshots own their data and can be retained. Reporting a volume
requires a full device-to-host copy on CUDA, so choose the schedule to
fit the available time and memory.

In C++, set `options.checkpoints.steps` and `options.checkpoints.visit`
on `JointOptions` or `GaussianOptions`. Return a boolean to continue.
The CGLS visitor receives an owned vector. The Gaussian visitor receives
a read-only span valid during the call. Both run synchronously on the
calling thread.

#### Linear reconstruction on a fixed 3D Gaussian lattice

Use `projection::gaussian_lattice_reconstruct(scans, pitch, width, options)`
or the Python function below to fit signed amplitudes on a regular lattice.
This uses the same weighted CGLS, detector masks and registered scan plans
as `joint_reconstruct`. It returns a full sampled volume and detector RMS
values. By default each forward pass synthesizes one shared 3D density, and the
transpose accumulates evidence from all scans before mapping it back to
the lattice. The analytic line integrator is separate.

```python
fit = P.gaussian_lattice_reconstruct(train_scans, pitch=2, width=.6,
                                       initial_volume=start, iterations=3,
                                       ramp_limit=512, ridge=.00016)
predicted = held_ray_plan.forward(fit["volume"])
```

For an axis of length N there are `ceil(N / pitch)` centres, spaced by
the integer pitch with equal margins at each end. The standard deviation
on each axis is `width * pitch` in voxels, with supported widths from
0.25 to 0.8. The sampled Gaussian is truncated at six standard deviations
per axis and clipped to the grid. Include a margin for boundary effects.
The method requires a contiguous grid, with no independent axial slabs.

To limit ill-conditioning from overlap, each one-dimensional basis vector
is orthogonalized against up to 16 preceding Gaussian columns and normalized.
This triangular change of coordinates preserves the span. The three
separable passes and their transposes use the same stored weights.
The starting coefficients are the transpose applied to `initial_volume`
(zero by default). This approximates a least-squares projection when the
basis is only locally orthogonal. The ridge penalizes coefficient changes
and the ramp acts on the coefficient grid. The entire returned field is
in the Gaussian span, including when a starting volume is supplied.

Pitch 1 gives as many unknowns as voxels. For a full-rank sampled basis,
any voxel field can then be represented. Changing the coordinates alone
does not increase resolution. The ramp in coefficient coordinates can
change finite-step results, particularly when the object touches the
transverse boundaries. For a unit-pitch equivalence check, pad the
field and set `ramp_limit=1`. With voxel plans coarser pitches shrink
the coefficient arrays but projection still uses the full grid.

#### Local Gram preconditioning for helical slabs

`joint_reconstruct` on voxel plans and `gaussian_lattice_reconstruct` on
sampled or continuous lattices can use a depth-coupled preconditioner.
In C++, set `JointOptions::gram` to
`{.steps = 6, .rank = 3, .tiles = {2, 3}}`. The corresponding Python
options work on CPU and CUDA.

```python
options = dict(iterations=2, ridge=.00016, ramp_limit=880,
               gram_steps=6, gram_rank=3, gram_tiles=(2, 3))
voxel = P.joint_reconstruct(train_scans, **options)
sampled = P.gaussian_lattice_reconstruct(train_scans, 2, .6, **options)
```

Each outer iteration uses the supplied projectors for the weighted
transpose, forward projection, step length and residual update. A nonzero
start also requires its initial projection. The Gram model only changes
the search direction. It is fixed for the duration of a solve. Values of
`gram_steps` equal to zero (default) or one select the original solver.

For each local model the solver traces the calibrated detector rows past
the tile centre. It retains the height and signed column scale of each
exposure sample. Different turns can have different heights. Products of
the projected profiles include cross terms from averaging subrays before
squaring. In transverse Fourier space the overlap of two Gaussian profiles
becomes a product of their transforms, with a phase from the offset.
The approximation bins the directions and offsets, models the Gaussian
power shared between lattice aliases and estimates when the angular
spacing exceeds the Fourier width of one ray chord.

At each frequency, let H denote the resulting small normal matrix across
depth, including ridge, and p the ordinary capped ramp. The filter is
`p sum(j=0..m-1) (I - p H / L)^j`, where m is `gram_steps` and L bounds
the local sampled spectrum of p H. Evaluating this polynomial at setup
costs no extra measured projection pairs. The solver compresses the
response into at most `gram_rank` shared XY filters (default three)
times symmetric depth matrices and applies a positive diagonal safeguard.
An overlap uses the same window on entry and exit, with squared weights
summing to one. FFT scratch is reused across planes and tiles.

`gram_tiles=(ny, nx)` defaults to `(1, 1)`. Counts must fit the coefficient
grid. Use a contiguous slab with at most 64 coefficient layers. A voxel
solve has one layer per slice. The dense setup table scales quadratically
in the layer count. More tiles trade additional setup and overlap for a
closer local approximation to changing illumination and tilt. Sharp masks,
truncation, sparse angular coverage and rapid motion can all degrade the
approximation. Compare against the ordinary solver with a matched ramp,
and check the unfiltered volume on excluded detector exposures. Iteration
counts, the ramp cap and the example parameters depend on the acquisition.

#### Continuous lattice solve with Fourier plans

For nearly parallel beams the shared-shape Fourier operator can project
directly from the centres. Use `gaussian_lattice_grid` on each registered
volume grid, preserving the signs of the spacings and any half-voxel
margins. Use the same pitch and isotropic width throughout the stack.
Supply the first original grid as `output_grid` (a pointer in C++).

```python
pitch, width = 2, .6
centres = P.gaussian_lattice_grid(grid, pitch)
plan = P.Projector(acq, geometry, centres, detector, device=device,
                   fourier_groups=groups.tolist(),
                   fourier_gaussian=(width, 0., width, 0., 0., width))
fit = P.gaussian_lattice_reconstruct([P.JointScan(plan, measured, weights)],
                                      pitch, width, output_grid=grid,
                                      initial_volume=start, iterations=3,
                                      ramp_limit=512, ridge=.00016)
predicted = held_ray_plan.forward(fit["volume"])
```

This uses the same locally orthogonalized coordinates, initialization
and ridge as the sampled solver. Between iterations the solver converts
these coordinates to peak strengths and applies the transpose of this
conversion on the way back. Only initialization and final rendering
use the full voxel grid. The training RMS describes the continuous
Fourier model, including tails beyond the outer centres. The returned
volume samples the fitted field on the finite output grid. Score it with
an independent voxel ray plan to compare against other sampled volumes.
Widths below 0.45 are unsupported in this mode. Oversampled radial lines
and axial interpolation can cost more than sampled projection on wide
detectors, so measure throughput on the intended field of view.

### Directional Huber total variation

[DirectionalTV](../include/vc_tomography/directional_tv.hpp) is a Huber total-variation penalty on a voxel
volume that follows the local layering. It finds the sheet normal at every voxel from the 3D structure tensor,
then allows a stronger penalty along a sheet than across it. Check gap contrast on independent data because
uncertain orientations can still smooth across a gap. It runs on the CPU (OpenMP) and on CUDA with the same
kernels, holds its arrays on one device, and takes device arrays (for example torch CUDA tensors) in place.

```python
import numpy as np
from vc_tomography.regularization import DirectionalTV, DirectionalTVWeights

volume = np.random.default_rng(0).random((25, 256, 256), dtype=np.float32)   # z, y, x
tv = DirectionalTV(volume.shape, device="auto")
tv.orient(volume, gradient_sigma=0.8, integration_sigma=1.6, floor=1e-5)
weights = DirectionalTVWeights(tangent=1e-3, normal=1e-4, isotropic=1e-4, huber=2e-3)

value = tv.value(volume, weights)
gradient = np.empty_like(volume)
tv.gradient_into(volume, gradient, weights)             # returns the value too
smoothed = np.empty_like(volume)
tv.prox_into(volume, smoothed, 1.0, weights, iterations=8, positive=True)
normals, confidence = tv.orientation()                  # int8 [z, y, x, 3] (127 is one), uint8 (255 is one)
```

For a direct ray plan with `xy_bin=1`, `plan.normal_projection(w, normals)`
integrates a float32 voxel weight times the squared cosine between the
ray and the normal. This uses the same interpolation and detector and
exposure samples as `plan.forward(w)`. The components point along increasing
array X, Y and Z indices. The operator normalizes each packed vector,
treats either sign identically and gives a zero vector zero contribution.
With zero weights at undefined normals, subtract the result from
`plan.forward(w)` to get the complementary grazing exposure. The C++
method uses device-resident pointers on CUDA. Python stages the arrays
from host memory.

`orient` smooths the volume with a Gaussian of `gradient_sigma` voxels, takes the gradient at the centre of
every 2 × 2 × 2 cell, averages its six products with a Gaussian of `integration_sigma`, and stores the
eigenvector of the largest eigenvalue as the normal `n`, with the confidence
`c = (μ1 − μ2) / (μ1 + μ2 + floor)` of the two largest eigenvalues. `floor` is in squared volume units per
voxel² and keeps flat, noisy regions at low confidence. The field takes 4 bytes per voxel and is computed in
blocks of rows; it does not depend on the block size.

The penalty is

```text
R(u) = Σ voxels ((1 − c)·isotropic + c·normal) · H(|∇u|)  +  Σ cells c · max(tangent − normal, 0) · H(|G − (G·n) n|)
```

where `∇u` are forward differences, `G` is the gradient at the centre of a cell and `H(t)` is `t²/(2·huber)`
up to `huber` and `t − huber/2` beyond. Where the field is not confident the penalty falls back to the
`isotropic` weight. Without a field, or with the three weights equal, it is plain isotropic Huber-TV.
`difference_scale` in the constructor multiplies the x, y and z differences, for anisotropic voxels.

`gradient_into` gives the gradient to add to a data term's voxel gradient. `prox_into` solves
`argmin_u ½|u − volume|² + step·R(u)`, optionally with `u ≥ 0`, by accelerated projected gradient steps; it
needs two more volumes of scratch, which `release_scratch()` returns. Orient once on the starting volume, or
again as the reconstruction changes; the weights and the field are independent of each other.

On a 25 × 6,528 × 3,456 slab (564 million voxels) on an RTX 5090, `orient` takes 0.34 s, one gradient 0.04 s
and eight proximal iterations 0.38 s.

#### Use a fixed field during joint reconstruction

Pass both `tv` and `tv_weights` to select accelerated proximal updates on a contiguous voxel slab.
Create the operator on the same device as the scans and orient it from a training-only volume.

```python
from vc_tomography import projector as P

tv = DirectionalTV(start.shape, device=train_scans[0].plan.device)
tv.orient(start, gradient_sigma=.8, integration_sigma=2.5, floor=1e-5)
fit = P.joint_reconstruct(train_scans, initial_volume=start, iterations=12,
                          ramp_limit=512, gram_steps=6, gram_rank=3, gram_tiles=(2, 3),
                          tv=tv, tv_weights=weights, prox_iterations=8, positive=True)
```

In C++, pass a `projection::JointProximal prox{tv, weights, 8, true}` to
`projection::joint_reconstruct(scans, options, &prox)`. The caller owns the TV operator.
Omitting the proximal options preserves unconstrained CGLS. With zero TV weights the proximal
path retains its own step rule and optional nonnegativity constraint.

At the FISTA extrapolation point `y`, let `g = Aᵀ W (b − A y) − ridge (y − start)` and
`z = M g`, with M the identity, ramp or local Gram filter. Use the quadratic line minimum
`α = (gᵀ z) / (‖√W A z‖² + ridge ‖z‖²)` and apply the Euclidean prox to `y + α z` with step
one. A zero gradient skips the data update. The TV weights specify shrinkage per outer step in
volume units. Only the data direction is preconditioned, so standard fixed-step FISTA convergence
guarantees do not apply. Each iteration uses two forward projections and one adjoint. A requested
checkpoint or the last step reprojects the accepted density for its reported training RMS.
The prox reuses the filtered direction and, when it holds at least one volume, the detector
residual as workspaces. Each available workspace saves one volume of temporary storage.

### Fourier projection for nearly parallel beams

The default projector traces individual rays. On a wide, shallow slab the cost
of walking the length of every ray can dominate a solve. Select the approximate
Fourier-slice operator by giving one integer direction group per detector
window. For instance, when several windows in an exposure share a nominal
direction, use the following with the **training** detector.

```python
def spectral_plan(acq, geometry, grid, detector, direction_ids, xy_bin=1, device="auto"):
    _, groups = np.unique(direction_ids, return_inverse=True)
    return P.Projector(acq, geometry, grid, detector, device=device,
                       xy_bin=xy_bin, fourier_groups=groups.tolist())
```

Use a one-dimensional list of dense, zero-based IDs. By default, assign
distinct groups to opposite directions. In C++ pass the group vector after
`xy_bin` to `projection::Projector`. An empty vector selects ray tracing.

With `fourier_bidirectional=True`, two nearly antiparallel groups can
share an ID. In C++ pass `true` after the tap count. Both traversals
sample the same line of the transverse spectrum in reverse order. The
plan gives the group a common orientation and keeps the signed depth
derivative of each ray. Each subray retains its own encoder position,
row time, distortion, detector offset, beam direction and helical height.
Keep both sets of measurements. Never fold the acquisition trajectory
modulo 180 degrees or assume that two frames half a turn apart match.
Choose candidate groups from calibrated beam directions. Check errors
against separate groups since sharing a line between slightly different
headings changes the approximation. The same drift limit applies in both
directions.

Each Z plane needs one padded transverse FFT. Kaiser–Bessel interpolation
samples its spectrum on the radial lines. First and second directional
derivatives give the linear and quadratic moments along the beam. They let the
projector interpolate between three depth samples of the calibrated detector
response. At each sample, the projector interpolates across columns and heights.
The adjoint transposes these steps, including binning, padding and weighting.
CPU and CUDA use the same gridding rules. A plan caches the Z support of each
detector row and skips planes that no subray reaches.

The default uses six taps per axis with at least 1.5× padding. To reduce the
cost of applying a fitted filter to a correction, set `fourier_taps=4` when
constructing the plan. In C++ pass `4` after the group vector. This samples
16 grid points per frequency with at least 1.375× padding, compared with
36 in the default. Both use the same arithmetic precision, depth moments
and deterministic sums. The shorter kernel increases interpolation error,
especially near the field boundary. Keep the same operator in both halves
of a forward/transpose pair. Check predictions and representative images
before transferring a fit between kernels.

This approximation supports line integrals on a contiguous slab. Use the ray
operator for transmission, packed disjoint slabs and geometry refinement.
The plan rejects a group if the transverse and axial drift from the central
to either outer depth sample exceeds two grid cells in Euclidean distance.
That guard does **not** bound positioning error. Subdivide groups or use ray
tracing if divergence or tilt is appreciable. Discretization and the radial
Nyquist cutoff change the response near sharp edges. Validate predictions
with the original ray operator at the measured, excluded detector locations.

#### Fourier projection of Gaussians with a common shape

Pass `fourier_gaussian` to project a regular 3D grid of **peak strengths**.
The grid origin is the first centre. Spacing is the centre separation.
The six numbers are the lower triangular factor of the covariance in
grid index units in the same order as the last six component columns of
`gaussian_volume`. In C++ pass this vector after `fourier_bidirectional`.

```python
plan = P.Projector(acq, geometry, centres, detector, device=device,
                   fourier_groups=groups.tolist(),
                   fourier_gaussian=(.7, 0., .7, 0., 0., .6375))
prediction = plan.forward(peaks)
gradient = plan.adjoint(prediction - measured)
fit = P.joint_reconstruct([P.JointScan(plan, measured)],
                          initial_volume=peaks, iterations=3)
fitted_peaks = fit["volume"]
```

Keep the same centre indexing and shape in every registered plan used by
the joint solve. The adjoint acts on strengths only. To allow each centre
and its orientation to change independently use `fit_gaussians` with ray
plans. To check the Fourier approximation, pass the same peaks, XYZ indices
and factor to `forward_gaussians` on a ray plan for the centre grid.

The projector conditions each 3D Gaussian on height. At fixed height its
transverse centre shifts linearly with height and its conditional XY
covariance S stays constant. The transverse transform of one plane of
centres is the FFT of its strengths times
`2π sqrt(det S) exp(-2π² fᵀ S f)` for a frequency vector f in cycles per
grid step. The product rule supplies both depth derivatives. The detector
evaluates the shifted planes and axial Gaussian on each calibrated ray.
This avoids expanding the strengths into a fine voxel array.

Use `xy_bin=1`. Conditional XY standard deviations along both principal
axes must be at least 0.45 grid steps. The plan samples each radial line
at four points per grid step using the periodic strength spectrum,
interpolates it cubically, and truncates axial support at six standard
deviations. Gaussian tails extend beyond the outermost centres. Check
the approximation on the intended geometry, especially for narrow axial
widths or large changes in height along a ray.

### Fourier backprojection of a dense starting slice

After gathering rows for a physical sample height with `slice_rows`, a
`MosaicCanvas` can use a simpler inverse for its parallel, ramp-filtered
rows. Set `CanvasConfig::bp_interp` in C++ or pass the corresponding
constructor option in Python.

```python
canvas = MosaicCanvas(n_angles, tiles, pixel_size_m, device=device,
                      rebin_angles=True, rebin_kernel="measured",
                      bp_interp="fourier6")
```

Supply the same measured angles, values and weights as for spatial FBP.
The canvas keeps its original angular quadrature, completion, filtering
and coverage rules. Each filtered row contributes one Fourier line at
its actual output angle. The lines share the projector's gridding and
integer summation. One inverse transform and a correction for the
gridding window produce the slice. Each stencil sums to one so that
the center retains the sum of the central row samples, up to numerical
rounding. The input still needs the helical row selection for each
exposure. This optimization only applies after that step.

`fourier6` uses a six-sample kernel on each axis. `fourier4` uses
a smaller transform and four samples. Both approximate band-limited
interpolation, ignore `bp_oversample` and can change edge ringing and
fine detail. For either mode even a small crop uses the full canvas FFT
so that its pixels agree with the corresponding full image. Spatial
FBP remains the default and can be preferable for small crops. Compare
the final projections on excluded views when changing how a dense
starting volume is reconstructed.

For a finer in-plane grid, set `CanvasConfig::output_pixel_size_m` or
pass the same keyword to `MosaicCanvas`. For example, this evaluates
the filtered rows of an 8.139 µm scan directly at 4 µm intervals.

```python
canvas = MosaicCanvas(n_angles, tiles, pixel_size_m=8.139e-6,
                      output_pixel_size_m=4e-6, device=device,
                      rebin_kernel="measured", bp_interp="fourier6")
```

Both Fourier kernels and their ROI modes support this on CPU and CUDA.
Zero (the default) preserves the input pitch. A specified pitch must be
positive and at most the detector pitch. The input `half`, tile coordinates,
exposure fade and `sinogram_size` stay in detector pixels. The returned
`half`, `size` and slice ROI use output pixels. With a pitch ratio
`step = output_pixel_size_m / pixel_size_m`, the output half-width is
`floor(half / step)` and the rotation axis remains on the central pixel.
This changes neither the helical height nor the detector bandwidth.
For a fixed field, full-canvas FFT storage scales approximately with the
inverse square of the output pitch.

For a rectangular field much smaller than the canvas, set
`bp_interp="fourier6_roi"` or `"fourier4_roi"`. The canvas still assembles
and ramp-filters the full detector rows. Let `(dx, dy)` be the displacement
of the rectangle's center from the sinogram center in canvas pixels. A
Fourier sample at signed frequency `f` cycles per pixel along direction
`(c, s)` gets a phase factor `exp(2π i f (c dx + s dy))`. This translates
the output coordinates before gridding. The inverse FFT and gridding
window then need only cover the requested rectangle, with the original
oversampling factor. Sensor pitch, detector support, exposure times and
individual helical heights stay unchanged.

The shift is exact for the sampled trigonometric series. Interpolation
onto a different grid changes numerical errors, particularly near the
edges of each rectangle. Use the full-canvas modes for identically
matching pixels between overlapping crops. Repeated rectangles of one
size reuse the transform plans even when the center moves.

To weight the measured lines by frequency, pass `ramp_gain` to the
constructor or set `CanvasConfig::ramp_gain` in C++. This table multiplies
the chosen ramp and its window once at setup, before backprojection, with
no extra FFT. It works with spatial and Fourier interpolation. A nonempty
table has at least two finite values, linearly interpolated from DC
to the sinogram Nyquist frequency. For example, `[0, 0, 1, 1, 0]`
suppresses low frequencies and tapers the highest ones. With frequencies
in cycles/mm and spacing in mm, evaluate a calibrated response at
`np.linspace(0, 0.5 / spacing, count)`. Check the spacing of each scan
before transferring a response between grids.

In an ideal parallel scan a radial weighting on an image is equivalent
to weighting each projection line at the same physical frequencies.
Complementary gains therefore give a direct approximation for combining
registered scans. They are also useful on measured projection residuals.
Truncation, spatial warps, incomplete coverage and the variation of a
helical beam across a row break the exact equivalence. Use independent
detector predictions to test these approximations.

### Fewer angles in a coarse correction

A dense starting volume can use every training view in FBP and a smaller
angular system for a subsequent low-resolution correction. First predict
each original window at its own calibrated helical pose. For an initial
estimate `x0` and measured line integrals `y_i`, form `r_i = y_i - A_i x0`.
If the same linear operator `B` applies to a group of `m` residuals, then

```text
sum_i ||B d - r_i||² = m ||B d - mean(r)||² + sum_i ||r_i - mean(r)||².
```

The last term is independent of the correction `d`. Replacing nearby
operators by one representative is an approximation. Compare the result
on original, excluded detector windows before increasing the group size.

```python
def correct_dense_start(acq, geometry, grid, detector, observed, x0,
                        group_size, max_angle, max_height, iterations, device):
    original = P.Projector(acq, geometry, grid, detector, device=device)
    r = observed - original.forward(x0)
    group = P.group_residuals(acq, geometry, detector, r, group_size,
                              max_angle=max_angle, max_height=max_height, device=device)
    coarse = P.Projector(acq, geometry, grid, group.detector, device=device)
    data = P.JointScan(coarse, group.values, group.weights)
    update = P.joint_reconstruct([data], iterations=iterations, ramp_limit=4.)
    return x0 + update["volume"]
```

In C++ use `projection::group_residuals` from `vc_tomography/projector.hpp`.
Both interfaces expect finite, equal-variance residuals without masks.
The windows must start at a common column on one scan and stretch, in
increasing frame order. Detector rows can follow the helical trajectory.
The output uses the measured frame nearest the mean beam direction in
each consecutive group. A fractional row adjustment matches the mean
height of the central rays where they pass closest to the rotation axis.
Read back the selected windows with `group.detector.views`.

The caller sets limits on angular span in radians (less than π) and
central-ray height span in stored pixels. The angle check also includes
recorded encoder travel across skipped frames. The code rejects a group
outside the limits. Accumulation uses double precision on CPU and CUDA.
Each output pixel has weight equal to its group's actual count, including
the last partial group. This preserves the scale of the data term relative
to regularization. The reported training RMS is for grouped residuals.
Always evaluate the final volume using the original detector and geometry.

### A calibrated single-pass estimate

For a fixed geometry the joint normal equation is
`(sum A_s.T W_s A_s + ridge I) delta = sum A_s.T W_s b_s`, with the scan
multiplier included in `W_s`. Here `b_s` is the residual after projecting a
fixed background. Complete parallel-beam coverage with shift-invariant
sampling would allow frequency-wise inversion. Finite tiles, varying
sensitivity, helical motion and detector masks couple frequencies in a real
scan. The direct estimator approximates that inverse by one radial filter
per scan and one scalar per detector window. It requires no iterative solve
when applying a fitted model.

```python
def calibrate_direct(training_scans, patch_origins, ridge, ramp_limit):
    ref = P.joint_reconstruct(training_scans, iterations=4,
                              ridge=ridge, ramp_limit=ramp_limit)["volume"]
    return P.fit_backprojection(training_scans, ref, patch_origins,
                                side=512, updates=3, regularization=3.e-4)

def reconstruct_direct(scans, model, background):
    correction = P.joint_backproject(scans, **model)
    return background + correction
```

Both sets of scans use Fourier plans and measured residuals. Supply only
the **correction** as the reference. Choose representative square patches
by their integer `(z, y, x)` origins and an even side length of at least eight.
Fitting removes each patch's weighted mean, applies a Hann window and solves
a regularized least-squares problem across scans in each radial frequency
band. The optional updates compare projections of the reference and the
trial estimate to compensate for uneven sensitivity. They use the training
data and masks. The fit regularization is relative to each channel's spectral
power and is separate from the reconstruction ridge.

In C++ call `projection::fit_backprojection` and pass the resulting
`BackprojectionModel` fields to `projection::joint_backproject(scans,
model.gains, model.view_weights)`. Python returns a dictionary with those two
fields. Each filter samples DC through 0.5 cycles per **binned** transverse
voxel at equal intervals. For a single plan, `filtered_backproject` applies
the filter during the adjoint. Without filters or view multipliers,
`joint_backproject(scans)` returns the weighted right-hand side alone.
To reuse a host buffer across slabs, supply a writable, C-contiguous
float32 array of the grid shape as `out=` in Python or use
`projection::joint_backproject_into` in C++. Put the unbinned scan first
to let subsequent binned scans add directly into the fine volume.

Reuse a fit only with corresponding detector windows in the same order,
comparable angular and axial coverage, and unchanged attenuation units,
pitch, preprocessing and weighting. Recompute the ray geometry and residuals
at each height. Check edge planes, distant heights and withheld exposures
before using one fit for a long helix. Report calibration separately from
application time. For weakly constrained fine structure, compare with the
iterative reconstruction and independent high-resolution exposures.

### Balance the two scans by prediction error

With the geometry, detector filters, masks and view weights fixed, a
direct backprojection is linear in its gridded line gains. Choose a small
set of additive changes to these gains, such as three overlapping bands
on the sparse scan and one multiplier on the dense scan. For calibration,
reconstruct the fixed term and each component and project them onto
separate development views in both scans. Include the background only
in the fixed term. For an affine operation such as `CoarseBackground`,
subtract the zero-gain result from each component. Keep the final test
exposures out of this calculation.

For each scan form columns `[r, p1, ..., pk]`, where `r` is the fixed
prediction minus the observations, and `pj` is a component prediction.
Apply any linear detector response or within-row difference consistently
to the predictions and observations. Accumulate their weighted inner
products in a small Gram matrix, normalized by a positive reference
squared error from that scan. For example, use paired valid samples
and a reference reconstruction evaluated on the same development views.

```python
def prediction_gram(blocks):
    gram, energy = 0., 0.
    for residual, components, weights, reference_residual in blocks:
        w = np.asarray(weights, dtype=np.float64).ravel()
        if not np.isfinite(w).all() or (w < 0).any():
            raise ValueError("expected finite, nonnegative weights")
        use = w > 0
        cols = np.stack([x.ravel()[use] for x in (residual, *components)])
        a = cols.astype(np.float64) * np.sqrt(w[use])
        gram += a @ a.T
        ref = reference_residual.ravel()[use].astype(np.float64)
        energy += (w[use] * ref) @ ref
    if not np.isfinite(energy) or energy <= 0:
        raise ValueError("expected positive reference error")
    return gram / energy

fit = P.fit_projection_gains(prediction_gram(sparse_blocks),
                             prediction_gram(dense_blocks))
# With gains for each scan arranged as (components, line frequencies)
gains = [fixed + np.asarray(fit["gains"]) @ bands
         for fixed, bands in zip(fixed_gains, component_gains, strict=True)]
result = P.joint_backproject(scans, **dict(model, gains=gains))
```

In C++ pass the two square matrices in row-major order to
`projection::fit_projection_gains`. With `v = [1, gains...]`, each
normalized squared error equals `v.T @ gram @ v`. A fixed
`sparse_weight` between zero and one selects a weighted mean of these
errors. By default the solver minimizes the larger error. Both objectives
include `regularization * sum((gains - 1)**2)`, with positive
regularization. The solver checks the endpoints and bisects the weight
until the two errors match at the weighted minimum. This solves the
small convex problem on the CPU. The expensive backprojections and
forward projections can use either device and are independent of the
weight. Changing a weight reuses both Gram matrices. Report the time
to build those matrices separately. The optimum applies only to the
chosen components and calibration data.

To retune an existing filter while keeping its finest band fixed, use the
current lower bands as the components. Let `e` be the complete current
prediction minus the observations. For each adjustable band, compute
`pj` with that band's original amplitude and without the fixed background.
The new error is `e + sum((gj - 1) * pj)`. Use `e - sum(pj)` as the first
column of the Gram matrix. This keeps the finest band and the background
in the fixed term, and centers the penalty on the original response. Fold
the fitted multipliers back into the line filter before applying it to
other planes. The number of backprojections per plane stays the same.
Rebuild the components if the starting volume, geometry or data weights
change, and check a combined reconstruction against the quadratic prediction.

To prioritize sparse detail while limiting dense error, use
`fit_projection_gains(h, l, dense_limit=1., regularization=.002)`
with the same normalized Gram matrices. This minimizes the sparse
squared error plus the penalty, subject to the dense squared error
plus the **same penalty** staying at or below the bound. With the
normalization above, a bound of one uses the dense reference error
as the budget. The returned `squared_errors` omit the penalty.
The solver finds the largest feasible sparse weight by bisection.
Regularized dense error increases monotonically along this curve
and regularized sparse error decreases. A bound below the minimum
regularized dense error raises an exception. Omit `sparse_weight`
when specifying a bound. This is a constraint on the development
views alone. Check both errors separately on excluded views.

### Split the filter across detector rows and Fourier lines

For complete, uniformly sampled parallel rays, multiplication by a radial
response in the image spectrum corresponds to the same one-dimensional
response on each projection line. In that idealization a positive factor
`C(f)` can be applied to a measured line and divided out of its gridded
line filter. A rising `C` emphasizes detail before interpolation. Masks,
finite windows, spatially varying weights and calibrated ray positions
break the equivalence. Changing the split can change both signal and noise.
Treat it as a new estimator and check it on excluded measurements.

Use `detector_gains` to set the initial measured-row filters independently
of `gains`. The following example splits the first scan's response using
a smooth ramp with a finite inverse at zero frequency. Both pitches are
in micrometres, including the applicable binning. The detector pitch is
the sample spacing projected into object coordinates. The voxel pitch
is the spacing on the transverse Fourier grid before padding. Use
`projection::split_backprojection_filter` in C++ or
`P.split_backprojection_filter` in Python. The returned tables are
ready for either CPU or CUDA. In the example we convert both pitches
to millimetres so the knee and transition use cycles/mm.

```python
def split_response(model, width, detector_pitch_um, voxel_pitch_um, knee_per_mm,
                   fine_gain=1.):
    lines = list(model["gains"])
    rows = [[] for _ in lines]
    fg = np.linspace(0., 500. / voxel_pitch_um, len(lines[0]))
    transition = .5 - .5 * np.cos(np.pi * np.clip((fg - 40.) / 15., 0., 1.))
    scale = 1. + (fine_gain - 1.) * transition
    lines[0], rows[0] = P.split_backprojection_filter(
        lines[0], width, detector_pitch=detector_pitch_um / 1000.,
        voxel_pitch=voxel_pitch_um / 1000., knee=knee_per_mm, factors=scale)
    return dict(model, gains=lines, detector_gains=rows)

# scans[0] uses native transverse sampling and a Fourier plan.
filters = split_response(model, scans[0].values.shape[-1], 2.396, 2.396, 6.)
correction = P.joint_backproject(scans, **filters)
```

With the default `fine_gain=1.` the split preserves the ideal response.
An optional `fine_gain=1.5` raises the first scan's response smoothly from
1× at 40 cycles/mm to 1.5× above 55 cycles/mm. These example frequencies
depend on the acquisition. Test the effect on excluded angles from both scans.

Supply one entry per scan or omit the whole table. An empty entry disables
that detector filter. For a row of width `W` use `W+1` finite real gains at
nonnegative frequencies of a symmetric extension to `2*W`. Zero-weight
samples are masked before filtering, then pixel, view and scan weights
are applied to the cropped result. The C++ functions take
`detector_gains` after the optional residual pass. This initial filter
affects only the first backprojection. Any residual update uses the
original measurements and its own optional detector filter.

To calibrate a single fine-band multiplier, freeze all geometry, masks,
view weights, detector filters and other line gains. Let `t` range
smoothly from zero below the band to one inside it. Use factors
`1 - t` and `1` to reconstruct the endpoints. Project each endpoint
onto a separate set of development rays. Apply the same linear
response and frequency mask to both predictions and the measurements.
Call the results `p0`, `p1` and `y`. With `d = p1 - p0`, the real
least-squares multiplier in [0, 1] is

```text
clip(real(d* W (y - p0)) / real(d* W d), 0, 1)
```

Here `*` denotes conjugate transpose. A zero denominator means the
measurements contain no information about this multiplier. Apply a
fitted multiplier `a` as `factors=1 + (a - 1) * t`. It changes the
line filter with no further projection pass at application time.
This formula assumes a linear measurement model. Exponential
transmission and geometry updates invalidate the affine interpolation.
Verify the final reconstruction on different exposures, including both
the target band and the full detector signal.

### Limit the coarse contribution to its measured bandwidth

Upsampling a coarse volume or expanding a binned adjoint can introduce
high-frequency replicas. For a direct estimate around a registered coarse
volume, pass `CoarseBackground` to filter that component in the reconstruction
plane. Given the resampled prior `p`, fine update `h`, coarse update `l` and
filter `R`, the result is `h + R(p + l)`. The high-resolution measurements
can still supply frequencies outside the coarse grid's passband.

```python
def reconstruct_with_band_limit(scans, model, coarse_grid, registered_prior):
    # Scans contain residual line integrals relative to the registered prior.
    background = P.CoarseBackground(scan=1, grid=coarse_grid, values=registered_prior)
    return P.joint_backproject(scans, **model, background=background)
```

`scan` indexes the coarse measurement block in `scans`, starting at zero.
Describe the prior with a contiguous grid in that block's coordinates and
length units. Signed spacing accounts for axis reversal. Apply any other
registration beforehand. The prior and output buffers must be disjoint.
In C++ pass a pointer to `projection::CoarseBackground` after the view weights.

When the dense reconstruction is already available, its update can be
omitted entirely. Pass `scan=None` in Python or `std::nullopt` in C++.
Use the coordinate system of the first remaining scan for the prior.
The result is `h + R(p)` for one sparse residual block. All supplied
adjoints are outside the taper. Form the sparse residuals relative to the
registered prior as before. This still requires projecting the prior
at the calibrated sparse poses. It avoids forming and backprojecting
the dense residual. With filters fitted for this restricted estimator,
the call becomes

```python
fixed = P.CoarseBackground(None, registered_grid, registered_prior)
volume = P.joint_backproject([sparse_residual], background=fixed, **sparse_model)
```

To evaluate this restriction from a linear calibration, remove the
dense update column and its corresponding Gram row from **both** scans'
calibration products. Keep the dense validation observations. The
omission is exact for zero dense residuals. For real data it changes
the estimator. Compare predictions on both scans before reusing it.

The solver linearly samples the prior onto the fine grid. A separable cosine
taper covers the last `transition` fraction of the coarse Nyquist interval
on each transverse axis, defaulting to 0.08. The FFT uses symmetric padding.
`padded=(height, width)` can override the automatic FFT dimensions. Processing
uses one fine plane at a time on the plan's device. This defines a sampling
limit. Detector resolving power must be measured separately.

To reduce the cost of expanding the coarse branch, set
`CoarseBackground.spatial_radius` to a positive number of fine pixels.
For example, `background._replace(spatial_radius=96)` selects a finite
filter in Python. The default of zero keeps the full 2D FFT. The finite
filter uses the same one-dimensional passbands. It truncates each impulse
to lags from `-radius` through `radius`, applies a raised cosine over
the outer third and normalizes its sum to one. When overriding `padded`,
allow at least `radius` pixels of padding on each edge.

This works because the transverse filter and both interpolation operators
are separable. The solver combines their coefficients before reading voxels.
It mixes heights on the registered grid, processes the two coarse inputs
along X and sums the Y results directly into the output. CPU and CUDA
use the same coefficient tables. The finite response changes the frequency
roll-off and allows some leakage. Compare against the default with the
actual pitch ratio, taper, edges and excluded measurements. A narrower
transition or coarser source grid generally needs a longer filter.

The default result includes the background. For checking predictions against
separately projected background rays, set `correction_only=True` to return
`h + R(p + l) - p`. This keeps the interpolation correction in the residual.
Apply the same convention when comparing held-out detector errors.

### Correct the remaining sparse detector error

Use `ResidualPass` for an extra forward and filtered transpose on the
high-resolution acquisition. Given the current estimate of the correction
`x`, its training measurements `b` and its projector `A`, add the filtered
transpose of `W (b - A x)`. This reuses the calibrated scan, window and
pixel weights. Pass the complete filter response for this update. For example,
the following helper keeps the fitted gain above a chosen frequency and
smoothly tapers the low frequencies to zero.

```python
def detail_pass(scans, model, background, pitch_um, low, high):
    # Scan 0 has xy_bin=1 and square transverse voxels. Frequencies are cycles/mm.
    gain = np.asarray(model["gains"][0])
    f = np.linspace(0., 500. / pitch_um, len(gain))
    if not 0 <= low < high <= f[-1]:
        raise ValueError("expected ordered frequencies within the passband")
    w = .5 - .5 * np.cos(np.pi * np.clip((f - low) / (high - low), 0., 1.))
    update = P.ResidualPass(0, (gain * w).tolist())
    return P.joint_backproject(scans, **model, background=background, residual=update)
```

Alternatively, select the band on the measured detector rows before
weighting and gridding. This order matters for nonuniform or truncated
detector windows. The optional third field `detector_gain` takes one real
coefficient per nonnegative frequency on a symmetric extension of each
row from `W` to `2*W` samples. Use the detector pitch, including column
binning, for this filter. The original `gain` still applies on the gridded
lines in units of the transverse voxel spacing.

```python
def detector_detail_pass(scans, model, background, detector_pitch_um, low, high):
    width = scans[0].values.shape[-1]
    f = np.fft.rfftfreq(2 * width, d=detector_pitch_um / 1000.)
    if not 0 <= low < high <= f[-1]:
        raise ValueError("expected ordered detector frequencies within the passband")
    w = .5 - .5 * np.cos(np.pi * np.clip((f - low) / (high - low), 0., 1.))
    update = P.ResidualPass(0, model["gains"][0], detector_gain=w.tolist())
    return P.joint_backproject(scans, **model, background=background, residual=update)
```

The solver masks zero-weight samples before filtering and applies the
weights after filtering. Each row is independent. Edges of windows and
gaps in coverage can affect the result within the filter's support.

Set `iterations=2` on `ResidualPass` to apply two corrections after the
initial joint estimate. The default is one. Each iteration projects the
updated volume, forms a new residual from the original measurements and
applies the same filters. The solver reuses the plans and volume storage.
Large gains or repeated updates can amplify noise or diverge. Compare the
iteration counts on development views before evaluating reserved angles.

The chosen scan must use a Fourier plan and differ from the background
scan. In C++, pass a pointer to `projection::ResidualPass` as the last
argument of `joint_backproject` or `joint_backproject_into`. Either path
reuses the detector storage and accumulates the filtered update directly
into the existing volume. With a background, the forward step uses only
the correction. The default output restores the resampled prior once,
after the last update. Set `correction_only` to retain the correction alone.
Select the transition and gain on development angles. Check independent
detector errors for each acquisition, since improving one can worsen the other.

## Reconstruct, refine and predict unseen exposures

Split **whole exposures** before computing any geometry or intensity correction from projection pixels.
For a single-scan test, start from that acquisition's metadata and its own training exposures.
Exclude all test frames and the support of any registration or interpolation that touches them
from axis initialization, row timing, map and response fits, reconstruction and refinement.
Keep any reference volume, pose or detector model learned from another scan out of that process.
For an evaluation across independently calibrated tiles, consider withholding the corresponding
angles in every tile.
Keep a validation set for selecting bounds, iteration counts, preprocessing and voxel size. Only after
those choices are frozen should the final test images be read.

Check the open beam and corresponding rays on overlapping tiles for intensity changes during
storage-ring refills. A delayed beam-current monitor can affect many columns at once. A measured
delay can be applied to the complete current trace with
[`calibration.align_monitor_current`](calibration.md#intensity-calibration) before sparse sampling.
This timing correction is separate from the rolling shutter delay between detector rows.

In this example the caller supplies disjoint view tables, measured training line integrals and the volume
grid. `load_test` reads the hidden observations in the same order and applies the same fixed intensity
corrections as for the training data.

```python
def evaluate(data, grid, train_views, test_views, train_values, load_test):
    acquisition, initial, gates = data
    windows = train_values.shape[1:]
    train = P.Detector(train_views, windows, samples=(1, 1, 3), exposure=gates)
    test = P.Detector(test_views, windows, samples=(1, 1, 3), exposure=gates)
    fit = P.refine(
        acquisition, initial, grid, train,
        np.ascontiguousarray(train_values, dtype=np.float32),
        bounds={"scan0.axis": 0.5, "row_time": 0.00005, "pitch": 0.00002},
        held_out=test, cycles=3, iterations=12, matching_steps=2,
        samples=32768, prior=0.02, device="auto",
    )
    observed = np.ascontiguousarray(load_test(test_views), dtype=np.float32)
    before, after = [
        P.score(test, fit[key], observed, margin=4)
        for key in ("initial_prediction", "prediction")
    ]
    common = before["accepted"] & after["accepted"]
    for score in (before, after):
        print(score["rms"], score["relative_rms"], score["bias"])
        print("accepted", score["accepted"].sum(), "of", len(test_views))
        if common.any():
            shifts = score["shifts"][common]
            distances = np.linalg.norm(shifts, axis=1)
            print("paired windows", len(shifts), "mean row and column", shifts.mean(axis=0))
            print("median and p95 distance", np.percentile(distances, [50, 95]))
    return fit, before, after
```

The example bounds are illustrative. Choose them using motor, timing and detector uncertainties.
The train and test windows can have different sampling and dimensions. `refine` refuses any common
`(scan, stretch, frame)` even at different rows or columns. It never takes the held-out measurements.
It cannot check the provenance of a user-supplied initial model, flat field, preprocessing or choice of
field of view. Independently calibrated intensity data are useful here. Include the full attenuating
support of the rays in the grid. A truncated volume or unmodelled propagation contrast can bias the fit.

Each cycle starts from the same estimate with weighted conjugate gradients for least squares (CGLS).
The default is zero. For a faster start, pass a finite float32 `initial_volume` on the reconstruction
grid, computed exclusively from training data. Every cycle reprojects this estimate under its
current geometry and solves for an additive correction. The result includes both terms.
The caller is responsible for keeping the starting estimate independent of held-out frames. An optional
nonnegative array of inverse variances has the training shape. A zero weight excludes a sample, including
a missing value. The optional `ridge` multiplies the squared Euclidean norm of the correction. The solver
permits signed densities. Early stopping matters in sparse data. With `cycles=0, bounds={}` this gives
a fixed-geometry reconstruction.

For a full-resolution FBP stack, geometry fitting alone can be much cheaper than
iterating over the entire volume. Set `initial_volume=stack, cycles=1, iterations=0`
and use the training windows directly for matching. Leave `matching`, `ridge` and
`ramp_limit` at their defaults. The solver traces only the sampled training rays
and any requested held-out rays. It keeps the volume fixed and skips the CGLS buffers.
The input is unchanged. The returned `volume` is empty in C++ and `None` in Python.
Use `steps` for the sampled matching cost. There is no full `training_rms` in this mode.
To alternate, rebuild the stack from training data with the returned geometry and
repeat. Bounds are relative to the start of each call and must account for updates
already made if the experiment has a fixed total correction budget.

For large transverse grids, `ramp_limit` above 1 enables a positive Fourier preconditioner on
each XY plane of the CGLS gradient. The gain rises from 1 at DC as
`sqrt(1 + (2 L f)^2)`, capped at `ramp_limit`, where L is the longer padded side and f is the
radial spatial frequency in reciprocal length units. This changes the sequence of iterates.
It preserves the objective and its unique solution when the normal matrix is positive definite.
Use validation views to select both the cap and stopping point. Aggressive high-frequency gain
can amplify sparse-view artifacts. The default of 1 skips the FFT.

Geometry updates use a fixed, deterministic stratified sample of the positive-weight training pixels.
To update geometry at native resolution while solving the volume on binned training data, pass
`matching=P.Measurements(detector, values, weights)` to `P.refine`. These additional training windows
can have their own shape, exposure quadrature and optional weights. For example, use native rows
from the centre of the slab, keeping extra rows for reconstruction to reduce boundary effects.
Only the matching step uses these values. The held-out frames must be disjoint from both sets.
The native call is `p::refine(acq, geometry, grid, {train, values, weights}, options, held, device, matching)`
where `matching` points to a `p::Measurements` or is null.

### Constrain overlapping tiles

If a feature is visible in two training exposures at nearly the same or opposite angle, its
two rays should agree at the feature depth. This constrains relative tile alignment even when a
coarse reconstruction loses some of the feature's contrast. Supply the measured, subpixel
sightings in two N by 5 tables. The last argument gives an estimate of the feature's sample
position in the transverse plane, either one shared `(x, y)` or an N by 2 array.

```python
pairs = P.RayPairs(first_views, second_views, (centre_x, centre_y))
offsets = P.pair_offsets(acquisition, initial, pairs)
fit = P.refine(acquisition, initial, grid, train, train_values, held_out=test,
               bounds={"scan1.height": 1., "scan1.d0": 1., "scan1.d1": 1.},
               pairs=pairs, pair_scale=.003, pair_huber=.25)
```

The comparison plane is vertical, through the given point and normal to the bisector of the
two horizontal ray directions after aligning their signs. `pair_offsets` returns signed differences
of the second ray from the first in height and transverse position in pixels. Vary the depth
estimate to check sensitivity to parallax. For very different angles, an incorrect depth can
dominate the residual. A common shift of both views can cancel, so small differences alone cannot
establish absolute accuracy.

For a helix, a half-turn is only an angular search hint. The stage translates during the
rotation. Use the actual encoder height, angle and detector row of each sighting. In the
ideal parallel, untilted case, sample height is `row - H`, where `H` is the signed stage
coordinate in detector pixels. A stage change of −20 rows takes a feature from row 23
to row 3. In the calibrated model use both 3D rays to find the overlapping patch at the
estimated depth. Compare only common support. If reversing columns for registration,
convert the measured shift back to the original detector orientation. Beam pitch,
divergence and row timing can make the two lines disagree away from the comparison
plane. The forward projector evaluates both measurements independently.

One way to obtain the sightings from two overlapping tiles is to register equal-sized patches
at the same angle in both directions. The following example assumes unit detector steps,
aligned patch axes and equal image orientation. The tables give the upper left pixel centres
of the patches. Keep both images of each pair in the training split.

```python
def register_overlaps(view_a, view_b, a, b, xy):
    shape = a.shape[1:]
    ab = P.score(P.Detector(view_a, shape), a, b, margin=8, min_correlation=.7)
    ba = P.score(P.Detector(view_b, shape), b, a, margin=8, min_correlation=.7)
    keep = ab["accepted"] & ba["accepted"]
    keep &= np.linalg.norm(ab["shifts"] + ba["shifts"], axis=1) <= .25
    if not keep.any():
        raise ValueError("No reliable overlapping features")
    centre = (np.asarray(shape) - 1) / 2
    first = np.asarray(view_a, dtype=float)[keep]
    second = np.asarray(view_b, dtype=float)[keep]
    first[:, 3:] += centre
    second[:, 3:] += centre + .5 * (ab["shifts"] - ba["shifts"])[keep]
    return P.RayPairs(first, second, np.broadcast_to(xy, (len(keep), 2))[keep])
```

Use textured patches with enough surrounding area for the expected shift. The agreement of
reciprocal registrations measures repeatability. The illustrative rejection threshold of
0.25 pixels on this sum does not measure the positioning error of the fitted rays.

In C++, populate `MatchOptions::pairs` with `RayPair` records. Both endpoints are subject to the
held-out exposure check. Leave pairs empty and `pair_scale` at zero to disable this term.
Otherwise, `pair_scale` sets the equivalent line integral error for one pixel. The objective adds
its square times the **mean** Huber loss of the two-dimensional offset lengths to the weighted
mean loss on the image samples. The example scale is illustrative. Choose it on validation views.
The pair threshold `pair_huber` is in pixels. Step diagnostics include the unscaled RMS separation
in `pair_before` and `pair_after`. The overall robust RMS includes the scaled pair term.

### Matching loss and diagnostics

For projections with uncertain per-row levels, `column_lag=L` with a positive integer L matches
differences of samples L columns apart in the same window and row. Both endpoints need positive
weight. Their variances add. A constant additive row offset cancels in this matching step.
Reconstruction and prediction scoring still use the individual measurements.
For each subray the projector differentiates the integrated value with respect to its intercept and
direction. Central differences of the geometry alone map these derivatives to the requested controls.
The fit uses damped Gauss–Newton steps with backtracking, optional Huber threshold `huber` in line
integrals and an independent quadratic prior on each displacement divided by its bound. The cost at one
bound is `prior**2` times the initial matching cost. An active-set solve accounts for the effect
of a saturated parameter on the remaining free controls. The bounds limit **total** movement from the input.
After the last accepted change, reconstruction runs again with the same iteration budget as the baseline.

Inspect `training_rms`, `steps`, `changes` and the predictions. Each step records the robust matching
residual at fixed volume and the numerical rank of the column-normalized Jacobian before damping.
Full rank at a fixed volume cannot establish identifiability when the volume also changes. A parameter
at its limit, weak angular coverage, or a loss of agreement on unseen data warrants investigation.
`fit["geometry"]` can be saved with `json.dumps` and reused with the same acquisition. The native
equivalents are `p::geometry_json` and `p::parse_geometry`. This parameter object includes projector-specific
motion and divergence. Keep the original joint calibration for acquisition metadata and slice FBP.

Motion parameters whose time intervals affect disjoint residuals share a pair of finite
difference evaluations. The support check includes the full range of row times and shutter
offsets, and both endpoints of each matched pair. Each residual in such a group sees at
most one perturbed parameter. The normal equations still include all requested parameters.

### Separate row timing from helical drift

When refining a single helix, keep the long-term rotation and lift rates tied to
the encoder record, or constrain the row delay independently using evidence such
as [beam dips during a refill](calibration.md#row-time). A fixed central motion knot alone
still allows a linear change of rate on either side. A narrow band following a
slice gives especially little information for separating row timing from motion.
Include well-separated detector rows in the same exposures and share the motion
across those rows.

An ideal helix illustrates why a good prediction on unseen angles can coexist
with a distorted object. Assume horizontal parallel rays, constant angular and
lift rates $\omega$ and $v$, and a linear shutter with delay $\tau$ in frame
periods per row. Measure frame time $f$, detector row $r$ and object height $z$
relative to their respective centres. In detector pixels and radians,

$$
t=f+\tau r,\qquad z=r-vt,\qquad \theta=\omega t.
$$

Changing the delay to $\tau+\delta$ and multiplying **both** rates by
$s=1/(1+v\delta)$ yields $z'=sz$ and $\theta'=\theta+\omega s\delta z$.
Stretch the object axially by $s$ and rotate each original transverse section
by $\omega s\delta z$. Every new line integral then equals the original one
because the mapping within each section is a rigid rotation. The equality holds
at every exposure sample, including all held-out angles.

Beam divergence, detector distortion and nonuniform motion can break this
symmetry. Check the sensitivity by perturbing the geometry and refitting the
object on reconstruction views before comparing predictions on matching views.
Keep a separate group of exposures out of both operations for the final score.

### Refine a single scan using small 3D Gaussian models

Use `projection::refine_gaussians` from
[gaussian_calibration.hpp](../include/vc_tomography/gaussian_calibration.hpp)
or `projector.refine_gaussians` to share one geometry across local object
fits at different heights. This is an optional calibration step. It leaves
the acquisition and supplied geometry unchanged. Choose a few compact
features per region. The dense object system has ten coordinates per
Gaussian and its factorization cost grows cubically with that count.

Each region predicts line integrals from a small anisotropic mixture in
the same coordinates as `fit_gaussians`. An optional fixed voxel volume
can account for other material on each ray. The projector traces it again
at each trial geometry. Use signed components for corrections to that
background. Use `positive=True` and positive seeds to fit isolated positive
features. For a truncated detector or a narrow slab, check how much of
each ray can be explained by the model before interpreting a shift.

Split by **exposure**, including all crops of each frame across all heights.
A frame can contribute to several regions in the same role. The solver
rejects conflicting roles for the same stretch and frame.

| Input | Use |
| --- | --- |
| `train` | Fit the peak, centre and shape of each Gaussian. Build the starting estimates and optional background from these exposures only. |
| `matching` | Choose geometry steps and backtracking lengths. |
| `validation` | Compare the input fit to the single final proposal. |
| `held_out` | Supply only a detector. Score the two returned predictions externally on untouched measurements. |
| `beam` | Optionally estimate the shutter using a separate consecutive trace of log air levels from this scan. |

The caller must also keep validation and held-out exposures out of any
earlier geometry fit, feature selection and preprocessing estimates.
Provide the actual encoder course for each stretch. Both ends of a
motion curve have fixed angle and lift. Axial scale, the linear vertical
detector scale and row timing cannot be freed in `bounds`. These restrictions
remove rate freedoms without establishing the absolute accuracy of the
supplied trajectory.

~~~python
from vc_tomography import projector as P

def calibrate(acq, geometry, samples, beam=None, device="auto"):
    regions = [
        P.GaussianRegion(grid, seeds, train, matching, validation,
                         held_out=test_detector, background=volume)
        for grid, seeds, train, matching, validation, test_detector, volume in samples
    ]
    return P.refine_gaussians(
        acq, geometry, regions, beam=beam,
        bounds={"scan0.axis": 0.25, "stage.axis_twice_cos": 0.2,
                "stage.axis_twice_sin": 0.2},
        cycles=6, iterations=80, column_lag=4, device=device)
~~~

Here `train`, `matching` and `validation` are `P.Measurements`.
The bounds are total displacements in the native units of each control.
The example uses detector pixels. Set `beam=P.BeamTrace(stretch, first,
levels, centres, raster_s)` for independently measured timing with a
known pulse interval and a recorded `period_s`. A trace that fails the
[phase checks](calibration.md#row-time) raises an error. Omitting it
leaves the input timing in effect. Use `bounds={}` and `cycles=0` with
a trace to test only the timing change.

Each geometry cycle estimates how refitting the object would change
the predicted measurements. Let $X$ and $D$ be the Jacobians with
respect to object and geometry, and let $r$ be measured minus predicted.
For each region the solver estimates the response
$R = X_{\mathrm{train}}^+[D_{\mathrm{train}},r_{\mathrm{train}}]$
by weighted least squares. It stacks the reduced systems
$[D_{\mathrm{matching}},r_{\mathrm{matching}}]-X_{\mathrm{matching}}R$
across heights. The object Jacobian includes the bounded fit parameterization.
A deficient geometry rank stops the step before applying the prior.
The solver refits the objects on training data for each actual trial and
requires the penalized matching error to decrease. The `iterations` budget
applies to each object fit, including backtracking trials.

By default the objective uses the measured lines. Positive `column_lag`
fits differences that many horizontal samples apart within a detector
window. A pair with positive inverse variances $a,b$ gets weight
$ab/(a+b)$. Masking either endpoint excludes the pair.
Every region's validation RMS must fall by more than the fractional
`minimum_gain` (default zero) on the lines and, if enabled, the differences.
On rejection, `geometry`, `components` and `prediction` revert to the
starting calibration and its training fit. Inspect `candidate_changes`,
the ranks and `surviving` derivative norm ratios to diagnose a proposal.
A large ratio or an improvement on held-out measurements alone cannot
certify physical positioning. Check recovery of known perturbations
and repeatability on independent regions too.

## Run a held-out experiment from files

From the project directory with the Python package on the import path, run

```bash
python evaluation/projector_holdout.py experiment.json results --device auto --save-volume
```

Paths in the JSON are relative to its directory. Use a new output directory. Store each view
table as an N by 5 NumPy array in sighting order, and each data or optional training weights
array as C-contiguous float32 `.npy` with shape `(N, rows, columns)`. A possible configuration
for a small slab is

```json
{
  "calibration": "geometry.json",
  "grid": {
    "shape": [48, 512, 512],
    "origin": [-255.5, -255.5, -23.5],
    "length_unit": 0.0002396
  },
  "train": {
    "views": "train_views.npy",
    "data": "train.npy",
    "shape": [32, 512],
    "samples": [1, 1, 3]
  },
  "held_out": {
    "views": "test_views.npy",
    "data": "test.npy",
    "shape": [32, 512],
    "samples": [1, 1, 3]
  },
  "fit": {"bounds": {"scan0.axis": 0.5}, "cycles": 2, "iterations": 12},
  "score": {"margin": 4, "min_correlation": 0.5, "pooled": true}
}
```

Set the grid for the sample and the actual stage height. For separated slabs include
`slab_origins` in `grid` and supply all the corresponding views in each detector table.
Optional `masters` relocates the raw
masters, `geometry` points to an initial projector parameter file, and `train.weights` names a
weights array. Optional `train.initial_volume` names a training-only NumPy array with the grid shape.
An optional `matching` entry supplies matching windows, data and optional weights. Each detector accepts
its own `step`. For matched training features, add `"pairs": {"a": "a.npy", "b": "b.npy", "xy": [0, 0]}`
at the top level and a positive `pair_scale` in `fit`. The `xy` entry can also name an N by 2
NumPy file. The evaluator writes `before.npy`, `after.npy`,
`projector_geometry.json`, `fit.json` and optionally `volume.npy` before opening the test measurements.
It then saves per-window diagnostics with their view tables in `before_windows.npz` and
`after_windows.npz`. In `score.json`, intensity errors cover all windows. Per-window displacement
statistics cover the paired subset that passed registration in both runs. The optional
`pooled_shift` estimate uses all windows in a group, including those without individual matches.

Each scan's `quarters` reports separate breakdowns by encoder
angle (modulo 360°), detector row and column. Positions use window centres. For registered
patches the evaluator averages signed shifts for each exposure, then weights those exposures
equally. `bias_distance` is the length of that mean vector in stored pixels. `shift_std`
reports dispersion across exposures. Inspect paired exposure counts, including empty groups.
On a helix, repeated angles can cover different heights. Each scan's `turns` also reports
the angle quarters separately for each stretch and each 360° interval of the cumulative
encoder angle. The signed turn index is `floor(angle_deg / 360)`. The frame range and the
stage height range in rows identify the portion of the trajectory. The quarter's `rms`
includes every predicted window, including windows with no reliable registration.
For custom height or time intervals, `held_out_coordinates.npz` records the encoder angles,
stage heights in rows, fractional detector positions and pixel pitch in µm in the same view order.

To compare both line integrals and detector intensities, set `held_out.transmission` to the path
of an additional float32 array of open-beam-normalized measurements at exactly the same pixels.
The evaluator saves `before_transmission.npy` and `after_transmission.npy` alongside the line
integrals before opening either set of observations. Each score then includes a `transmission`
entry with unregistered intensity errors. Setting `score.pooled` also computes pooled shifts
for the transmission and optional propagated predictions. This requires no additional ray tracing. In the native
and Python refinement APIs, set `predict_transmission=true` or `predict_transmission=True`,
respectively. The reconstruction and matching objectives still use line integrals.

For an additional comparison with phase contrast, include a `response` object in `held_out`
alongside `transmission`. It takes the keyword arguments of `P.detector_response` except
`device`. Use native detector steps. The `before_propagated.npy` and `after_propagated.npy`
predictions are compared to the same normalized intensity observations. The evaluator scores
the whole window, including its edges.

For a blind test, use `--predict-only` before making the held-out measurements available.
The evaluator saves the experiment configuration, the ordered held-out view table and
`forecasts.sha256.json`. Keep a separate copy of the manifest if you need an independent record.
Run the same command with `--score-only` after supplying the measurements. Before reading
any observations it checks the configuration and view order and verifies the SHA-256 digests
of all forecasts, the saved geometry, fit and coordinates. Scoring needs no training data, masters
or volume. Neither stage checks which exposures were used upstream for calibration.

## Coordinates and controls

For encoder angle θ, the across-beam direction is `(cos θ, sin θ, 0)` and the direction towards the
source is `(-sin θ, cos θ, -pitch)` before divergence and tile rotation. The intercept uses the joint
calibration's roll, detector map, stage lift, axis trajectory, stretch height and scan placement. The
beam direction changes by minus `divergence` times the full transverse offset from the principal ray.
All rays at one instant meet at the same source when divergence is nonzero. The sample transform is
inverted with the full axis-angle rotation around `(0, 0, about_height)`. The camera model uses the
joint calibration's small-angle convention for roll and pitch. Per-scan opposite-view lift coefficients
are nuisance terms of pair registration and do not enter physical rays.

The row clock uses the stored row before distortion correction. It can run from the middle outwards.
Fractional exposure times follow the recorded unwrapped angles and heights, accounting for gaps between
stored frames. Times just beyond the recorded series use the end velocity. Use the following names in
`bounds`. Only named terms move.

| Parameter | Units and interpretation |
| --- | --- |
| `roll`, `pitch` | Slopes in pixels per pixel, approximately radians for small angles |
| `divergence` | Signed inverse source distance per pixel, zero for parallel rays. Defaults to the calibrated fan in radians per column or `per_depth` when no fan is given |
| `row_time` | Signed frame periods per detector row |
| `map.eu.i2j0`, `map.ev.i1j1`, … | Existing polynomial coefficients in pixels. Powers refer to normalized column and row. The horizontal linear scale `map.eu.i1j0` stays fixed |
| `stage.height_once_cos`, `stage.height_once_sin` | Lift in rows once per turn |
| `stage.axis_twice_cos`, `stage.axis_twice_sin` | Axis displacement in columns twice per turn |
| `scan0.axis`, `scan0.axis_slope`, `scan0.axial_scale` | Axis column at mid-height, columns per stage row and fractional axial scale correction |
| `scan1.d0`, `scan1.d1`, `scan1.height` | Tile placement in pixels relative to the fixed anchor |
| `scan1.tilt_x`, `scan1.tilt_y`, `scan1.spin` | Relative rotation vector components in radians |
| `scan1.column_scale` | Fractional correction to sample distance per detector column relative to the anchor |
| `scan1.magnification` | Isotropic image magnification ratio about the detector centre. Defaults to 1. A larger ratio reduces both sample-space pixel steps |
| `scan0.NAME.height` | Non-reference stretch height in rows, using the layout's stretch name |
| `motion.0.column`, `motion.0.row`, `motion.0.angle` | Residual axis, lift and encoder angle at knot 0, in pixels, pixels and radians |
| `motion.0.roll`, `motion.0.log_magnification` | Residual detector rotation in radians and natural log of a relative image magnification at knot 0 |
| `motion.0.radial`, `motion.0.decenter_x`, `motion.0.decenter_y` | Changes to radial and decentering distortion coefficients at knot 0, in pixels |

To fit a residual trajectory, supply `geometry["motion"]` as a list of dictionaries ordered by
`(scan, stretch, frame)`. Each must contain those three integer keys. The motion components
are optional and default to zero. Motion interpolates linearly in fractional frame within each stretch and
holds the nearest value outside its knot range. Use well-spaced knots and anchor at least one by
leaving it out of `bounds`. Avoid freeing both a constant trajectory offset and its equivalent scan
offset. Choose independent controls appropriate to the coverage. The anchor's placement, rotation
and both scale terms remain fixed. The isotropic ratio multiplies image size on top of the
calibrated horizontal scale. It can be hard to separate from axial scale and tile height on a
single thin slab. Free only the combinations supported by the calibration and the data.

When independent measurements indicate a changing slope across the detector, the two extra motion
controls can describe small changes of the detector basis about the principal ray. Positive roll
rotates increasing columns toward increasing rows. Effective magnification is the scan ratio times
`exp(log_magnification)`. These changes preserve the source position and row clock. Bound the
corrections using the largest plausible displacement at the detector edge. For example, 0.0001 rad
of roll moves a point 2,000 columns from the centre by about 0.2 row. The measurements may admit
several physical explanations for a slope. Verify any improvement on separate exposures.

If shifts vary nonlinearly across the detector, the three optional lens coefficients can
describe a slowly changing correction to the shared detector map. Let `v = (x, y)` be the
stored column and row relative to the map centre, both divided by its **column** scale.
With no map terms, use the detector centre and half the number of columns. The additional
displacement in (column, row) pixels is

```text
r2 = dot(v, v)
d = (decenter_x, decenter_y)
delta = radial * r2 * v + r2 * d + 2 * dot(d, v) * v
```

The coefficients interpolate at each row's exposure time. The lens displacement is added
before applying the detector basis and beam divergence. It vanishes along with its first
derivative at the map centre. The geometry check bounds the combined displacement gradient
to guard against folds. Choose small bounds in terms of the largest plausible change at
the edge. At `(1, 0)`, for example, the change is `(radial + 3 * decenter_x, decenter_y)`.
These terms can absorb other effects including sample motion. On a thin helical slab,
row and exposure time are closely related. Include independent heights and check whether
the result is stable across disjoint training subsets before interpreting a change as
an optical effect.

## Interpret the test

* `score` computes unregistered RMS, relative RMS (relative to measured RMS), mean prediction
  minus observation, and per-window RMS on **all** finite inputs. It applies no gain, bias or
  alignment correction. Nonfinite arrays are rejected.
* To investigate disagreement between raw and detail scores, decompose the squared
  residual in each window using `mean(r²) = mean(r)² + mean((r - mean(r))²)`.
  Average both terms with the same weights as the original score. This isolates changes
  in the predicted mean intensity while retaining that error in the comparison.
* `margin=0` skips the separate local registration. With `margin >= 2`, each window needs at
  least `3 * margin + 4` rows and columns. The band-passed correlation estimates the displacement
  from prediction to observation, in stored `(row, column)` pixels. Margins are in detector samples.
  Only converged interior matches meeting `min_correlation` enter the summary. Check coverage,
  paired windows and rejected regions. Flat, aliased or truncated regions may give misleading shifts.
* Group signed offsets by tile, detector position, angle and scan height. Report group sizes and
  dispersion as well as median and tail magnitudes. Opposite biases can cancel in a global average.
  A displacement of 0.1–0.25 pixel at 2.396 µm corresponds to 0.24–0.60 µm. Treat this as an
  experimental target. Apparent shifts include model, reconstruction and registration errors.
  Check known shifts and independent fiducials before interpreting them as physical accuracy.

### Checking a physical positioning target

Use an independently measured object, for example a set of fiducials with known 3D
centres at several depths, to distinguish absolute positioning from agreement between
views. Match the scan's optics, pixel pitch, shutter settings and stage motion. Retain
the encoder trajectories, exposure timing, flat and dark frames and the original detector
coordinates. Cover the tile overlaps and edges as well as the central field.

If the object pose is unknown, determine a rigid pose using a subset of the markers and
training frames. Freeze that pose and the geometry. Reserve separate markers and frames
for evaluation. For a marker centre `c` and the ray `(p, d)` from its measured detector
position, the transverse vector from the ray to the marker is
`(c - p) - d * dot(d, c - p) / dot(d, d)`. Use a common physical coordinate system for
this calculation. Report the marker metrology, pose and localization uncertainties
alongside the observed offsets. For comparison in detector pixels, account for the
local magnification and distortion. A constant pixel pitch alone only converts a
distance measured in the corresponding pixel plane.

### Common displacement across windows

With `pooled=True`, the scorer also computes the gradient and negative Hessian of the
correlation of image gradients at zero shift. Each window must have at least 9 rows and
9 columns. Combine the five terms across windows that should have a common small displacement.
For example, use the same tile and a narrow range of angles and heights.

```python
s = P.score(detector, prediction, observation, pooled=True, device="auto")
terms = s["correlation_terms"]          # (windows, 5)
dr, dc = P.pooled_shift(terms[mask])    # predicted to observed, stored pixels
```

In C++, add the five entries of `PredictionScore::correlation_terms` componentwise across
the selected windows and call `pooled_shift` on the total. Their order is row and column
gradient followed by the row-row, row-column and column-column entries of the negative Hessian.
The gradient images use centred differences at ±2 samples. Each correlation compares
the prediction at −half the displacement to the observation at +half the displacement,
using a four-sample inset for the derivatives. The local quadratic estimate weights strong
edges more heavily and can combine features that constrain different directions. A flat
or indefinite peak returns NaNs (`null` in the JSON report). This approximation can be
inaccurate for large displacements, weak texture or inconsistent motion within a group.
The estimated displacement is diagnostic. It never changes the predicted values.

## Numerical behaviour and scale

The projector traverses the fastest-changing voxel index of each ray, using bilinear tent weights
on the other two axes (Joseph projection) and zero outside the grid. The path element includes the
physical voxel spacing. Geometry and ray sums use double precision. The transpose scatters the same
weights using deterministic 64-bit fixed-point sums, scaled from the input and an upper bound on
path length. Allow for floating-point and fixed-point rounding in adjoint checks. The derivative is
piecewise smooth between voxel knots and changes of traversal axis.

For a reconstruction with V voxels and N training measurements, allow roughly 20 V + 12 N bytes on
the selected device, plus 4 N for weights when present, per-row geometry, matching storage and output
buffers. The dense matching Jacobian uses 8 bytes per sampled pixel per free parameter on the host.
The optional ramp preconditioner adds 4 V bytes and FFT plans and work buffers.
Each additional quadrature point costs another ray. Use representative slabs with sufficient margin
for tilt, beam divergence, tile offsets and motion. Only the volume and active windows need to fit.
Check sensitivity to grid spacing, field of view, quadrature and regularization before attributing
a prediction error to geometry.
