"""Predict stored detector samples from an attenuation volume in the joint calibration frame."""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from . import _core
from .geometry import acquisition, _text

Grid = _core.ProjectionGrid

# Persistent, sampled Gaussian reconstruction and update groups.
GaussianField = _core.GaussianField
GaussianLattice = _core.GaussianLattice
GaussianBatch = _core.GaussianBatch
GaussianCheckpoint = _core.GaussianCheckpoint
GaussianProjection = _core.GaussianProjection
GaussianDetectorLoss = _core.GaussianDetectorLoss
GaussianDetectorResponse = _core.GaussianDetectorResponse
GaussianOptimizer = _core.GaussianOptimizer
GAUSSIAN_AMPLITUDE = _core.GAUSSIAN_AMPLITUDE
GAUSSIAN_POSITION = _core.GAUSSIAN_POSITION
GAUSSIAN_COVARIANCE = _core.GAUSSIAN_COVARIANCE
GAUSSIAN_GEOMETRY = _core.GAUSSIAN_GEOMETRY
GAUSSIAN_ALL = _core.GAUSSIAN_ALL


class AcquisitionData(NamedTuple):
    acquisition: _core.GeometryAcquisition
    geometry: dict
    exposure: list[float]


class Measurements(NamedTuple):
    """Detector windows, measured values and optional pixel weights."""
    detector: _core.ProjectionDetector
    values: np.ndarray
    weights: np.ndarray | None = None


class GaussianRegion(NamedTuple):
    """Local 3D object fitted from independent roles within a single acquisition."""
    grid: Grid
    initial: np.ndarray
    train: Measurements
    matching: Measurements
    validation: Measurements
    held_out: _core.ProjectionDetector | None = None
    background: np.ndarray | None = None


class BeamTrace(NamedTuple):
    """Consecutive log air levels [frame, band] and zero-based stored row centres."""
    stretch: int
    first: int
    levels: np.ndarray
    centres: list[float]
    raster_s: float


class JointScan(NamedTuple):
    """Training line integrals and optional per-pixel and per-scan weights."""
    plan: _core.VolumeProjector
    values: np.ndarray
    weights: np.ndarray | None = None
    weight: float = 1.


class CoarseBackground(NamedTuple):
    """Registered starting volume for band-limited direct reconstruction.

    scan indexes the coarse JointScan. Its fine output grid and this grid
    share a coordinate system. The transition is a fraction of the background
    Nyquist frequency on each transverse axis. The default returns the
    physical estimate. Set correction_only for residual reprojection.
    A positive spatial_radius (fine pixels) approximates the FFT filter
    by a finite, separable response composed with the two resamplers.
    Each padded edge must cover the radius when specified explicitly.
    Set scan=None for a fixed background in the first scan's coordinates.
    Only the prior is tapered in that mode.
    """
    scan: int | None
    grid: Grid
    values: np.ndarray
    transition: float = .08
    padded: tuple[int, int] = (0, 0)
    correction_only: bool = False
    spatial_radius: int = 0


class ResidualPass(NamedTuple):
    """Filtered updates from a Fourier scan's detector residual.

    Supply the entire gain curve for this pass, including its scale.
    Optional detector_gain filters the residual before weighting and
    regridding. For W detector columns use W+1 real samples from DC to
    detector Nyquist. The selected scan must differ from the background.
    Each iteration projects the latest estimate with the same scan and gains.
    """
    scan: int
    gain: list[float]
    detector_gain: list[float] | tuple[float, ...] = ()
    iterations: int = 1


def from_calibration(calibration, masters=()):
    """Restore a joint geometry dict or JSON text and its recorded encoder trajectories.

    The optional relocated master paths are in calibration order. No projection
    pixels are read. Exposure widths are fractions of one frame period.
    """
    return AcquisitionData(*_core.projection_calibration(_text(calibration), [str(p) for p in masters]))


def Detector(views, shape, *, step=(1., 1.), samples=(1, 1, 1), exposure=()):
    """Windows of shape (rows, cols) beginning at the given pixel centres.

    Each view is (scan, stretch, local frame, row, col). Step is the bin
    width and pitch in stored (row, col) pixels. Samples is the number of
    midpoint quadrature points along (row, col, time) within each bin.
    Exposure is the gate width per scan, in frame periods. The views
    property returns an independent copy of the five-column table.
    """
    return _core.ProjectionDetector(np.ascontiguousarray(views, dtype=np.float64), shape, step, samples, exposure)


def rays(acq, geometry, views):
    """Return (point, direction) in calibrated XYZ for each stored pixel, shape (n, 2, 3)."""
    return _core.projection_rays(acquisition(acq), _text(geometry), np.ascontiguousarray(views, dtype=np.float64))


def group_residuals(acq, geometry, detector, residuals, group_size, *, max_angle, max_height, device="auto"):
    """Group nearby training residuals for a coarse, approximate correction.

    Subtract the projection of the starting volume at each original pose
    before grouping. Use complete, equal-variance windows in frame order
    from one scan and stretch, with a common column origin. The returned
    Measurements use a real frame near each mean direction, a fractional
    row matching the mean beam height at the axis and a weight equal to
    the number of views. The last group may be shorter.

    max_angle is the allowed angular span in radians and max_height is
    the allowed range of center-ray heights in stored pixels. Groups
    exceeding either bound raise an error. Use the original detector
    for prediction and geometry fitting.
    """
    return Measurements(*_core.projection_group_residuals(
        acquisition(acq), _text(geometry), detector, residuals, group_size, max_angle, max_height, device))


class SliceRows(NamedTuple):
    values: np.ndarray
    weights: np.ndarray
    angles: np.ndarray


def slice_rows(acq, geometry, detector, measurements, heights, *, reference_xy=(0., 0.), device="auto"):
    """Gather approximate parallel rows at calibrated sample heights for slice FBP.

    For each z, return values and weights shaped (view, column), and angles
    in radians for MosaicCanvas. Row times and positions follow the full 3D
    calibration. The approximation treats rays as parallel away from the
    plane through reference_xy. Out-of-band samples have zero weight.
    """
    return SliceRows(*_core.projection_slice_rows(acquisition(acq), _text(geometry), detector,
                                                 measurements, heights, reference_xy, device))


def slice_rows_into(acq, geometry, detector, measurements, heights, values, weights, *, reference_xy=(0., 0.)):
    """Gather like slice_rows into two (height, view, column) arrays.

    All three arrays must be disjoint, C-contiguous float32 arrays, all on
    the CPU or all on the current CUDA device. Return the small (height,
    view) angle table on the host for MosaicCanvas.add_view_angles and add.
    """
    return _core.projection_slice_rows_into(acquisition(acq), _text(geometry), detector,
                                            measurements, heights, reference_xy, values, weights)


def predict_opposed(acq, geometry, target, source, data, *, tile=(16, 64),
                    position_tolerance=.01, angle_tolerance=.01, device="auto"):
    """Predict native target windows from opposed exposures in the same scan.

    Each source view gives the middle frame and top-left stored pixel for
    one block. Data have shape (views, frames, rows, cols) with an odd
    number of consecutive frames. Keep the source window fixed in detector
    coordinates across those frames. Give the source extra margins for
    Lanczos3 and centre it approximately on the matched material height.
    All target exposures must be absent from every source block.

    The local map uses the actual ray directions and encoder poses at the
    shutter times. It matches transverse direction and position at the
    target intercept. Reported maxima over tile probes are position_error
    in pixels, angle_error in nominal frame angles, and slope_error in
    pixels per pixel of depth. Check slope_error even if the first two
    tolerances pass. An opposed ray can differ in vertical tilt.
    """
    return _core.projection_predict_opposed(acquisition(acq), _text(geometry), target, source, data,
                                            tile, position_tolerance, angle_tolerance, device)


def fit_opposed_stage(acq, geometry, target, source, shifts, accepted, *, limit, huber=.25, iterations=10):
    """Propose periodic stage corrections from training-only opposed registrations.

    Pass the native windows used by predict_opposed and the shifts and
    accepted arrays from score(..., margin=2) after correcting detector
    phase. Shifts are (row, column) from prediction to observation.
    Fit the two vertical once-per-turn and two horizontal twice-per-turn
    coefficients. Limit bounds each change in pixels. The Huber threshold
    is on 2D shift length. RMS values describe the linearized training
    residual. Validate the candidate geometry by re-predicting independent
    exposures before use, especially at heights outside the fit.
    """
    return _core.projection_fit_opposed_stage(acquisition(acq), _text(geometry), target, source,
                                               np.ascontiguousarray(shifts, dtype=np.float64),
                                               np.ascontiguousarray(accepted, dtype=bool),
                                               limit, huber, iterations)


def opposed_bins(observed, aligned, *, frequency=(.015, .26), min_coherence=.2, device="auto"):
    """Accumulate training spectra for fit_column_phase from paired intensity windows.

    Supply equally sized (views, rows, cols) stacks in the orientation of
    observed. Use predict_opposed to align the other stack. The operator
    removes the Hann-weighted mean, applies a separable Hann taper and
    sums the cross and power spectra over all views before selecting
    bins by radial frequency (cycles/pixel) and magnitude coherence.
    """
    return _core.projection_opposed_bins(observed, aligned, frequency, min_coherence, device)


def fit_column_phase(bins, *, start, lower, upper):
    """Fit a three-lobe detector phase from training-only near-opposite spectra.

    Each row contains horizontal and vertical cycles/pixel, real and imaginary
    parts of sum(A conj(B)), then sum(|A|²) and sum(|B|²). Reverse the second
    view in columns and remove the predicted pose offset before accumulating.
    Use coherent frequencies with positive horizontal component below the taper.
    Each parameter vector contains the first lobe's dx, then two groups of
    (weight, dx, sigma_x, sigma_y). Set strictly positive weight and spread bounds.
    Check result["usable"] before passing result["column_phase"] to detector_response.
    """
    return _core.calibration_fit_column_phase(np.ascontiguousarray(bins, dtype=np.float64), start, lower, upper)


def fresnel_response(shape, *, energy_kev, distance_m, pixel_size_m, padding=16, device="auto"):
    """Coherent angular-spectrum intensity and its derivatives for two projected channels.

    Use the exit wave exp(-(absorption + 1j * refraction) / 2). Both inputs
    are dimensionless line integrals, scaled by 4π / wavelength. For one
    material, refraction = absorption * delta_beta. The detector samples
    have square pitch pixel_size_m. A symmetric border of padding pixels
    on each side is cropped after propagation. Zero padding size gives
    periodic boundaries.

    apply(a, b) returns intensity, jvp(a, b, da, db) returns the intensity
    differential and adjoint(a, b, r) returns the two projected gradients.
    All take float32 arrays with common shape (..., rows, cols). Append
    caller-owned outputs to apply_into, jvp_into or adjoint_into to keep
    the buffers on the plan device. All buffers must be C-contiguous.
    """
    rows, cols = shape
    return _core.FresnelResponse(rows, cols, energy_kev, distance_m, pixel_size_m, padding, device)


def detector_response(shape, *, energy_kev, distance_m, pixel_size_m, delta_beta, sigma=0., mtf=None,
                      column_phase=None, phase_cutoff=None, padding=16, device="auto",
                      phase_profile=None, first_column=0., phase_halo=48, reverse_phase=False):
    """Reusable first-order phase contrast and detector blur on native transmission windows.

    Call .apply(transmission) on float32 windows of shape (..., rows, columns).
    Supply an optional Gaussian sigma in pixels or a radial 'nu:M/nu:M/...' table.
    column_phase='weight:dx:sigma_x:sigma_y/...' adds the phase of shifted Gaussian
    lobes (pixels, positive dx towards increasing column) without changing the MTF.
    Phase tapers from phase_cutoff (default 0.3 cycles/pixel) to zero at Nyquist.
    The response assumes a single material and a common propagation distance.
    Symmetric padding extends the window, so include real margins for edge measurements.

    For position-dependent phase, supply phase_profile as increasing (stored column,
    column_phase) pairs. Set first_column to the detector column of the window's
    first pixel. The response interpolates filtered intensities and holds each end
    constant outside the profile. phase_halo supplies extra real columns for each
    local FFT. Set it to the window width for a full-width reference calculation.
    reverse_phase conjugates each phase for approximate correction. It retains the
    propagation and blur gains, so use zero distance and sigma for phase alone.
    """
    params = dict(delta_beta=delta_beta, sigma=sigma)
    if mtf is not None:
        params["mtf"] = mtf
    if column_phase is not None:
        params["column_phase"] = column_phase
    if phase_cutoff is not None:
        params["phase_cutoff"] = phase_cutoff
    h, w = shape
    if phase_profile is not None:
        return _core.projection_response_field(h, w, energy_kev, distance_m, pixel_size_m, params,
                                               padding, device, list(phase_profile), first_column,
                                               phase_halo, reverse_phase)
    if first_column != 0 or phase_halo != 48 or reverse_phase:
        raise ValueError("first_column, phase_halo and reverse_phase require phase_profile")
    return _core.projection_response(h, w, energy_kev, distance_m, pixel_size_m, params, padding, device)


class RayPairs(NamedTuple):
    """Two (N, 5) view tables of registered features and one or N approximate (x, y) positions."""
    a: np.ndarray
    b: np.ndarray
    xy: np.ndarray | tuple[float, float]


def _pair_data(pairs):
    a, b, xy = pairs
    if np.shape(xy) == (2,):
        xy = np.broadcast_to(xy, (len(a), 2))
    return tuple(np.ascontiguousarray(t, dtype=np.float64) for t in (a, b, xy))


def pair_offsets(acq, geometry, pairs: RayPairs):
    """Signed B minus A ray positions (height, across beam) at each specified depth in stored pixels."""
    return _core.projection_pair_offsets(acquisition(acq), _text(geometry), _pair_data(pairs))


def Projector(acq, geometry, grid, detector, *, device="auto", xy_bin=1, fourier_groups=(), fourier_taps=6,
              fourier_bidirectional=False, fourier_gaussian=()):
    """Reusable CPU or CUDA plan with forward, adjoint and transmission methods.

    Both operators take contiguous float32 arrays. Volume is (z, y, x) and
    data is (view, row, col). Transmission averages exp(-line integral).
    Adjoint is the transpose of forward, the average of the line integrals.
    predict returns (forward, transmission) in one traversal.
    normal_projection(weights, normals) integrates weights times squared
    ray-normal cosine on direct rays (xy_bin=1). Pass float32 weights and
    packed int8 normals (z, y, x, 3) in DirectionalTV.orientation order.
    Zero normals contribute zero. Both input arrays live on the host.
    forward_into(volume, out), adjoint_into(integrals, out) and
    filtered_backproject_into(integrals, out, gain) use caller-owned,
    nonoverlapping buffers on the plan device. CUDA calls synchronize
    at the boundary. The gain is a sequence of host values.
    With xy_bin=b, project means of b by b transverse blocks. The adjoint
    distributes back to the fine grid. Both transverse sizes must divide by b.
    Nonempty fourier_groups selects an approximate Fourier-slice forward and
    adjoint for line integrals only. Give one zero-based direction group per
    view. Group nearly parallel rays only. With fourier_bidirectional=True
    nearly antiparallel rays may use the same line. Their detector samples,
    row timing and helical heights stay independent. Six taps per axis use 1.5x
    padding. Set fourier_taps=4 for a less accurate interpolation on a
    1.375x padded grid. With fourier_gaussian=(xx,yx,yy,zx,zy,zz), grid
    values are Gaussian peaks, all with that Cholesky factor in grid
    index units. Use a separate ray plan for independent prediction.
    """
    return _core.VolumeProjector(acquisition(acq), _text(geometry), grid, detector, device, xy_bin, fourier_groups,
                                 fourier_taps, fourier_bidirectional, fourier_gaussian)


def split_backprojection_filter(gain, width, *, detector_pitch, voxel_pitch, knee, factors=()):
    """Return (line_gain, detector_gain) for one scan in joint_backproject.

    Both pitches are in the same object-space units, including binning.
    At frequency f the detector filter multiplies by hypot(1, f / knee)
    and the line filter divides by that factor. Give knee in cycles per
    pitch unit. Optional factors multiply the input gain at each line bin.
    Masks and interpolation break exact cancellation in real data.
    """
    return _core.projection_split_filter(gain, width, detector_pitch, voxel_pitch, knee, factors)


def joint_backproject(scans, *, gains=(), view_weights=(), detector_gains=(), background=None, residual=None, out=None):
    """Sum weighted adjoints, optionally correcting one scan's remaining error.

    The default returns sum(A.T @ W @ b). For a direct estimate, supply one
    line filter per Fourier plan. Give equally spaced, finite gains from DC
    to 0.5 cycles per transverse voxel after xy_bin. An empty filter skips
    filtering for that scan. Optional view_weights gives one nonnegative
    multiplier per view for each scan. Choose normalization and density compensation
    for the actual acquisition, coverage and voxel units. No additional
    scaling or iterative least-squares solve is applied. Optionally pass a
    writable, C-contiguous float32 volume as out to reuse its storage.

    Optional detector_gains gives one response per scan, applied before
    weighting and gridding on the original detector rows. Use [] to skip a
    scan or provide width + 1 real gains from DC to detector Nyquist on a
    symmetric extension. Masked samples are zeroed before and after filtering.
    Subsequent residuals still use the original unfiltered measurements.

    With a CoarseBackground, supply residuals in each scan. Resample the
    background linearly, add the specified scan's update, then taper to
    zero at the background's transverse Nyquist frequencies before adding
    the remaining contributions. With scan=None, add the filtered prior
    to the sum of all contributions. The filter uses symmetric padding.

    With residual=ResidualPass(i, gain), project the first estimate back to
    scan i and add its filtered, weighted residual backprojection. Each
    update reuses all three measurement weights. An optional detector_gain
    acts along each symmetrically extended detector row. Masked residuals
    are zeroed before and after this filter. With a background the forward
    step projects only the correction and adds the prior once for physical output.
    """
    if background is not None:
        background = CoarseBackground(*background)
    if residual is not None:
        residual = ResidualPass(*residual)
    return _core.projection_joint_backproject(list(scans), list(gains), list(view_weights), out, background, residual,
                                             list(detector_gains))


def fit_backprojection(scans, reference, patches, *, side=512, updates=3, regularization=.0003):
    """Fit a direct estimator from training measurements and a reference correction.

    Use Fourier plans and a training-only iterative volume on the same grid.
    For a solve around a fixed background, pass the residual measurements
    and the correction alone. Specify representative patch origins (z, y, x)
    and an even side length. A small regularized least-squares problem per
    frequency band estimates one radial filter per scan. Optional updates
    compensate for uneven coverage of detector windows.

    Pass the returned dictionary as **model to joint_backproject. Keep the
    same pitch, detector window order, scan weights and measurement scale.
    Validate on excluded projections at other heights before reusing a fit.
    """
    return _core.projection_fit_backprojection(list(scans), reference, list(patches), side, updates, regularization)


def fit_projection_gains(sparse_gram, dense_gram, *, sparse_weight=None, regularization=.002, dense_limit=None):
    """Balance a linear combination of filter components on two calibration sets.

    Supply normalized Gram matrices of the weighted columns [fixed prediction
    minus measurements, prediction of component 1, ...]. The function minimizes
    the larger squared error plus regularization times sum((gains - 1)**2).
    Set sparse_weight in [0, 1] for a fixed weighted mean. Alternatively set
    dense_limit to minimize regularized sparse error subject to an upper
    bound on regularized dense squared error. An infeasible bound raises
    ValueError. The returned sparse_weight in that mode is the weight at
    the constrained optimum. The result also contains gains and squared_errors
    in sparse, dense order.
    The reported errors exclude regularization. Reserve separate test angles.
    """
    return _core.projection_fit_gains(np.ascontiguousarray(sparse_gram, dtype=np.float64),
                                      np.ascontiguousarray(dense_gram, dtype=np.float64),
                                      sparse_weight, regularization, dense_limit)


def gaussian_volume(grid, components, *, device="auto", cutoff=6.):
    """Sample a continuous attenuation model at the voxel centres of grid.

    Each row contains peak, x, y, z, Lxx, Lyx, Lyy, Lzx, Lzy, Lzz.
    The centre and Cholesky factor L use voxel indices, with covariance
    L @ L.T and positive diagonal. Use plan.forward_gaussians(components)
    for analytic line integrals. Both calls skip contributions beyond
    cutoff standard deviations. Zero disables truncation.
    """
    return _core.projection_gaussian_volume(grid, np.ascontiguousarray(components, dtype=np.float64), device, cutoff)


def gaussian_loss(scans, components, *, cutoff=6., cached_float=False, sampled=False, footprint=False):
    """Return half the weighted sum of squared line errors and its (n, 10) gradient.

    By default use unbinned ray plans. With sampled=True, evaluate each
    plan on gaussian_volume and differentiate through its adjoint and the
    sampling step. The active set at the cutoff is held fixed. Use
    cutoff=0 for smooth checks. For positive cutoffs, footprint=True
    reuses projected centres and float32 detector offsets (see fit_gaussians).
    """
    return _core.projection_gaussian_loss(list(scans), np.ascontiguousarray(components, dtype=np.float64),
                                           cutoff, cached_float, sampled, footprint)


def fit_gaussians(scans, initial, *, iterations=20, cutoff=6., position_limit=2., shape_limit=1.,
                  peak_scale=1., positive=False, cached_float=False, sampled=False, footprint=False,
                  checkpoint=None, checkpoint_steps=()):
    """Fit an anisotropic Gaussian mixture directly to one or more JointScan inputs.

    Use the component layout in gaussian_volume and registered plans.
    The fixed component count and initial positions are supplied by
    the caller. position_limit bounds motion along each initial local axis
    in standard deviations. shape_limit bounds local log scales and shears.
    Set either limit to zero to freeze that group. Signed peaks use a step
    scale of peak_scale. For nonnegative attenuation use positive=True with
    positive seeds. cached_float stores 24 bytes per subray and evaluates
    recentered lines in float32. The default uses analytic integrals on
    unbinned ray plans. For large mixtures, sampled=True evaluates the
    density on the grid and accepts Fourier or ray plans. This clips the
    tails at the grid boundary and is incompatible with cached_float.
    footprint=True caches 12 bytes per subray and evaluates float32
    offsets from each projected centre. It requires a positive cutoff
    and cannot be combined with sampled or cached_float.
    checkpoint(step, cost, components) receives an independent component
    array after selected accepted iterations. Return False to stop or
    None to continue. checkpoint_steps is an increasing sequence of
    one-based steps, empty for every accepted step.
    Returns components, initial_cost, cost, iterations,
    evaluations and termination from a limited-memory BFGS solve.
    """
    return _core.projection_fit_gaussians(list(scans), np.ascontiguousarray(initial, dtype=np.float64),
                                          iterations, cutoff, position_limit, shape_limit, peak_scale, positive,
                                          cached_float, sampled, footprint, checkpoint_steps, checkpoint)


def gaussian_lattice_grid(grid, pitch):
    """Centre a regular lattice of integer voxel pitch on the given grid."""
    return _core.projection_gaussian_lattice_grid(grid, pitch)


def gaussian_lattice_reconstruct(scans, pitch, width=.6, *, iterations=12, ridge=0., ramp_limit=1.,
                                 initial_volume=None, log=None, output_grid=None, gram_steps=0, gram_rank=3,
                                 gram_tiles=(1, 1), checkpoint=None, checkpoint_steps=()):
    """Fit signed strengths on a fixed, overlapping 3D Gaussian lattice.

    Pitch is a positive integer in grid voxels. The Gaussian standard
    deviation is width times pitch in each axis (0.25 <= width <= 0.8).
    The initial volume is mapped into the lattice before fitting. The
    ridge acts on changes in the locally orthogonalized coordinates.
    To project continuous Gaussians, use plans on gaussian_lattice_grid
    with fourier_gaussian=(width, 0, width, 0, 0, width) and pass the
    original first scan grid as output_grid. The starting and returned
    volumes both use this original grid. Otherwise use voxel plans.
    With gram_steps > 1, approximate that many inner steps with a fixed
    Fourier preconditioner coupling the Gaussian layers. gram_rank limits
    the number of shared spatial filters. gram_tiles=(ny, nx) selects
    overlapping local models. iterations still counts full
    projection/backprojection pairs with the supplied plans.
    Scans, weights, checkpoints and returned fields follow joint_reconstruct.
    Checkpoints contain the expanded density on the output grid.
    """
    if pitch is None:
        raise ValueError("pitch must be a positive integer")
    return _core.projection_joint_reconstruct(list(scans), iterations, ridge, ramp_limit,
                                              initial_volume, log, pitch, width, output_grid, gram_steps, gram_rank,
                                              gram_tiles, checkpoint_steps, checkpoint)


def joint_reconstruct(scans, *, iterations=12, ridge=0., ramp_limit=1., initial_volume=None, log=None,
                      gram_steps=0, gram_rank=3, gram_tiles=(1, 1), checkpoint=None, checkpoint_steps=(),
                      tv=None, tv_weights=None, prox_iterations=None, positive=None, response=None):
    """Estimate one volume using weighted CGLS or accelerated proximal steps.

    Each plan maps the same voxel indices into its own acquisition coordinates.
    Use the same device and volume shape for all plans. Detector shapes, pitches
    and quadrature may differ. Calibrate the line integrals to a common scale
    before fitting. Exclude validation and test frames from every input.

    The scalar weight multiplies per-pixel inverse variances (default one).
    response is an optional linear FourierFilter, such as detector_response
    with zero propagation distance. Each detector window must have its shape.
    Both solvers apply it to every prediction before weighting and use its
    exact transpose on the weighted residual. Gram filtering models the
    underlying projector alone.
    A zero pixel weight excludes even a non-finite observation. Ridge penalizes
    differences from initial_volume (default zero). A ramp_limit above one
    enables the transverse preconditioner on the first plan's grid.
    For a contiguous voxel slab, gram_steps > 1 folds that many approximate
    local steps into one fixed depth-coupled preconditioner per iteration.
    gram_rank limits its number of shared XY filters. gram_tiles=(ny, nx)
    uses overlapping local models across the field. Each outer step still
    uses the specified plans to update the measured residual.
    With a DirectionalTV object and DirectionalTVWeights, each step minimises
    the quadratic along the preconditioned negative gradient at the FISTA
    extrapolation point, then applies a unit-step Euclidean TV prox to the
    full volume. The TV path defaults to prox_iterations=8 and positive=True.
    Use a contiguous voxel grid and a TV object of the same shape and device.
    Call tv.orient before the solve to supply a fixed orientation field.
    The default CGLS path is unconstrained and rejects both TV-only options.
    checkpoint(step, training_rms, volume) receives an independent density
    array including the initial volume. Return False to stop or None to
    continue. checkpoint_steps selects strictly increasing one-based steps.
    An empty sequence with a callback selects every completed step.
    Returns volume, weighted training_rms and one scan_rms per input.
    """
    return _core.projection_joint_reconstruct(list(scans), iterations, ridge, ramp_limit, initial_volume, log,
                                              gram_steps=gram_steps, gram_rank=gram_rank, gram_tiles=gram_tiles,
                                              checkpoint_steps=checkpoint_steps, checkpoint=checkpoint,
                                              tv=tv, tv_weights=tv_weights, prox_iterations=prox_iterations,
                                              positive=positive, response=response)


def refine_gaussians(acq, geometry, regions, *, bounds, cycles=6, iterations=80, cutoff=6.,
                     position_limit=2., shape_limit=1., peak_scale=1., positive=False, prior=.01,
                     minimum_gain=0., column_lag=0, beam: BeamTrace | None = None, device="auto", log=None):
    """Refine one geometry over multiple GaussianRegion objects of the same scan.

    Use small anisotropic mixtures in fit_gaussians format. The optional fixed
    voxel background is reprojected on every trial. Seeds, background, initial
    calibration and preprocessing must be independent of validation and test.
    Every crop of an exposure must have the same role across all regions.

    Each trial refits the objects on train. Matching selects geometry steps
    accounting for the response of the objects. A single final candidate
    needs strictly more than minimum_gain fractional RMS improvement on
    validation in every region. Rejection restores both the input geometry
    and its object fits. Only detector coordinates are accepted for held_out.

    Bounds are total displacements in projector units. The shutter delay and
    encoder rates are fixed. Supply a separate BeamTrace and acquisition
    period_s to estimate timing first. Its frames cannot have any other role.
    For a timing-only proposal, use bounds={} and cycles=0 with a beam trace.
    A positive column_lag fits within-row differences separated by that many
    samples. Both the original lines and their differences must then improve
    on validation at every height. Either endpoint can mask a difference.
    """
    regions = [b._replace(initial=np.ascontiguousarray(b.initial, dtype=np.float64)) for b in regions]
    if beam is not None:
        beam = beam._replace(levels=np.ascontiguousarray(beam.levels, dtype=np.float64))
    return _core.projection_refine_gaussians(acquisition(acq), _text(geometry), regions, bounds, cycles,
                                             iterations, cutoff, position_limit, shape_limit, peak_scale,
                                             positive, prior, minimum_gain, column_lag, beam, device, log)


def refine(acq, geometry, grid, train, measurements, *, bounds, held_out=None, weights=None,
           cycles=3, iterations=12, matching_steps=2, samples=32768, ridge=0., huber=0., prior=0.01,
           column_lag=0, ramp_limit=1., matching: Measurements | None = None,
           pairs: RayPairs | None = None, pair_scale=0., pair_huber=.25,
           predict_transmission=False, device="auto", log=None, initial_volume=None):
    """Alternate weighted CGLS reconstruction and bounded projection matching.

    Supply training line integrals only. Optional same-shaped inverse variance
    weights exclude pixels where zero. Each bound is a maximum absolute change
    from the input value, in that parameter's native units. The returned dict
    includes the refined geometry, volume, parameter changes and fit diagnostics.
    Positive column_lag matches differences between two samples of one row
    that many columns apart. Reconstruction still uses all unmasked values.
    ramp_limit > 1 enables a capped, positive XY Fourier preconditioner for CGLS.
    matching=Measurements(detector, values, weights) uses separate training
    windows for the geometry updates, e.g. unbinned rows with gate integration.
    With registered pairs at similar angles, pair_scale sets the line integral
    equivalent of one pixel of separation. pair_huber is a threshold in pixels.
    None of the inputs may share an exposure with held_out.
    Pass log=print to show progress through the CGLS and matching steps.
    initial_volume is an optional training-only estimate on grid, such as
    filtered backprojection. Each reconstruction solves for a correction
    to this same estimate (zero by default). Ridge penalizes the correction.
    For geometry matching at a fixed initial_volume, set iterations=0 and
    cycles=1. Pass matching data directly as train and measurements. This
    traces only sampled training and held-out rays, skips CGLS and returns
    volume=None and an empty training_rms. See steps for matching errors.
    If held_out is a separate Detector, initial_prediction and prediction hold
    its line integrals before and after fitting with equal CGLS budgets.
    Set predict_transmission to include initial_transmission and transmission.
    """
    return _core.projection_refine(acquisition(acq), _text(geometry), grid, train, measurements, weights,
                                   held_out, bounds, cycles, iterations, matching_steps, samples,
                                   ridge, huber, prior, column_lag, ramp_limit, matching,
                                   _pair_data(pairs) if pairs is not None else None, pair_scale, pair_huber,
                                   predict_transmission, device, log, initial_volume)


def score(detector, predicted, measured, *, margin=0, min_correlation=0.5, device="cpu", pooled=False):
    """Unregistered prediction RMS, relative RMS and bias across all measured pixels.

    With margin >= 2, also register each window separately. Shifts are the
    (row, column) displacement from predicted to observed in stored pixels.
    Only converged, interior matches above the correlation threshold enter
    the mean shift and median distance. Check the returned acceptance mask.
    Use pooled=True to also return additive correlation_terms for pooled_shift.
    This independent diagnostic needs at least nine rows and nine columns.
    """
    return _core.projection_score(detector, predicted, measured, margin, min_correlation, device, pooled)


def pooled_shift(terms):
    """Common near-zero offset in stored pixels from a group of windows.

    Pass the (..., windows, 5) correlation_terms from score(..., pooled=True).
    Returns (..., 2) offsets in row, column order. Flat or saddle-shaped peaks
    return NaNs. Strong edges carry more weight. Use on roughly aligned images.
    """
    t = np.asarray(terms, dtype=np.float64)
    if t.ndim < 2 or t.shape[-1] != 5:
        raise ValueError("expected correlation terms of shape (..., windows, 5)")
    totals = t.sum(axis=-2).reshape(-1, 5)
    return _core.projection_pooled_shift(totals).reshape(*t.shape[:-2], 2)
