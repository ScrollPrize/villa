"""H-fiber pinning of the gap expander: the gap table built in closed form from pins.

A pin is a fiber point with an integer canonical sheet ``k`` and its position in
the intermediate (post-flow) space, where the gap expander acts radially:
``(theta, z, r)``. It asks for ``R_k(theta, z) = r``, with
``R_k = dr * theta / 2pi + sum_{j<k} gap_j`` the transform's own winding radii
(transforms.GapExpandingTransform.get_transformed_winding_radii).

The winding radii are one function of the unrolled coordinate ``u = k +
theta / 2pi``: ``R_k(2pi) == R_{k+1}(0)`` because gap ``j`` at ``2pi`` and gap
``j + 1`` at 0 sample the same point of the logit strip, and logit 0 is pinned
(gap_0(0) = dr). The table is therefore built as a residual field ``D(u, z)``
on a regular grid of ``theta_nodes`` nodes per turn (and the logit lattice's own
z rows), added to the current radii, so continuity across the seam holds by
construction:

1. residual per pin ``r - R_k(theta, z)`` under the fitted table;
2. bilinear splat of residual and weight onto the grid;
3. fill along the unrolled strip and z: a normalised box blur (``passes``
   times; the along-theta width is in voxels of arc, so in nodes it shrinks
   outward), with a confidence from the pin density relative to one fully
   covered fiber row, decaying to 0 over the blur support (fill_mode
   'holes' instead keeps the pinned nodes' own values, a membrane-regularised
   least-squares fit of the bilinear surface to the pins, refine_nodes, and
   blurs only into the nodes without pins);
4. fill across sheets: per (theta, z) column a tridiagonal least-squares
   solve, ``sum_k a_k (D_k - fill_k)^2 + sum_k (D_{k+1} - D_k)^2`` with
   ``a_k = stiffness * conf_k``; it interpolates linearly in k between
   confident sheets and is constant beyond the outermost one. Sheet 0 (and
   ``u = 1``, which the pinned logit fixes) is a hard zero anchor;
5. minimum gap: ``R_{k+1} >= R_k + min_gap + eps`` by a running max along k
   (which keeps seam continuity: the theta = 2pi column is the theta = 0
   column shifted by one sheet);
6. write-back: per gap j outward, the gap that puts R_{j+1} on its target at
   each of gap j's own strip pixels given the inner gaps already written
   (write_radius_change), inverted through the lower-bounded softplus. Gap
   ``G - 1`` (never used by the transform) and logit 0 (pinned) are left
   alone.

Steps 1-5 run once (build_target): the target radii come from the fitted
table's residuals only. Iterations repeat step 6 alone, writing the change
from the current radii to that fixed target, which shrinks what one
pixel-exact write leaves between strip pixels; they never refit the table to
what an earlier write left (that would fit the pins' noise).

The float64 grid work runs on the model device, or on the CPU for MPS (no
float64 there); transform evaluations always run on the model device.

All steps are tensor ops; with the splat weights, confidences and clamp
pattern held fixed the table is linear in the pin radii (stage 2 can
differentiate through it).
"""
from __future__ import annotations

import dataclasses
import math

import torch
import torch.nn.functional as F

from gap_parameterization import inverse_lower_bounded_gap, lower_bounded_gap
from transforms import pinned_scaled_gap_logits
from sample_spiral import get_theta_and_radii

# Points per chunk when sampling winding radii at pins (each point gathers G radii).
RADII_CHUNK = 65536
# Winding radii (points x G) per evaluation when radii_grid and the writes
# sample whole lattice rows (each evaluation holds several such float32
# arrays and the sampling grid).
GRID_RADII_CHUNK = 2 ** 24
# Grid nodes per row block of build_target (a dozen float64 [rows, num_u]
# grids are alive at once in a block); a grid that fits one block is built
# whole.
BUILD_BLOCK_NODES = 2 ** 25
# Strip logits per row block of direct_write's regulariser.
DIRECT_BLOCK_LOGITS = 2 ** 26
# Data weight of the hard zero anchor (sheet 0) in the across-sheet solve.
HARD_ANCHOR = 1.0e12


def work_device(device):
    """Where float64 grid work runs: the device itself, or the CPU for MPS."""
    device = torch.device(device)
    return torch.device('cpu') if device.type == 'mps' else device


def as_float64(x):
    """``x`` as float64 on its work device."""
    return x.to(work_device(x.device), torch.float64)


@dataclasses.dataclass(frozen=True)
class PinTableSettings:
    theta_nodes: int
    fill_theta_voxels: float = 16.0
    fill_z_voxels: float = 48.0
    fill_passes: int = 2
    max_fill_turns: float = 0.25
    pin_spacing_voxels: float = 16.0
    confidence_scale: float = 1.0
    anchor_stiffness: float = 100.0
    min_gap_eps: float = 1.0e-3
    # 'smooth': the normalised blur averages every node with its neighbours.
    # 'holes': nodes holding pins keep their own value (the splat mean, then
    # refine_iterations least-squares corrections against the pins) and are
    # held in the cross-sheet solve with pinned_stiffness; the blur only
    # fills nodes without pins.
    fill_mode: str = 'smooth'
    refine_iterations: int = 0
    # 'holes' only: weight of the membrane (a spring on every lattice edge,
    # along the angle and across rows alike, between two pinned nodes of a
    # sheet; relative to one pin's squared misfit) in the refinement's least
    # squares. It keeps the problem well posed where a node holds only a
    # sliver of its pins' bilinear weight (see refine_nodes).
    refine_smoothing: float = 0.03
    pinned_stiffness: float = 1.0e6
    # 'holes' only: after the writes, this many rounds of: the pins' misfit
    # under the WRITTEN transform (original pin radii minus achieved radii),
    # hole-filled like the residuals, added to the target, clamped and
    # written again (corrects what the write-back cannot reproduce).
    pin_iterations: int = 0
    # 'pixel': the outward per-gap write of the grid target (write_radius_change).
    # 'direct': then fit the stored logits to the pins themselves through the
    # transform's own radii (direct_write).
    write_mode: str = 'pixel'
    direct_steps: int = 200
    direct_lr: float = 2.0e-4
    direct_anchor: float = 1.0
    # Membrane on the direct write's change of the strip gaps: direct_smoothing
    # times the squared difference of that change between adjacent strip
    # nodes (along the angle and across rows), summed and divided by the pin
    # count, so one edge weighs direct_smoothing against one pin's squared
    # misfit. 0 (the default) leaves each pin's correction on its own nodes.
    direct_smoothing: float = 0.0
    # Coverage holes: every grid node of a sheet farther than this many voxels
    # (along the sheet: arc and z) from every node holding a pin of that
    # sheet is re-solved as a membrane (harmonic) interpolation of the target
    # radii around it, then kept between its neighbouring sheets
    # (membrane_hole_fill). 0 (the default) leaves holes as the fill and the
    # cross-sheet solve make them.
    hole_membrane_reach_voxels: float = 0.0
    # Only nodes within this many voxels of a pinned node of their sheet are
    # re-solved (larger unsupported regions, e.g. sheets or heights without
    # any fiber, keep their target); 0: no limit.
    hole_membrane_max_voxels: float = 0.0
    # What the membrane interpolates over a hole: 'radius' (the sheet's
    # target radius, then clamped between its neighbours) or 'gap_ratio'
    # (where the sheet sits between the sheets below and above it, 0..1, so
    # the filled sheet follows its neighbours' shape and stays between them).
    hole_membrane_quantity: str = 'radius'
    hole_membrane_max_iterations: int = 3000


def z_row(z, min_z, max_z, rows):
    """Continuous lattice row (0 .. rows - 1) of z, float64 on z's work
    device: the z coordinate of the gap expander's bilinear sampling."""
    return ((as_float64(z) - min_z) / (max_z - min_z) * (rows - 1)).clamp(0, rows - 1)


def strip_pixel(gap_expander, theta, z, winding):
    """Continuous strip pixel (column) and lattice row at which the gap
    expander samples gap ``winding`` at (theta, z): the transform's own
    strip coordinate (strip_coordinates) in pixel units (align_corners), and
    z_row. Both float64 on the work device."""
    params = gap_expander.params
    Z, L = int(params.logits.shape[-2]), int(params.logits.shape[-1])
    total = float(params.winding_first_logit_idx[-1])
    with torch.no_grad():
        coordinate = gap_expander.strip_coordinates(theta, winding)
    column = as_float64(coordinate) / total * (L - 1)
    row = z_row(z, float(gap_expander.min_z), float(gap_expander.max_z), Z).to(column.device)
    return column, row


class StripGeometry:
    """The gap expander's logit strip and the regular (u, z) grid of the table."""

    def __init__(self, gap_expander, theta_nodes):
        params = gap_expander.params
        self.device = params.logits.device
        self.work = work_device(self.device)
        self.num_by_winding = params.num_by_winding.to(self.work, torch.float64)
        self.first = params.winding_first_logit_idx.to(self.work, torch.float64)
        self.G = int(len(params.num_by_winding))
        self.L = int(params.logits.shape[-1])
        self.Z = int(params.logits.shape[-2])
        self.T = int(theta_nodes)
        if self.T < int(params.num_by_winding.max()):
            raise ValueError(
                f'theta_nodes {self.T} is below the largest per-winding logit count '
                f'{int(params.num_by_winding.max())}')
        self.min_z = float(gap_expander.min_z)
        self.max_z = float(gap_expander.max_z)
        # Sheets 0..G on the grid: sheet G only supplies u = G (sheet G-1 at 2pi).
        self.num_u = (self.G + 1) * self.T
        self.z_rows = torch.linspace(self.min_z, self.max_z, self.Z, device=self.work,
                                     dtype=torch.float64)
        self.row_spacing = (self.max_z - self.min_z) / max(self.Z - 1, 1)

    def z_to_row(self, z):
        return z_row(as_float64(z).to(self.work), self.min_z, self.max_z, self.Z)

    def nearest_node(self, u, z):
        """(row, column) of the nearest [Z, num_u] grid node of points at
        unrolled coordinate u and height z, int64 on the work device."""
        column = (as_float64(u).to(self.work) * self.T).round().long().clamp(0, self.num_u - 1)
        return self.z_to_row(z).round().long(), column

    def pixel_theta(self):
        """Per strip pixel p (align_corners sampling): its gap index j and
        angle fraction phi in [0, 1] (theta = 2pi phi), on the work device."""
        p = torch.arange(self.L, device=self.work, dtype=torch.float64)
        x = p * self.L / max(self.L - 1, 1)
        j = (torch.searchsorted(self.first[1:].contiguous(), x, right=True)).clamp(max=self.G - 1)
        phi = ((x - self.first[j]) / self.num_by_winding[j]).clamp(0, 1)
        return j, phi


def pin_radii(gap_expander, theta, z, sheet):
    """R_sheet(theta, z) under ``gap_expander`` (no grad, chunked; float32,
    evaluated on the model device, returned on ``theta``'s device)."""
    model_device = gap_expander.params.logits.device
    out = []
    with torch.no_grad():
        for begin in range(0, theta.numel(), RADII_CHUNK):
            sl = slice(begin, begin + RADII_CHUNK)
            radii = gap_expander.get_transformed_winding_radii(theta[sl].to(model_device),
                                                               z[sl].to(model_device))
            out.append(torch.gather(radii, -1, sheet[sl, None].long().to(model_device))
                       .squeeze(-1).to(theta.device))
    if not out:
        return torch.zeros(0, device=theta.device)
    return torch.cat(out)


def radii_grid(gap_expander, geom, rows=None):
    """R [Z, G, T + 1] (float64, work device) at theta = 2pi t / T, t = 0..T,
    on the lattice's z rows; ``rows`` = (lo, hi) for rows lo..hi - 1 only.
    Evaluated a few rows at a time (GRID_RADII_CHUNK radii; every value is
    per point)."""
    lo, hi = (0, geom.Z) if rows is None else rows
    t = torch.arange(geom.T + 1, device=geom.device, dtype=torch.float32)
    theta_row = 2 * math.pi * t / geom.T
    z_rows = geom.z_rows.to(geom.device, torch.float32)
    out = torch.empty(hi - lo, geom.G, geom.T + 1, dtype=torch.float64, device=geom.work)
    step = max(1, GRID_RADII_CHUNK // ((geom.T + 1) * geom.G))
    with torch.no_grad():
        for begin in range(lo, hi, step):
            end = min(begin + step, hi)
            theta = theta_row.expand(end - begin, -1).contiguous()
            z = z_rows[begin:end, None].expand(-1, geom.T + 1).contiguous()
            radii = gap_expander.get_transformed_winding_radii(theta, z)  # [n, T+1, G]
            out[begin - lo:end - lo] = as_float64(radii.permute(0, 2, 1)).to(geom.work)
    return out


def splat(geom, u, z, value, weight, row0=0, rows=None):
    """Bilinear splat of ``weight * value`` and ``weight`` onto the [Z, num_u]
    grid, or onto its rows row0 .. row0 + rows - 1 (every pin's two rows
    must lie there)."""
    rows = geom.Z if rows is None else int(rows)
    uc = (as_float64(u).to(geom.work) * geom.T).clamp(0, geom.num_u - 1)
    zc = geom.z_to_row(z)
    u0 = uc.floor().clamp(max=geom.num_u - 2)
    z0 = zc.floor().clamp(max=max(geom.Z - 2, 0))
    fu = uc - u0
    fz = zc - z0
    num = torch.zeros(rows * geom.num_u, device=geom.work, dtype=torch.float64)
    den = torch.zeros_like(num)
    value = as_float64(value).to(geom.work)
    weight = as_float64(weight).to(geom.work)
    for du, wu in ((0, 1 - fu), (1, fu)):
        for dz, wz in ((0, 1 - fz), (1, fz)):
            w = weight * wu * wz
            index = (((z0 + dz).clamp(max=geom.Z - 1) - row0) * geom.num_u + (u0 + du)).long()
            num.index_add_(0, index, w * value)
            den.index_add_(0, index, w)
    return num.view(rows, geom.num_u), den.view(rows, geom.num_u)


def sample_nodes(grid, geom, u, z, row0=0):
    """Bilinear sample of a [Z, num_u] node grid (or of its rows from
    ``row0`` on) at pins (u, z): the transpose of splat's weights."""
    uc = (as_float64(u).to(geom.work) * geom.T).clamp(0, geom.num_u - 1)
    zc = geom.z_to_row(z)
    u0 = uc.floor().clamp(max=geom.num_u - 2)
    z0 = zc.floor().clamp(max=max(geom.Z - 2, 0))
    fu, fz = uc - u0, zc - z0
    out = 0
    for du, wu in ((0, 1 - fu), (1, fu)):
        for dz, wz in ((0, 1 - fz), (1, fz)):
            out = out + wu * wz * grid[(z0 + dz).clamp(max=geom.Z - 1).long() - row0,
                                       (u0 + du).long()]
    return out


def membrane_edges(settings, pinned):
    """The membrane of refine_nodes: per u edge (node i to i + 1 of a row on
    the unrolled strip) and z edge (row to row + 1), the weight
    refine_smoothing if both ends are pinned, else zero. Isotropic in lattice
    units: the same along the angle and across rows, whatever the cells'
    physical aspect (h_u / h_z ranges from near 0 in the core to about 1 at
    the outer sheets) and whatever the pin density. Returns (u weights
    [Z, num_u - 1], z weights [Z - 1, num_u])."""
    lam = float(settings.refine_smoothing)
    along_u = lam * (pinned[:, :-1] & pinned[:, 1:]).to(torch.float64)
    along_z = lam * (pinned[:-1] & pinned[1:]).to(torch.float64)
    return along_u, along_z


def membrane_stiffness(along_u, along_z):
    """The Jacobi preconditioner's membrane part: per node, twice the sum of
    its edge weights (a bound on the membrane Hessian's row sum)."""
    stiffness = torch.zeros(along_z.shape[0] + 1, along_u.shape[1] + 1,
                            dtype=along_u.dtype, device=along_u.device)
    stiffness[:, :-1] += 2 * along_u
    stiffness[:, 1:] += 2 * along_u
    stiffness[:-1] += 2 * along_z
    stiffness[1:] += 2 * along_z
    return stiffness


def membrane_pull(values, along_u, along_z):
    """Minus the gradient of the membrane energy (half the weighted sum of
    squared edge differences) at ``values``."""
    pull = torch.zeros_like(values)
    step = along_u * (values[:, 1:] - values[:, :-1])
    pull[:, :-1] += step
    pull[:, 1:] -= step
    step = along_z * (values[1:] - values[:-1])
    pull[:-1] += step
    pull[1:] -= step
    return pull


def refine_nodes(num, den, geom, settings, u, z, residual, weight, row0=0, record=None):
    """(values on the pinned nodes, misfit report per iteration): the splat
    mean, then ``refine_iterations`` preconditioned Jacobi steps on

        sum_pins weight (residual - bilinear sample of the nodes)^2
          + sum_edges (membrane_edges weight) (difference across the edge)^2,

    each step adding (splat of the misfit + membrane pull) / (splat weight +
    membrane stiffness) at every pinned node (a step that cannot overshoot:
    the preconditioner bounds the Hessian's row sums).

    Without the membrane the least squares is ill posed: a node holding only
    a sliver b of its pins' bilinear weight (pins near the far corners of its
    cells) fits whatever those pins ask and its better-supported neighbours
    cannot give by moving ~1/b times as far, so wherever nearby pins disagree
    by a voxel or two such a node runs away, by about the misfit per
    iteration (single-node gap spikes of 100+ voxels on real fits, growing
    with the iteration count). The membrane holds such a node near its
    neighbours, with a pull that grows continuously with how far it departs
    from them (no threshold); a node its pins fix barely moves, and where the
    pins ask for one smooth surface the change is of the order of
    refine_smoothing times its local curvature (in lattice units) over the
    node's pin weight (a constant offset is not changed at all). A node whose
    only pin asks a more than its neighbours' pins, at bilinear weight b,
    settles about b a / (b^2 + refine_smoothing) from a neighbour joined by
    one edge (a / b unregularised); a row of such nodes under a fiber with n
    pins per node moves together, about n b a / (n b^2 + refine_smoothing),
    so the hold weakens as the pins get denser (the edge weight is
    absolute, the data weight sums over pins).
    The membrane's stationary point is a regularised least squares, so more
    iterations converge instead of running away.

    ``num``/``den`` may hold rows row0.. of the grid only (build_target's
    row blocks); ``record(step, misfit)``, when given, receives the pins'
    misfit at each step instead of the report's statistics."""
    pinned = den > 1e-12
    values = torch.where(pinned, num / den.clamp(min=1e-300), torch.zeros_like(num))
    iterations = int(settings.refine_iterations)
    smooth = iterations > 0 and float(settings.refine_smoothing) > 0
    if smooth:
        along_u, along_z = membrane_edges(settings, pinned)
        stiffness = membrane_stiffness(along_u, along_z)
    report = []
    for step in range(iterations + 1):
        misfit = residual - sample_nodes(values, geom, u, z, row0)
        if record is None:
            report.append(residual_stats(misfit))
        else:
            record(step, misfit)
        if step == iterations:
            break
        correction, weights = splat(geom, u, z, misfit, weight, row0, values.shape[0])
        del misfit
        if smooth:
            correction += membrane_pull(values, along_u, along_z)
            weights += stiffness
        values = torch.where(pinned, values + correction / weights.clamp(min=1e-300), values)
        del correction, weights
    return values, report


def hole_fill(num, den, geom, settings, dr, u, z, residual, weight, row0=0, record=None):
    """(fill, confidence, refinement report) for fill_mode 'holes': nodes
    with pin weight take their splat mean, refined against the ORIGINAL pin
    residuals by refine_nodes (a membrane-regularised least-squares fit of
    the bilinear surface); nodes without pins get the normalised blur of the
    pinned nodes' values (each pinned node weighing one), with the usual
    decaying confidence; pinned nodes get confidence pinned_stiffness /
    anchor_stiffness. ``row0``/``record``: as refine_nodes."""
    pinned = den > 1e-12
    values, report = refine_nodes(num, den, geom, settings, u, z, residual, weight, row0, record)
    half_u, arc = along_theta_half_width(geom, settings, dr)
    half_z = z_half_width(geom, settings)
    passes = int(settings.fill_passes)
    mask = pinned.to(values.dtype)
    blurred = box_blur(values * mask, half_u, half_z, passes)
    blurred_mask = box_blur(mask, half_u, half_z, passes)
    fill = torch.where(pinned, values, torch.where(blurred_mask > 1e-12,
                                                  blurred / blurred_mask.clamp(min=1e-300),
                                                  torch.zeros_like(values)))
    blurred_den = box_blur(den, half_u, half_z, passes)
    confidence = blurred_den.div_(box_blur(torch.ones_like(den), half_u, half_z, passes))
    del blurred_den
    expected = arc / float(settings.pin_spacing_voxels)
    confidence.mul_((2 * half_z + 1) * settings.confidence_scale).div_(expected).clamp_(0, 1)
    confidence = torch.where(pinned, torch.full_like(confidence,
                                                     settings.pinned_stiffness / settings.anchor_stiffness),
                             confidence)
    return fill, confidence, report


def _box_sum_last(x, half_width):
    """Sum over [i - h_i, i + h_i] along the last dim (clipped at the ends),
    with ``half_width`` an int64 tensor broadcastable to x's last dim."""
    n = x.shape[-1]
    c = F.pad(torch.cumsum(x, dim=-1), (1, 0))
    i = torch.arange(n, device=x.device)
    hi = (i + half_width + 1).clamp(max=n).expand(*x.shape[:-1], n)
    lo = (i - half_width).clamp(min=0).expand(*x.shape[:-1], n)
    return torch.gather(c, -1, hi) - torch.gather(c, -1, lo)


def along_theta_half_width(geom, settings, dr):
    """Per u node, the along-theta half-width in nodes: fill_theta_voxels of
    arc at the node's nominal radius u * dr (at least half a winding's
    radius), at least one node when the width is positive, capped at
    max_fill_turns."""
    u = torch.arange(geom.num_u, device=geom.work, dtype=torch.float64) / geom.T
    arc = 2 * math.pi * u.clamp(min=0.5) * float(dr) / geom.T
    cap = max(1, int(round(settings.max_fill_turns * geom.T)))
    low = 1 if settings.fill_theta_voxels > 0 else 0
    return (settings.fill_theta_voxels / arc).round().clamp(low, cap).long(), arc


def z_half_width(geom, settings):
    """The z half-width in lattice rows: at least one row when positive."""
    if settings.fill_z_voxels <= 0:
        return 0
    return max(1, int(round(settings.fill_z_voxels / geom.row_spacing)))


def box_blur(x, half_u, half_z, passes):
    for _ in range(passes):
        x = _box_sum_last(x, half_u)
        x = _box_sum_last(x.transpose(0, 1), half_z).transpose(0, 1)
    return x


def fill_sheets(num, den, geom, settings, dr):
    """(fill, confidence) on the [Z, num_u] grid: the normalised box blur of
    the splatted residuals, and the blurred pin weight relative to that of
    one fully covered fiber row at the pin spacing, clipped to [0, 1]."""
    half_u, arc = along_theta_half_width(geom, settings, dr)
    half_z = z_half_width(geom, settings)
    passes = int(settings.fill_passes)
    fill = box_blur(num, half_u, half_z, passes)
    blurred_den = box_blur(den, half_u, half_z, passes)
    fill = torch.where(blurred_den > 1e-12, fill / blurred_den.clamp(min=1e-300),
                       torch.zeros_like(fill))
    # One row of pins every pin_spacing voxels puts arc / spacing weight per
    # node; the z blur averages it over (2 half_z + 1) rows per pass, and the
    # repeated box's central weight is 1 / (2 half_z + 1).
    confidence = blurred_den.div_(box_blur(torch.ones_like(den), half_u, half_z, passes))
    del blurred_den
    expected = arc / float(settings.pin_spacing_voxels)
    confidence.mul_((2 * half_z + 1) * settings.confidence_scale).div_(expected).clamp_(0, 1)
    return fill, confidence


def solve_across_sheets(fill, confidence, geom, stiffness, rows_per_chunk=32):
    """D [Z, num_u]: per (theta node, z row) column over sheets 0..G, the
    minimiser of sum a_k (D_k - fill_k)^2 + sum (D_{k+1} - D_k)^2 with
    a_k = stiffness * conf_k, sheet 0 and u = 1 held at 0 (Thomas algorithm,
    vectorised over the columns, ``rows_per_chunk`` z rows at a time; any
    number of rows)."""
    K = geom.G + 1
    D = torch.empty_like(fill)
    neighbours = torch.full((K, 1, 1), 2.0, dtype=fill.dtype, device=fill.device)
    neighbours[0] = neighbours[-1] = 1.0
    for begin in range(0, fill.shape[0], rows_per_chunk):
        rows = slice(begin, min(begin + rows_per_chunk, fill.shape[0]))
        n = rows.stop - rows.start
        f = fill[rows].view(n, K, geom.T).permute(1, 0, 2).clone()  # [K, rows, T]
        a = (stiffness * confidence[rows]).view(n, K, geom.T).permute(1, 0, 2).clone()
        a[0] = HARD_ANCHOR
        f[0] = 0.0
        a[1, :, 0] = HARD_ANCHOR
        f[1, :, 0] = 0.0
        rhs = a * f
        diag = a + neighbours
        del a, f
        c_prime = torch.empty_like(rhs)
        d_prime = torch.empty_like(rhs)
        c_prime[0] = -1.0 / diag[0]
        d_prime[0] = rhs[0] / diag[0]
        for k in range(1, K):
            denominator = diag[k] + c_prime[k - 1]  # diag - lower * c', lower = -1
            c_prime[k] = -1.0 / denominator
            d_prime[k] = (rhs[k] + d_prime[k - 1]) / denominator
        out = torch.empty_like(rhs)
        out[-1] = d_prime[-1]
        for k in range(K - 2, -1, -1):
            out[k] = d_prime[k] - c_prime[k] * out[k + 1]
        # Exact zeros where the anchor is hard (the solve leaves ~1e-12 there).
        out[0] = 0.0
        out[1, :, 0] = 0.0
        D[rows] = out.permute(1, 0, 2).reshape(n, geom.num_u)
    return D


def radii_on_strip(radii, geom):
    """[Z, G, T + 1] sheet radii as the [Z, num_u] strip (u = k + t / T;
    the columns of sheet G past t = 0, which no sheet radius covers, are
    NaN). Inverse of residual_on_sheets on the columns it fills."""
    strip = torch.full((geom.Z, geom.num_u), float('nan'), dtype=radii.dtype, device=radii.device)
    strip[:, :geom.G * geom.T] = radii[:, :, :geom.T].reshape(geom.Z, geom.G * geom.T)
    strip[:, geom.G * geom.T] = radii[:, geom.G - 1, geom.T]
    return strip


def membrane_hole_fill(D, radii, pinned_nodes, geom, settings, dr, sheet_range, min_step):
    """(D, report) with the coverage holes re-solved: on the [Z, num_u] strip,
    a node is supported when a node holding a pin (``pinned_nodes``) lies
    within hole_membrane_reach_voxels of it along the sheet (arc at the
    node's nominal radius, and z); nodes of sheets outside ``sheet_range``
    (the pinned sheets), sheet 0, u = 1 and the strip past sheet G are held
    too. The free nodes' target radii A = radii + D become the membrane
    (harmonic) interpolation of the held ones, in the sheet's own metric
    (edge weights 1 / h^2 with h the arc per node along the angle and the row
    spacing in z; the strip runs on from one sheet into the next at the
    seam, and the spiral's linear growth along it is harmonic), by Jacobi-
    preconditioned conjugate gradients; then each free node is kept between
    the sheets below and above it (min_step from each, or midway when they
    are closer). A harmonic interpolation has no interior extremum, so it
    cannot overshoot the supported surroundings; it is not capped by how far
    it moves a node from the fitted table. Held nodes are unchanged."""
    reach = float(settings.hole_membrane_reach_voxels)
    A = radii_on_strip(radii, geom) + D
    u_index = torch.arange(geom.num_u, device=geom.work, dtype=torch.float64)
    arc = 2 * math.pi * (u_index / geom.T).clamp(min=0.5) * float(dr) / geom.T

    def near(distance):
        mask = _box_sum_last(pinned_nodes.to(torch.float32), (distance / arc).round().long())
        rows = int(round(distance / geom.row_spacing))
        return _box_sum_last(mask.transpose(0, 1), rows).transpose(0, 1) > 0.5

    half_u = (reach / arc).round().long()
    half_z = int(round(reach / geom.row_spacing))
    held = near(reach)
    limit = float(getattr(settings, 'hole_membrane_max_voxels', 0.0) or 0.0)
    if limit > reach:
        held |= ~near(limit)
    low, high = sheet_range
    column_held = (u_index < max(low, 1) * geom.T + 1) | (u_index >= (high + 1) * geom.T)
    held |= column_held[None, :]
    free = ~held
    report = {'reach_voxels': reach, 'max_voxels': limit,
              'quantity': getattr(settings, 'hole_membrane_quantity', 'radius'),
              'half_width_z_rows': half_z,
              'half_width_theta_nodes_min_max': [int(half_u.min()), int(half_u.max())],
              'free_nodes': int(free.sum()), 'grid_nodes': int(free.numel())}
    if not bool(free.any()):
        return D, report
    # Edge weights: along u between nodes i, i + 1 (the arc at their midpoint),
    # along z between rows.
    edge_arc = 0.5 * (arc[:-1] + arc[1:])
    w_u = (1.0 / edge_arc.square()).to(torch.float32)[None, :].expand(geom.Z, -1)
    w_z = torch.full((geom.Z - 1, geom.num_u), float(1.0 / geom.row_spacing ** 2),
                     dtype=torch.float32, device=geom.work)

    def apply(x):
        out = torch.zeros_like(x)
        step = w_u * (x[:, 1:] - x[:, :-1])
        out[:, :-1] -= step
        out[:, 1:] += step
        step = w_z * (x[1:] - x[:-1])
        out[:-1] -= step
        out[1:] += step
        return -out  # the weighted graph Laplacian L x (positive semidefinite)

    quantity = getattr(settings, 'hole_membrane_quantity', 'radius')
    T = geom.T
    if quantity == 'gap_ratio':
        below = torch.full_like(A, float('nan'))
        above = torch.full_like(A, float('nan'))
        below[:, T:] = A[:, :-T]
        above[:, :-T] = A[:, T:]
        span = above - below
        ratio = (A - below) / span
        valid = torch.isfinite(ratio) & (span > 2 * min_step)
        free &= valid
        report['free_nodes'] = int(free.sum())
        if not bool(free.any()):
            return D, report
        field = torch.where(valid, ratio, torch.zeros_like(ratio))
        # A node without a ratio (no sheet above or below it, or its
        # neighbours at the minimum gap) is absent, not a ratio of 0: no
        # edge reaches it.
        present = valid.to(torch.float32)
        w_u = w_u * present[:, 1:] * present[:, :-1]
        w_z = w_z * present[1:] * present[:-1]
        del present
    elif quantity == 'radius':
        field = A
    else:
        raise ValueError(f'hole_membrane_quantity {quantity!r}')
    diag = torch.zeros(geom.Z, geom.num_u, dtype=torch.float32, device=geom.work)
    diag[:, :-1] += w_u
    diag[:, 1:] += w_u
    diag[:-1] += w_z
    diag[1:] += w_z
    diag = torch.where(diag > 0, diag, torch.ones_like(diag))  # a node with no edge keeps x = 0
    mask = free.to(torch.float32)
    base = torch.nan_to_num(field)
    # Solve L (base + x) = 0 on the free nodes with x = 0 on the held ones.
    rhs = -(apply(base.to(torch.float32)) * mask)
    del base
    x = torch.zeros_like(rhs)
    r = rhs
    zvec = r / diag
    p = zvec.clone()
    rz = float((r * zvec).sum(dtype=torch.float64))
    norm0 = math.sqrt(float((rhs.double() ** 2).sum()))
    iterations = 0
    # Nothing to solve when the field is already harmonic on the free nodes.
    for iterations in (range(1, int(settings.hole_membrane_max_iterations) + 1) if norm0 > 0 else ()):
        Ap = apply(p) * mask
        curvature = float((p * Ap).sum(dtype=torch.float64))
        if curvature == 0:  # (apply is -L: the sign cancels in alpha)
            break
        alpha = rz / curvature
        x += alpha * p
        r -= alpha * Ap
        del Ap
        if math.sqrt(float((r.double() ** 2).sum())) <= 1e-6 * max(norm0, 1e-30):
            break
        zvec = r / diag
        rz_new = float((r * zvec).sum(dtype=torch.float64))
        p = zvec + (rz_new / rz) * p
        rz = rz_new
    report['cg_iterations'] = iterations
    report['cg_relative_residual'] = (math.sqrt(float((r.double() ** 2).sum())) / norm0
                                      if norm0 > 0 else 0.0)
    del r, zvec, p, rhs
    if quantity == 'gap_ratio':
        ratio = (field + x.to(field.dtype)).clamp(min_step / span, 1 - min_step / span)
        filled = torch.where(free, below + ratio * span, A)
        del below, above, span, ratio, field
    else:
        filled = torch.where(free, A + x.to(A.dtype), A)
    del x
    # Between the neighbouring sheets (one turn along the strip either side).
    clamped = 0
    for _ in range(4):
        below = torch.full_like(filled, -float('inf'))
        above = torch.full_like(filled, float('inf'))
        below[:, T:] = filled[:, :-T] + min_step
        above[:, :-T] = filled[:, T:] - min_step
        below, above = torch.nan_to_num(below, nan=-float('inf')), torch.nan_to_num(above, nan=float('inf'))
        within = torch.where(below <= above, filled.clamp(min=below, max=above), 0.5 * (below + above))
        moved = free & (within != filled)
        clamped = max(clamped, int(moved.sum()))
        filled = torch.where(moved, within, filled)
        if not bool(moved.any()):
            break
    report['clamped_nodes'] = clamped
    change = (filled - A)[free]
    report['change_voxels'] = residual_stats(change)
    D = torch.where(free, filled - radii_on_strip(radii, geom), D)
    return D, report


def residual_on_sheets(D, geom):
    """D as [Z, G, T + 1]: sheet k at t = 0..T (t = T is sheet k + 1 at t = 0)."""
    index = (torch.arange(geom.G, device=D.device)[:, None] * geom.T
             + torch.arange(geom.T + 1, device=D.device)[None, :])
    return D[:, index]


def clamp_min_gap(radii, min_step):
    """Running max along sheets (dim 1): R_k >= R_{k-1} + min_step. Returns
    the clamped radii and the mask of nodes where the clamp fired."""
    k = torch.arange(radii.shape[1], device=radii.device, dtype=radii.dtype)[None, :, None]
    clamped = torch.cummax(radii - k * min_step, dim=1).values + k * min_step
    # Exact where it did not fire (the running max returns the node itself
    # up to the rounding of the subtract-and-add).
    fired = clamped > radii + 1e-9 * (1 + radii.abs())
    return torch.where(fired, clamped, radii), fired


def _sheet_radii(gap_expander, theta, z, sheet, work):
    """R_sheet at [Z, n] points (theta, z) under the transform's current
    logits (its cache dropped first, as the logits change in place), as
    float64 on ``work``."""
    gap_expander._pinned_scaled_logits = None
    G = len(gap_expander.params.num_by_winding)
    step = max(1, GRID_RADII_CHUNK // max(1, theta.shape[-1] * G))
    out = []
    with torch.no_grad():
        for begin in range(0, theta.shape[0], step):
            part = theta[begin:begin + step]
            radii = gap_expander.get_transformed_winding_radii(
                part.flatten(), z[begin:begin + step].flatten())[..., sheet]
            out.append(radii.view(part.shape).to(work, torch.float64))
    return torch.cat(out)


def write_radius_change(delta, geom, gap_expander, logits, reference=None):
    """Write into ``logits`` (in place) the gaps that move winding radius
    R_{j+1} by ``delta`` ([Z, G, T + 1], linear in theta between grid
    nodes; relative to the radii of ``logits`` on entry) at the strip pixels
    of gap j, sheet by sheet outward.

    Each gap j is set from the target R_{j+1} minus the radius R_j the
    already written inner gaps give at gap j's own pixel angles, so the
    target is met exactly at every strip pixel (where bilinear logit
    sampling is exact) and resampling errors of the inner gaps do not
    accumulate outward; between pixels the bilinear logits leave an error.
    Gaps are floored at min_gap + 1e-3. A pixel whose target change and
    inner-radius change are both exactly zero keeps its logit; gap G - 1 and
    pixel 0 (pinned to zero) are never written. Returns the number of pixels
    the floor raised.

    With ``reference`` (another gap expander, possibly on a different
    lattice), ``delta`` is relative to the reference's radii instead and
    every pixel is written: delta = 0 resamples the reference's radius field
    onto this lattice."""
    j_of, phi = geom.pixel_theta()
    tc = phi * geom.T
    t0 = tc.floor().clamp(max=geom.T - 1).long()
    w = (tc - t0)
    floor = gap_expander.min_gap + 1e-3
    z = geom.z_rows.to(geom.device, torch.float32)
    dr = gap_expander.dr_per_winding.detach().to(geom.work, torch.float64)
    original = logits.detach().clone()
    floored_total = 0
    for j in range(geom.G - 1):
        pixels = torch.nonzero(j_of == j).squeeze(-1)
        pixels = pixels[pixels != 0]
        if not pixels.numel():
            continue
        theta = (2 * math.pi * phi[pixels]).to(geom.device, torch.float32)[None, :].expand(geom.Z, -1)
        zz = z[:, None].expand(-1, pixels.numel())
        change = torch.lerp(delta[:, j + 1, t0[pixels]], delta[:, j + 1, t0[pixels] + 1],
                            w[pixels][None, :])
        # Old radii: the reference, or the logits on entry; new inner radius:
        # the logits written so far.
        if reference is not None:
            old_outer = _sheet_radii(reference, theta, zz, j + 1, geom.work)
            old_inner = None
        else:
            with torch.no_grad():
                current = logits.detach().clone()
                logits.copy_(original)
                old_outer = _sheet_radii(gap_expander, theta, zz, j + 1, geom.work)
                old_inner = _sheet_radii(gap_expander, theta, zz, j, geom.work)
                logits.copy_(current)
        new_inner = _sheet_radii(gap_expander, theta, zz, j, geom.work)
        gap = old_outer + change - new_inner
        floored = gap < floor
        gap = gap.clamp(min=floor)
        effective = inverse_lower_bounded_gap(
            gap, dr, gap_expander.min_gap, gap_expander.softplus_bias,
            gap_expander.softplus_scale)
        stored = (effective / gap_expander.gap_expander_lr_scale).to(geom.device, logits.dtype)
        if old_inner is None:
            keep = torch.zeros_like(floored, device=geom.device)
        else:
            keep = ((change == 0) & (new_inner == old_inner) & ~floored).to(geom.device)
        floored_total += int((floored & ~keep.to(geom.work)).sum())
        pixels = pixels.to(geom.device)
        with torch.no_grad():
            column = logits[0, 0][:, pixels]
            logits[0, 0][:, pixels] = torch.where(keep, column, stored)
    if reference is not None:
        # Gap G - 1 moves no winding radius but is read beside gap G - 2 at
        # theta near 2pi (one strip): carry the reference's values over.
        pixels = torch.nonzero(j_of == geom.G - 1).squeeze(-1)
        theta = (2 * math.pi * phi[pixels]).to(geom.device, torch.float32)[None, :].expand(geom.Z, -1)
        zz = z[:, None].expand(-1, pixels.numel())
        reference._pinned_scaled_logits = None
        with torch.no_grad():
            latent = reference.get_logits_by_winding(theta.flatten(), zz.flatten())[..., geom.G - 1]
            gap = lower_bounded_gap(latent, reference.dr_per_winding.detach(), reference.min_gap,
                                    reference.softplus_bias, reference.softplus_scale)
        effective = inverse_lower_bounded_gap(
            as_float64(gap).to(geom.work), dr, gap_expander.min_gap, gap_expander.softplus_bias,
            gap_expander.softplus_scale)
        stored = (effective / gap_expander.gap_expander_lr_scale).to(geom.device, logits.dtype)
        with torch.no_grad():
            logits[0, 0][:, pixels.to(geom.device)] = stored.view(geom.Z, -1)
    gap_expander._pinned_scaled_logits = None
    return floored_total


def strip_gaps(gap_expander):
    """The gaps (voxels) the transform reads at each strip pixel: [Z, L]."""
    with torch.no_grad():
        logits = gap_expander._get_pinned_scaled_logits()[0, 0]
        return lower_bounded_gap(logits, gap_expander.dr_per_winding.detach(),
                                 gap_expander.min_gap, gap_expander.softplus_bias,
                                 gap_expander.softplus_scale)


def interpolate_grid_at_pins(grid, geom, u, z, row0=0):
    """Bilinear sample of a [Z, G, T + 1] sheet grid (or of its rows from
    ``row0`` on) at pins (u, z)."""
    u = as_float64(u).to(geom.work)
    sheet = u.floor().long().clamp(0, geom.G - 1)
    tc = ((u - sheet) * geom.T).clamp(0, geom.T)
    t0 = tc.floor().clamp(max=geom.T - 1)
    ft = tc - t0
    zc = geom.z_to_row(z)
    z0 = zc.floor().clamp(max=max(geom.Z - 2, 0))
    fz = zc - z0
    out = 0
    for dz, wz in ((0, 1 - fz), (1, fz)):
        for dt, wt in ((0, 1 - ft), (1, ft)):
            out = out + wz * wt * grid[(z0 + dz).clamp(max=geom.Z - 1).long() - row0, sheet,
                                       (t0 + dt).long()]
    return out


# residual_stats over more values than this works chunk by chunk (no
# float64 copy of the whole, no sort workspace).
STATS_WHOLE_LIMIT = 2 ** 26
STATS_CHUNK = 2 ** 24


def _kth_smallest_nonnegative(chunks, k):
    """The k-th smallest (1-based) of the nonnegative float64 values the
    ``chunks()`` iterator yields, exactly: a bisection over the IEEE bit
    patterns (monotone in the value for nonnegative doubles) counting the
    values at or below each candidate, one chunk at a time."""
    top = max(int(c.max().view(torch.int64)) for c in chunks())
    lo, hi = 0, top  # the answer's bit pattern lies in [lo, hi]
    while lo < hi:
        mid = (lo + hi) // 2
        t = torch.tensor(mid, dtype=torch.int64).view(torch.float64).item()
        if sum(int((c <= t).sum()) for c in chunks()) >= k:
            hi = mid
        else:
            lo = mid + 1
    return torch.tensor(lo, dtype=torch.int64).view(torch.float64).item()


def residual_stats(residual, absolute=False, mask=None):
    """count, mean, median, p95 and max of |residual| (of residual[mask]
    with a ``mask``; ``absolute``: the values are |residual| already, and are
    not copied when float64 on their work device). Beyond STATS_WHOLE_LIMIT
    values they are taken chunk by chunk (no copy of the whole): the same
    median (the lower one, as torch.median), p95 and max (exact order
    statistics), the mean summed per chunk."""
    flat = residual.reshape(-1)
    keep = None if mask is None else mask.reshape(-1)
    if flat.numel() > STATS_WHOLE_LIMIT:
        def chunks():
            for begin in range(0, flat.numel(), STATS_CHUNK):
                part = flat[begin:begin + STATS_CHUNK]
                if keep is not None:
                    part = part[keep[begin:begin + STATS_CHUNK]]
                if part.numel():
                    part = as_float64(part)
                    yield part if absolute else part.abs()
        n = sum(c.numel() for c in chunks())
        total = sum(float(c.sum()) for c in chunks())
        if not n:
            return {'count': 0}
        if math.isfinite(total):
            return {'count': n, 'mean': total / n,
                    'median': _kth_smallest_nonnegative(chunks, (n - 1) // 2 + 1),
                    'p95': _kth_smallest_nonnegative(chunks, max(1, math.ceil(0.95 * n))),
                    'max': max(float(c.max()) for c in chunks())}
    a = as_float64(residual if mask is None else residual[mask])
    a = (a if absolute else a.abs()).flatten()
    if not a.numel():
        return {'count': 0}
    p95 = torch.kthvalue(a, max(1, math.ceil(0.95 * a.numel()))).values
    return {'count': int(a.numel()), 'mean': float(a.mean()), 'median': float(a.median()),
            'p95': float(p95), 'max': float(a.max())}


def cell_spread(geom, u, z, value, threshold=0.5):
    """Per nearest grid cell (sheet, theta node, z row) holding two or more
    pins: the spread of their ``value`` (max - min and std; turns when value
    is a residual / dr). Counts the cells and pins whose spread exceeds
    threshold."""
    row, column = geom.nearest_node(u, z)
    cell = row * geom.num_u + column
    unique, inverse, counts = torch.unique(cell, return_inverse=True, return_counts=True)
    value = as_float64(value).to(geom.work)
    high = torch.full((len(unique),), -math.inf, dtype=torch.float64, device=value.device)
    low = torch.full_like(high, math.inf)
    high.scatter_reduce_(0, inverse, value, 'amax')
    low.scatter_reduce_(0, inverse, value, 'amin')
    total = torch.zeros_like(high).index_add_(0, inverse, value)
    squares = torch.zeros_like(high).index_add_(0, inverse, value * value)
    mean = total / counts
    std = (squares / counts - mean * mean).clamp(min=0).sqrt()
    spread = high - low
    multi = counts >= 2
    wide = multi & (spread > threshold)
    return {
        'cells': int(len(unique)), 'cells_multi': int(multi.sum()),
        'spread_mean': float(spread[multi].mean()) if multi.any() else 0.0,
        'spread_max': float(spread[multi].max()) if multi.any() else 0.0,
        'std_mean': float(std[multi].mean()) if multi.any() else 0.0,
        'cells_spread_over': int(wide.sum()),
        'pins_in_cells_spread_over': int(counts[wide].sum()),
        'threshold_turns': threshold,
    }


@dataclasses.dataclass
class PinTarget:
    """The fixed target of a pinning: grid radii before (``radii``) and
    after (``target``), the change ``delta`` = target - radii, the clamp
    mask, and at the pins the fitted radii and the intended ones (fitted +
    the interpolated change)."""
    geom: StripGeometry
    radii: torch.Tensor
    target: torch.Tensor
    delta: torch.Tensor
    fired: torch.Tensor
    pin_old: torch.Tensor
    pin_intended: torch.Tensor
    report: dict
    # At the pins: the fitted radius plus the change after each stage (the
    # splat mean of the pin's nearest node, the filled value, the cross-sheet
    # solve, before the clamp); pin_intended is after the clamp.
    pin_splat: torch.Tensor = None
    pin_fill: torch.Tensor = None
    pin_solve: torch.Tensor = None
    # After the clamp, before any pin round (pin_intended is the final target).
    pin_clamped: torch.Tensor = None
    # build_target(keep_grids=False) keeps only target and this [Z, G, T + 1]
    # mask of delta != 0 (radii, delta and fired are None).
    changed: torch.Tensor = None

    def changed_nodes(self):
        """[Z, G, T + 1] bool: the nodes the target moves (delta != 0)."""
        return self.changed if self.changed is not None else self.delta != 0


def build_target(gap_expander, pins, settings, *, block_nodes=BUILD_BLOCK_NODES,
                 keep_grids=True):
    """Steps 1-5 once, from the residuals of the fitted table. ``pins``:
    dict of tensors theta, z, r and int sheet (canonical k, 1 <= k <= G - 1)
    on the model device, and optionally a per-pin splat ``weight``.

    The grid work runs in blocks of z rows of about ``block_nodes`` grid
    nodes each, with the rows within reach of a block's own rows around it
    (a halo: the fill's z blur, the refinement's one row per iteration, the
    bilinear footprint), so a block's own rows and its pins' values are those
    of the whole grid; the steps along z (blur prefix sums) start at the
    block, so they round differently (float64, far below the float32
    table). Each pin is reported by the block holding its lower row. A grid
    that fits one block, and --hole-membrane-reach (a solve over the whole
    strip), run whole. ``keep_grids=False`` keeps only the target and the
    changed-node mask of the [Z, G, T + 1] grids (PinTarget.changed)."""
    geom = StripGeometry(gap_expander, settings.theta_nodes)
    theta, z, r, sheet = pins['theta'], pins['z'], pins['r'], pins['sheet']
    u = as_float64(sheet).to(geom.work) + as_float64(theta).to(geom.work) / (2 * math.pi)
    pin_old = as_float64(pin_radii(gap_expander, theta, z, sheet)).to(geom.work)
    residual = as_float64(r).to(geom.work) - pin_old
    weight = pins.get('weight')
    weight = torch.ones_like(residual) if weight is None else weight
    dr = float(gap_expander.dr_per_winding.detach())
    if settings.fill_mode not in ('holes', 'smooth'):
        raise ValueError(f'fill_mode {settings.fill_mode!r}')
    holes = settings.fill_mode == 'holes'
    min_step = gap_expander.min_gap + settings.min_gap_eps
    hole_membrane = float(settings.hole_membrane_reach_voxels) > 0
    halo = int(settings.fill_passes) * z_half_width(geom, settings) + 3
    if holes:
        halo += int(settings.refine_iterations) + 1
    core = max(1, int(block_nodes) // geom.num_u - 2 * halo)
    if hole_membrane or core >= geom.Z:
        core = geom.Z
    whole = core == geom.Z
    zc = geom.z_to_row(z)
    z0 = zc.floor().clamp(max=max(geom.Z - 2, 0)).long()
    z1 = (z0 + 1).clamp(max=geom.Z - 1)
    shape = (geom.Z, geom.G, geom.T + 1)
    pin_splat, pin_fill, pin_solve, pin_intended = (torch.empty_like(residual) for _ in range(4))
    target_grid = torch.empty(shape, dtype=torch.float64, device=geom.work)
    if keep_grids:
        radii_out = torch.empty_like(target_grid)
        delta_out = torch.empty_like(target_grid)
        fired_out = torch.empty(shape, dtype=torch.bool, device=geom.work)
        changed_out = None
    else:
        radii_out = delta_out = fired_out = None
        changed_out = torch.empty(shape, dtype=torch.bool, device=geom.work)
    misfits = None
    if holes and not whole:
        misfits = torch.empty(int(settings.refine_iterations) + 1, residual.numel(),
                              dtype=torch.float64)
    counts = {'clamp_nodes': 0, 'clamp_confident_nodes': 0, 'clamp_confident_columns': 0,
              'confident_nodes': 0}
    overrides, max_abs_delta, refinement, hole_report = [], 0.0, None, None
    for c0 in range(0, geom.Z, core):
        c1 = min(c0 + core, geom.Z)
        s0, s1 = (0, geom.Z) if whole else (max(0, c0 - halo), min(geom.Z, c1 + halo))
        e1 = min(c1 + 1, s1)  # the core pins' upper rows reach c1
        if whole:
            idx = torch.arange(residual.numel(), device=geom.work)
            own = torch.ones_like(idx, dtype=torch.bool)
        else:
            idx = torch.nonzero((z0 >= s0) & (z1 < s1)).squeeze(-1)
            own = (z0[idx] >= c0) & (z0[idx] < c1)
        bu, bz, bres, bw = u[idx], z[idx], residual[idx], weight[idx]
        own_idx = idx[own]
        ou, oz = bu[own], bz[own]
        num, den = splat(geom, bu, bz, bres, bw, s0, s1 - s0)
        if holes:
            record = None
            if misfits is not None:
                def record(step, misfit, own=own, own_idx=own_idx.cpu()):
                    misfits[step, own_idx] = misfit[own].cpu()
            fill, confidence, refinement = hole_fill(num, den, geom, settings, dr, bu, bz, bres, bw,
                                                     s0, record)
        else:
            fill, confidence = fill_sheets(num, den, geom, settings, dr)
        node_z, node_u = geom.nearest_node(ou, oz)
        node_z = node_z - s0
        pin_splat[own_idx] = pin_old[own_idx] + (num[node_z, node_u]
                                                 / den[node_z, node_u].clamp(min=1e-300))
        del num, den, bu, bz, bres, bw
        D = solve_across_sheets(fill, confidence, geom, settings.anchor_stiffness)
        pin_fill[own_idx] = pin_old[own_idx] + interpolate_grid_at_pins(
            residual_on_sheets(fill, geom), geom, ou, oz, s0)
        del fill
        rows = slice(c0 - s0, e1 - s0)
        radii = radii_grid(gap_expander, geom, (c0, e1))
        D = D[rows]
        if hole_membrane:  # whole: rows are every row
            pinned_nodes = splat(geom, u, z, torch.ones_like(residual),
                                 torch.ones_like(residual))[1] > 1e-12
            D, hole_report = membrane_hole_fill(D, radii, pinned_nodes, geom, settings, dr,
                                                sheet_range=(int(sheet.min()), int(sheet.max())),
                                                min_step=min_step)
            del pinned_nodes
        D_sheets = residual_on_sheets(D, geom)
        del D
        pinned = radii + D_sheets
        target, fired = clamp_min_gap(pinned, min_step)
        # The radius change per node: D, or the clamp's value where it fired.
        delta = torch.where(fired, target - radii, D_sheets)
        pin_intended[own_idx] = pin_old[own_idx] + interpolate_grid_at_pins(delta, geom, ou, oz, c0)
        pin_solve[own_idx] = pin_old[own_idx] + interpolate_grid_at_pins(D_sheets, geom, ou, oz, c0)
        del D_sheets
        confident = residual_on_sheets(confidence[rows].clamp(max=1), geom) >= 0.5
        del confidence
        k = c1 - c0
        overridden = (fired & confident)[:k]
        counts['clamp_nodes'] += int(fired[:k].sum())
        counts['clamp_confident_nodes'] += int(overridden.sum())
        counts['clamp_confident_columns'] += int(overridden.any(dim=1).sum())
        counts['confident_nodes'] += int(confident[:k].sum())
        overrides.append((target - pinned)[:k][overridden] / dr)
        max_abs_delta = max(max_abs_delta, float(delta[:k].abs().max()))
        del target, pinned, confident, overridden
        target_grid[c0:c1] = radii[:k] + delta[:k]
        if keep_grids:
            radii_out[c0:c1] = radii[:k]
            delta_out[c0:c1] = delta[:k]
            fired_out[c0:c1] = fired[:k]
        else:
            changed_out[c0:c1] = delta[:k] != 0
        del radii, delta, fired
    if misfits is not None:
        refinement = [residual_stats(row) for row in misfits]
        del misfits
    half_u, _ = along_theta_half_width(geom, settings, dr)
    report = {
        'residual_before': residual_stats(residual),
        'half_width_z_rows': z_half_width(geom, settings),
        'half_width_theta_nodes_min_max': [int(half_u.min()), int(half_u.max())],
        'clamp_nodes': counts['clamp_nodes'],
        'grid_nodes': int(math.prod(shape)),
        'clamp_confident_nodes': counts['clamp_confident_nodes'],
        'clamp_confident_columns': counts['clamp_confident_columns'],
        'clamp_confident_override_turns': residual_stats(torch.cat(overrides)),
        'confident_nodes': counts['confident_nodes'],
        'max_abs_delta': max_abs_delta,
        'cell_spread_residual': cell_spread(geom, u, z, residual / dr),
        'table_vs_pins': residual_stats(as_float64(r).to(geom.work) - pin_intended),
        'refinement_misfit_per_iteration': refinement,
        'hole_membrane': hole_report,
        'row_blocks': len(range(0, geom.Z, core)),
    }
    return PinTarget(geom, radii_out, target_grid, delta_out, fired_out, pin_old, pin_intended,
                     report, pin_splat, pin_fill, pin_solve, pin_intended.clone(),
                     changed=changed_out)


def _write_once(plan, geom, make_gap_expander, logits, pins, holdout, changed_nodes,
                iterations_report, iteration, iterations, log):
    """One write toward plan.target and its errors (pin_gap_table). The
    grid differences are formed in place (one grid besides the target)."""
    gap_expander = make_gap_expander()
    change = radii_grid(gap_expander, geom)
    torch.sub(plan.target, change, out=change)
    floored = write_radius_change(change, geom, gap_expander, logits)
    del change
    gap_expander = make_gap_expander()
    node_error = radii_grid(gap_expander, geom).sub_(plan.target).abs_()
    achieved = as_float64(pin_radii(gap_expander, pins['theta'], pins['z'],
                                    pins['sheet'])).to(geom.work)
    entry = {
        'floored_pixels': floored,
        'node_write_error': residual_stats(node_error, absolute=True),
        'node_write_error_changed_nodes': residual_stats(node_error, absolute=True,
                                                         mask=changed_nodes),
        'pin_write_error': residual_stats(achieved - plan.pin_intended),
        'pin_residual': residual_stats(as_float64(pins['r']).to(geom.work) - achieved),
    }
    if holdout is not None and holdout['r'].numel():
        entry['holdout_residual'] = residual_stats(
            as_float64(holdout['r']) - as_float64(pin_radii(
                gap_expander, holdout['theta'], holdout['z'], holdout['sheet'])))
    iterations_report.append(entry)
    n, p, q = entry['node_write_error'], entry['pin_write_error'], entry['pin_residual']
    log(f'gap pinning write {iteration + 1}/{iterations}: write error at nodes mean '
        f'{n["mean"]:.4f}, p95 {n["p95"]:.4f}, max {n["max"]:.3f}; at pins mean '
        f'{p["mean"]:.4f}, p95 {p["p95"]:.4f}, max {p["max"]:.3f}; pin |residual| mean '
        f'{q["mean"]:.3f}, median {q["median"]:.3f}, p95 {q["p95"]:.3f} voxels; pixel floor '
        f'{floored:,}' + (f'; holdout |residual| mean {entry["holdout_residual"]["mean"]:.3f}'
                          if 'holdout_residual' in entry else ''))


def pin_gap_table(make_gap_expander, logits, pins, settings, iterations, *, holdout=None,
                  diagnostics=None,
                  log=print, barriers=None):
    """Build the target once (build_target), then ``iterations`` writes of
    the change from the current radii to it into ``logits`` (the stored
    parameter, in place). ``make_gap_expander()`` returns a fresh transform
    over ``logits``. Per iteration: the write error at the grid nodes and at
    the pins (achieved minus intended), the pin residual and, with
    ``holdout`` pins, theirs. Logs and returns the summary.

    The starting logits and gaps (compared at the end) wait on the CPU, and
    without ``diagnostics`` the plan keeps only its target grid
    (build_target keep_grids), released before the direct write."""
    gap_expander = make_gap_expander()
    original_logits = logits.detach().to('cpu', copy=True)
    gaps_before = strip_gaps(gap_expander).cpu()
    plan = build_target(gap_expander, pins, settings, keep_grids=diagnostics is not None)
    if diagnostics is not None:
        diagnostics['plan'] = plan
    geom = plan.geom
    report = plan.report
    changed_nodes = plan.changed_nodes()
    log(f'gap pinning target: pin |residual| mean {report["residual_before"]["mean"]:.3f}, '
        f'median {report["residual_before"]["median"]:.3f}, p95 '
        f'{report["residual_before"]["p95"]:.3f} voxels; table vs pins mean '
        f'{report["table_vs_pins"]["mean"]:.3f}, median {report["table_vs_pins"]["median"]:.3f}; '
        f'fill half-widths z {report["half_width_z_rows"]} rows, theta '
        f'{report["half_width_theta_nodes_min_max"]} nodes; min-gap clamp at '
        f'{report["clamp_nodes"]:,} of {report["grid_nodes"]:,} (k, theta, z) nodes '
        f'({report["clamp_confident_nodes"]:,} on confident sheets, in '
        f'{report["clamp_confident_columns"]:,} columns); cells with residual spread > 0.5 '
        f'turns: {report["cell_spread_residual"]["cells_spread_over"]:,} of '
        f'{report["cell_spread_residual"]["cells_multi"]:,} multi-pin cells '
        f'({report["cell_spread_residual"]["pins_in_cells_spread_over"]:,} pins)')
    iterations_report = []
    pin_rounds = []
    u_pins = as_float64(pins['sheet']).to(geom.work) + as_float64(pins['theta']).to(geom.work) / (2 * math.pi)
    # No write pass writes nothing: no pin round and no direct write either.
    rounds = int(settings.pin_iterations) if settings.fill_mode == 'holes' else 0
    for round_ in (range(rounds + 1) if int(iterations) > 0 else ()):
        if round_ > 0:
            gap_expander = make_gap_expander()
            achieved = as_float64(pin_radii(gap_expander, pins['theta'], pins['z'],
                                            pins['sheet'])).to(geom.work)
            misfit = as_float64(pins['r']).to(geom.work) - achieved
            weight = pins.get('weight')
            weight = torch.ones_like(misfit) if weight is None else as_float64(weight).to(geom.work)
            num, den = splat(geom, u_pins, pins['z'], misfit, weight)
            correction, _, _ = hole_fill(num, den, geom, settings,
                                         float(gap_expander.dr_per_winding.detach()),
                                         u_pins, pins['z'], misfit, weight)
            del num, den
            correction[:, :geom.T + 1] = 0.0  # sheet 0 and u = 1 stay fixed
            old_target = plan.target
            target, _ = clamp_min_gap(old_target + residual_on_sheets(correction, geom),
                                      gap_expander.min_gap + settings.min_gap_eps)
            plan.pin_intended = plan.pin_intended + interpolate_grid_at_pins(
                target - old_target, geom, u_pins, pins['z'])
            plan.target = target
            changed_nodes = changed_nodes | (target != old_target)
        for iteration in range(int(iterations)):
            _write_once(plan, geom, make_gap_expander, logits, pins, holdout, changed_nodes,
                        iterations_report, iteration, iterations, log)
        pin_rounds.append(iterations_report[-1]['pin_residual'])
        log(f'gap pinning round {round_}/{rounds}: pin |residual| mean '
            f'{pin_rounds[-1]["mean"]:.3f}, median {pin_rounds[-1]["median"]:.3f}, p95 '
            f'{pin_rounds[-1]["p95"]:.3f} voxels')
    del changed_nodes
    if diagnostics is None:
        del plan
    direct = None
    if settings.write_mode not in ('pixel', 'direct'):
        raise ValueError(f'write_mode {settings.write_mode!r}')
    if settings.write_mode == 'direct' and int(iterations) > 0:
        direct = direct_write(make_gap_expander, logits, pins, settings, log=log, barriers=barriers)
    gap_expander = make_gap_expander()
    gaps_after = strip_gaps(gap_expander)
    changed = (logits.detach() != original_logits.to(logits.device))
    del original_logits
    gap_change = as_float64(gaps_after - gaps_before.to(gaps_after.device)).abs()
    summary = {
        'target': report,
        'writes': iterations_report,
        'pin_rounds': pin_rounds,
        'direct_write': direct,
        'logits_changed': int(changed.sum()),
        'logits_total': int(changed.numel()),
        'gap_change_max': float(gap_change.max()),
        'gap_change_mean': float(gap_change.mean()),
        'min_gap_after': float(gaps_after.min()),
    }
    log(f'gap pinning: {summary["logits_changed"]:,} of {summary["logits_total"]:,} logits '
        f'changed; |gap change| max {summary["gap_change_max"]:.3f}, mean '
        f'{summary["gap_change_mean"]:.3f} voxels; smallest gap {summary["min_gap_after"]:.3f}')
    return summary


def resample_gap_table(reference, gap_expander, logits, iterations=3):
    """Write into ``logits`` (the stored parameter of ``gap_expander``, any
    lattice) the radius field of ``reference``, ``iterations`` outward sweeps
    of write_radius_change against it. One sweep is exact at each strip pixel
    except near theta = 2pi, where gap j is read beside the first pixel of
    gap j + 1, which that sweep writes only afterwards; each further sweep
    starts from the written table, so that coupling shrinks. Returns the
    radius change against the reference on a grid of this lattice's nodes
    ([Z, G, T + 1] float64, work device)."""
    geom = StripGeometry(gap_expander, int(gap_expander.params.num_by_winding.max()))
    target = radii_grid(reference, geom)
    for _ in range(int(iterations)):
        write_radius_change(torch.zeros_like(target), geom, gap_expander, logits,
                            reference=reference)
    gap_expander._pinned_scaled_logits = None
    return radii_grid(gap_expander, geom) - target


def near_cells(geom, u_from, z_from, u_to, z_to, cells):
    """Whether each ``to`` point's nearest grid node (theta node on the
    unrolled strip, z row) lies within ``cells`` nodes (Chebyshev) of the
    nearest node of a ``from`` point; ``cells`` = 0 means the same nearest
    node. (The splat spreads each pin bilinearly over its four surrounding
    nodes; this test looks at the nearest one only.)"""
    return cell_distance(geom, u_from, z_from, u_to, z_to, int(cells)) <= int(cells)


def cell_distance(geom, u_from, z_from, u_to, z_to, max_cells):
    """Chebyshev distance in grid cells (theta nodes on the unrolled strip,
    z rows) from each ``to`` point's cell to the nearest cell holding a
    ``from`` point, capped at max_cells + 1."""
    zt, ut = geom.nearest_node(u_to, z_to)
    zf, uf = geom.nearest_node(u_from, z_from)
    distance = torch.full((geom.Z, geom.num_u), max_cells + 1, dtype=torch.int16, device=geom.work)
    reached = torch.zeros(geom.Z, geom.num_u, dtype=torch.bool, device=geom.work)
    reached[zf, uf] = True
    distance[reached] = 0
    for step in range(1, max_cells + 1):
        reached = F.max_pool2d(reached[None, None].float(), 3, stride=1, padding=1)[0, 0] > 0
        distance[reached & (distance > step)] = step
    return distance[zt, ut]


def containing_winding(gap_expander, intermediate_zyx):
    """The winding c (between R_c and R_{c+1}) holding each intermediate
    point, as the gap expander's own inverse brackets it: floor of the
    shifted canonical radius over dr, clipped to [0, G - 2] like the
    inverse's search."""
    with torch.no_grad():
        canonical = gap_expander.inv(intermediate_zyx)
        _, _, shifted = get_theta_and_radii(canonical[..., 1:], gap_expander.dr_per_winding)
    G = len(gap_expander.params.num_by_winding)
    return torch.floor(shifted / gap_expander.dr_per_winding.detach()).long().clamp(0, G - 2)


def offset_pin_radius(radius, offset, stretch, gap, dr):
    """The radius a pin asks of its sheet k for a point an ``offset`` (input
    voxels) outward of it, as the fiber loss defines that offset: the loss
    subtracts ``offset * stretch`` from the point's spiral radius, with
    ``stretch`` sample_spiral.get_radial_normal_stretch of the full slice ->
    spiral transform (which includes the tilt of the sheet against the
    radial direction). For a point inside winding c the gap expander maps
    radius linearly, ``dr`` spiral voxels per ``gap_c = R_{c+1} - R_c``
    intermediate voxels, so ``stretch`` = O * dr / gap_c (O the stretch of
    the outer maps) and the point sits on target when R_k = radius - offset
    * stretch * gap_c / dr. ``gap`` must be that of the winding holding the
    point (containing_winding): k for a point outward of its sheet, k - 1
    for one still inward of it (not R_{k+1} - R_k). Evaluated with the fitted table's stretch and gap."""
    return radius - offset * stretch * gap / dr


def roughness(gap_expander, geom, sheets):
    """RMS second difference (voxels) of the winding radii R_k on the grid
    of ``geom`` along theta (consecutive theta nodes) and along z
    (consecutive lattice rows), over the given sheet range [lo, hi]."""
    lo, hi = sheets
    radii = radii_grid(gap_expander, geom)[:, lo:hi + 1]
    d_theta = radii[:, :, 2:] - 2 * radii[:, :, 1:-1] + radii[:, :, :-2]
    d_z = radii[2:] - 2 * radii[1:-1] + radii[:-2]
    return {'theta_rms': float(d_theta.pow(2).mean().sqrt()), 'z_rms': float(d_z.pow(2).mean().sqrt()),
            'theta_p99': float(torch.quantile(d_theta.abs().flatten()[::97].float(), 0.99)),
            'z_p99': float(torch.quantile(d_z.abs().flatten()[::97].float(), 0.99))}


def pin_footprint(gap_expander, theta, z, sheet):
    """[Z, L] bool: the strip pixels gap k - 1 samples (bilinearly) at each
    pin on sheet k, i.e. the logits that move R_k there and nothing inner."""
    params = gap_expander.params
    Z, L = int(params.logits.shape[-2]), int(params.logits.shape[-1])
    column, row = strip_pixel(gap_expander, theta, z, (sheet.long() - 1).clamp(min=0))
    x0 = column.floor().long().clamp(0, L - 1)
    z0 = row.floor().long().clamp(0, Z - 1)
    mask = torch.zeros(Z, L, dtype=torch.bool, device=x0.device)
    for dx in (0, 1):
        for dz in (0, 1):
            mask[(z0 + dz).clamp(max=Z - 1), (x0 + dx).clamp(max=L - 1)] = True
    return mask.to(params.logits.device)


def direct_write_limits(gap_expander, theta, z, sheet, misfit, gap_below, off=0.5, spread=1.0):
    """What limits the pins still off by more than ``off`` voxels after a
    direct write: another pin in the same bilinear cell of gap k - 1 whose
    misfit differs (the cell's misfit spread above ``spread`` voxels), or the
    min-gap bound (gap_below, R_k - R_{k-1} at the pin, within 0.05 of it)."""
    params = gap_expander.params
    L = int(params.logits.shape[-1])
    column, row = strip_pixel(gap_expander, theta, z, (sheet.long() - 1).clamp(min=0))
    cell = row.floor().long() * L + column.floor().long()
    cells, inverse, counts = torch.unique(cell, return_inverse=True, return_counts=True)
    e = as_float64(misfit).to(cell.device)
    high = torch.full((len(cells),), -math.inf, dtype=e.dtype, device=e.device).scatter_reduce_(0, inverse, e, 'amax')
    low = torch.full((len(cells),), math.inf, dtype=e.dtype, device=e.device).scatter_reduce_(0, inverse, e, 'amin')
    conflict = (counts[inverse] >= 2) & ((high - low)[inverse] > spread)
    at_floor = as_float64(gap_below).to(cell.device) <= gap_expander.min_gap + 0.05
    is_off = e.abs() > off
    return {'pins_off_by_half_voxel': int(is_off.sum()),
            'in_conflicting_cell': int((is_off & conflict).sum()),
            'at_min_gap': int((is_off & at_floor).sum()),
            'neither': int((is_off & ~conflict & ~at_floor).sum()),
            'non_conflicting_pins_misfit': residual_stats(e[~conflict & ~at_floor])}


def direct_write(make_gap_expander, logits, pins, settings, chunk=262144, check_every=25,
                 log=print, barriers=None):
    """Fit the stored gap logits to the pins directly: Adam on ``logits``
    minimising mean (R_k(pin) - r_pin)^2 with the transform's own radii
    (get_transformed_winding_radii) plus direct_anchor times the weighted mean
    squared change of the strip gaps from the starting table, the weight
    being 1 on pixels outside every pin's footprint and 1e-3 inside (so empty
    regions stay at the hole-filled target), plus, with direct_smoothing > 0, a
    membrane on that change (see the setting). The lower-bounded softplus keeps
    every gap above min_gap; logit 0 stays as stored (the transform pins it to
    zero). ``barriers`` (theta, z, sheet, r_low, r_high, optional weight) are
    one-sided: each asks R_k <= r_low and R_{k+1} >= r_high at its position
    (a point that must stay between its sheet and the next one out) and adds
    weight * (relu(R_k - r_low)^2 + relu(r_high - R_{k+1})^2) / n, so a
    violated barrier weighs like a pin and a satisfied one nothing; their
    footprints count as pinned for the anchor. Returns the pin misfit (voxels) at step 0 and every check_every
    steps, and the time and peak memory."""
    import time
    device = logits.device
    started = time.perf_counter()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    theta, z, r, sheet = pins['theta'], pins['z'], pins['r'], pins['sheet'].long()
    n = theta.numel()
    gap_expander = make_gap_expander()
    with torch.no_grad():
        start_gaps = strip_gaps(gap_expander).detach().clone()
        footprint = pin_footprint(gap_expander, theta, z, sheet)
        if barriers is not None:
            b_sheet = barriers['sheet'].long()
            footprint = (footprint | pin_footprint(gap_expander, barriers['theta'], barriers['z'], b_sheet)
                         | pin_footprint(gap_expander, barriers['theta'], barriers['z'], b_sheet + 1))
    barrier_weight = 1.0 if barriers is None else float(barriers.get('weight', 1.0))
    barrier_history = []
    anchor = torch.where(footprint, torch.full_like(start_gaps, 1e-3), torch.ones_like(start_gaps))
    anchor[:, 0] = 0.0
    anchor_total = float(anchor.sum())
    stored_zero = logits.detach()[..., 0].clone()
    optimiser = torch.optim.Adam([logits], lr=settings.direct_lr)
    history = []
    steps = int(settings.direct_steps)
    smoothing = float(settings.direct_smoothing)
    for step in range(steps + 1):
        optimiser.zero_grad(set_to_none=True)
        errors, gaps_below = [], []
        for begin in range(0, n, chunk):
            sl = slice(begin, begin + chunk)
            current = make_gap_expander()
            # Only the logits are fitted: no gradient reaches dr (or anything else).
            current.dr_per_winding = current.dr_per_winding.detach()
            radii = current.get_transformed_winding_radii(theta[sl], z[sl])
            error = torch.gather(radii, -1, sheet[sl, None]).squeeze(-1) - r[sl]
            (error.pow(2).sum() / n).backward()
            errors.append(error.detach())
            if step == steps:
                below = torch.gather(radii, -1, (sheet[sl, None] - 1).clamp(min=0)).squeeze(-1)
                gaps_below.append((torch.gather(radii, -1, sheet[sl, None]).squeeze(-1) - below).detach())
        if barriers is not None:
            over = []
            for begin in range(0, b_sheet.numel(), chunk):
                sl = slice(begin, begin + chunk)
                current = make_gap_expander()
                current.dr_per_winding = current.dr_per_winding.detach()
                radii = current.get_transformed_winding_radii(barriers['theta'][sl], barriers['z'][sl])
                inner = torch.gather(radii, -1, b_sheet[sl, None]).squeeze(-1) - barriers['r_low'][sl]
                outer = barriers['r_high'][sl] - torch.gather(radii, -1, b_sheet[sl, None] + 1).squeeze(-1)
                (barrier_weight * (torch.relu(inner).pow(2).sum() + torch.relu(outer).pow(2).sum()) / n).backward()
                over.append(torch.stack([inner.detach(), outer.detach()], -1))
            if step % check_every == 0 or step == steps:
                over = torch.cat(over)
                violated = (over > 0).any(-1)
                barrier_history.append({
                    'step': step, 'points': int(over.shape[0]),
                    'sheet_past_point': float((over[:, 0] > 0).double().mean()),
                    'next_sheet_inside_point': float((over[:, 1] > 0).double().mean()),
                    'violated': float(violated.double().mean()),
                    'violation': residual_stats(over.clamp(min=0).amax(-1)[violated]) if bool(violated.any()) else None})
                log(f'direct write step {step}/{steps}: barriers violated {100 * barrier_history[-1]["violated"]:.2f}% '
                    f'(sheet past the point {100 * barrier_history[-1]["sheet_past_point"]:.2f}%, next sheet inside it '
                    f'{100 * barrier_history[-1]["next_sheet_inside_point"]:.2f}%)')
        # The regulariser in blocks of z rows (DIRECT_BLOCK_LOGITS logits),
        # each with its own backward: a block's z membrane takes in the first
        # row of the next block, its anchor and angle terms only its own rows.
        current = make_gap_expander()
        rows = start_gaps.shape[0]
        block = max(1, DIRECT_BLOCK_LOGITS // max(1, start_gaps.shape[1]))
        regulariser = 0.0
        for begin in range(0, rows, block):
            end = min(begin + block, rows)
            reach = min(end + 1, rows) if smoothing > 0 else end
            gaps = lower_bounded_gap(
                pinned_scaled_gap_logits(current.params.combined_logits()[..., begin:reach, :],
                                         current.gap_expander_lr_scale)[0, 0],
                current.dr_per_winding.detach(), current.min_gap,
                current.softplus_bias, current.softplus_scale)
            change = gaps - start_gaps[begin:reach]
            own = change[:end - begin]
            part = settings.direct_anchor * (anchor[begin:end] * own.pow(2)).sum() / anchor_total
            if smoothing > 0:
                # Column 0 is the transform's pinned logit: it never changes.
                membrane = smoothing * ((change[1:] - change[:-1]).pow(2).sum()
                                        + (own[:, 1:] - own[:, :-1]).pow(2).sum()) / n
                part = part + membrane
            part.backward()
            regulariser += float(part.detach())
            del gaps, change, own, part
        if step % check_every == 0 or step == steps:
            entry = residual_stats(torch.cat(errors))
            entry.update({'step': step, 'regulariser': regulariser})
            history.append(entry)
            log(f'direct write step {step}/{steps}: pin misfit mean {entry["mean"]:.4f}, median '
                f'{entry["median"]:.4f}, p95 {entry["p95"]:.4f}, max {entry["max"]:.3f} voxels; '
                f'anchor term {entry["regulariser"]:.4g}')
        if step == steps:
            break
        logits.grad[..., 0] = 0.0
        optimiser.step()
        with torch.no_grad():
            logits[..., 0] = stored_zero
    logits.grad = None
    final_errors = torch.cat(errors)
    gap_below = torch.cat(gaps_below)
    with torch.no_grad():
        final_gaps = strip_gaps(make_gap_expander())
    limits = direct_write_limits(gap_expander, theta, z, sheet, final_errors, gap_below)
    return {'history': history, 'barriers': barrier_history, 'seconds': time.perf_counter() - started,
            'peak_cuda_allocated_gib': (torch.cuda.max_memory_allocated() / 2**30
                                        if device.type == 'cuda' else None),
            'limits': limits,
            'unpinned_gap_change': residual_stats(final_gaps - start_gaps, mask=~footprint),
            'min_gap': float(final_gaps.min())}
