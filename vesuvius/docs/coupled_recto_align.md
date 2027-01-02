# Coupled CT recto alignment (`vesuvius.coupled_recto_align`)

`vesuvius.coupled_recto_align` aligns an existing `.tifxyz` surface grid along
its oriented normals using CT intensity alone (no ink labels, no retraining, CPU
only), and verifies signed XYZ displacements against independently computed
oriented normals before voxelization or ink inference.

## Method and guarantees

1. **Normal-slab extraction (`±12` voxels at `0.5` voxel spacing).** Oriented
   normals `dP/dcol × dP/drow` are computed without differentiating across
   holes or grid borders. Vertices without full `±12`-voxel support in the CT
   volume are frozen byte-for-byte.
2. **Coupled three-sheet DP tracking & uniform per-component bounding crops.** A
   3D structure-tensor coherent slope field and coupled 2D dynamic programming
   track the target sheet core together with its lower and upper neighboring
   sheets (`z_lower_v5`, `z_core_v5`, `z_upper_v5`). In production mode,
   **every** connected valid component — whether a single padded island or
   multiple disconnected islands — is solved independently on its tight
   bounding crop (padded to `8×8` only when smaller than 8 pixels) for **both**
   core tracking and CT half-thickness recto offset estimation. Canvas padding
   and unrelated disconnected fragments (including when another island appears
   or disappears from the validity mask) therefore cannot shift `z_core_v5` or
   `z_recto_v5`.
3. **Exact L2 monotone separation (`enforce_monotone_separation`).** Adjacent
   sheets are projected onto `gap >= d_min_vox` both on the coarse grid and
   after cubic interpolation back to the vertex grid (`dense_violations == 0`
   in production mode).
4. **Honest boundary vs. sheet separation diagnostics.** When an adjacent sheet
   lies outside the `±12`-voxel slab, `alignment.json` flags
   `edge_limited: true` (plus `lower_boundary_limited` /
   `upper_boundary_limited`), records both `lower_clearance_vox` and
   `upper_clearance_vox`, and reports `measured_sheet_separation_vox` using
   **only** the observed neighbor(s) rather than the slab edge. For each
   connected component, the exported surface applies a single scalar
   CT-estimated half-thickness recto offset (bounded to `[1.2, 3.2]` voxels,
   recorded per component in `component_recto_offsets_vox` and summarized in
   `recto_export_offset_vox`) on top of `z_core_v5`.
5. **Atomic no-replace export and signed-normal verification (`--verify` /
   `--verify-only`).** Output `.tifxyz` directories are staged in a hidden
   sibling directory, verified by readback, and renamed atomically without
   overwriting existing paths. Verification independently recomputes oriented
   normals on the reference grid and checks
   `max ||(aligned - reference) - z_recto_v5 * n|| <= atol_vox`, explicitly
   rejecting reversed-normal outputs or mutated frozen vertices.

> **Scope & stitching note:** Geometric ordering and CT separation checks
> prevent adjacent sheet crossings within the slab, but do not by themselves
> establish physical winding identity across a scroll. Within any connected
> component, the exported recto face applies a component-wide scalar
> half-thickness offset; when stitching separately aligned overlapping crops of
> the same surface, compare **both** `z_core_v5` and `z_recto_v5` on shared
> vertices before blending across a seam. Always inspect cross-sections before
> trusting a surface as winding ground truth.

## Usage

Requires `numpy`, `scipy`, `opencv-python-headless`, and `tifffile` (included in
`vesuvius[all]` / `vesuvius[models]`), plus `vc_reader` or `zarr` for OME-Zarr
inputs.

```bash
# Align a tifxyz patch against a local or remote OME-Zarr volume and verify signed displacements
vesuvius.coupled_recto_align \
  --tifxyz reference_patch/ \
  --zarr path/or/url/volume.zarr \
  --level 2 \
  --vox-um 9.596 \
  --out aligned_patch/ \
  --verify

# Independently verify an existing aligned tifxyz output (rejects reversed normals)
vesuvius.coupled_recto_align \
  --verify-only \
  --reference reference_patch/ \
  --aligned aligned_patch/ \
  --no-flip-normals
```

For Zarr v3 or `.vcd3d.zarr` volumes (for example public `PHerc0841` level-2
volumes), pass `--vc-reader --anonymous`. When a slab contains two competing
sheet peaks at similar depth, supply a **patch-specific** CT-based `--seed-vox`
anchor (never an ink prediction, and never assumed reusable across unrelated
sub-crops of a scroll — for instance `--seed-vox -5.5` in the `PHerc0841 w00`
check below applies only to that patch).

## Reproducible multi-scroll checks (CPU)

| Scroll & patch (level-2 CT) | Vertices | Naive per-column argmax cliffs (`>=2.2 vox`) | Coupled DP cliffs | `edge_limited` | `measured_sheet_separation_vox` | `dense_violations` | Runtime (CPU) |
|---|---:|---:|---:|---|---:|---:|---:|
| `PHerc0139` `w027` `start.tifxyz` (`9.596 µm/vox`, 78 keV) | 3,200 | 2,810 (`std 3.98 vox`) | **0** (`std 0.20 vox`) | `false` (both neighbors observed) | `7.46 vox` (`d_min 4.93`) | **0** | `103 ms` |
| `PHerc0139` `w027` `fit.tifxyz` (`9.596 µm/vox`, 78 keV) | 3,200 | 2,511 (`std 5.47 vox`) | **0** (`std 0.75 vox`) | `true` (lower edge; upper observed) | `8.09 vox` (`d_min 4.93`) | **0** | `114 ms` |
| `PHerc0841` `w00` patch (`9.612 µm/vox`, 77 keV, `--flip-normals --seed-vox -5.5`) | 9,216 | — | **0** | `true` (lower edge `6.10`; upper `8.89`) | `8.89 vox` (`d_min 6.09`) | **0** | `< 200 ms` |

On all three cases, `verify_aligned_surface` passes with `max_signed_vector_error_vox < 1e-4` under the matching normal orientation and rejects the opposite orientation (`4.4–7.5` voxel vector mismatch).

## Tests

```bash
python -m pytest vesuvius/tests/test_coupled_recto_align.py
```

The test suite runs on both Zarr v2 (`2.18.7`) and Zarr v3 (`3.2.1`) without
network access or GPU dependencies, covering L2 isotonic projection, drift with
missing cores, independent solving of disconnected pieces, boundary-limited
diagnostics, atomic staging failure cleanup, URL redaction, and signed-normal
orientation rejection.
