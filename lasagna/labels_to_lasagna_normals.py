"""Pipeline: binary label TIFF → binary zarr → vc_gen_normalgrids →
vc_ngrids --fit-normals → Python lasagna zarr assembly → fit.py.

The lasagna-format zarr is a flat Zarr array (C, Z, Y, X) uint8 with channels
[cos, grad_mag, nx, ny, pred_dt] (+ normal_valid with --export-normal-valid) and preprocess_params
metadata (normal_valid always last, so manifests written for the older layout keep their indices),
ready to be consumed by fit_data.load_3d().

Usage
-----
  python labels_to_lasagna_normals.py \
      --input labels.tif \
      --work-dir ./work \
      --output normals_lasagna.zarr \
      --step 4 \
      --density 128
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import uuid
from pathlib import Path

import numpy as np
from vc_reader import images
from vc_reader.reader import ZarrWriter, create_group, open_group
from scipy.ndimage import distance_transform_edt


TAG = "[labels_to_lasagna_normals]"


def _run(cmd: list[str], label: str) -> None:
    """Run a subprocess, printing its label and streaming output."""
    print(f"{TAG} running: {label}", flush=True)
    print(f"{TAG}   cmd: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"{label} failed with rc={proc.returncode}")


def _write_binary_zarr(vol: np.ndarray, out_path: Path, chunk_size: int) -> None:
    """Write binary uint8 volume as zarr group with dataset '0'."""
    root = create_group(out_path, overwrite=True)
    ds = root.create_array("0", shape=vol.shape, chunks=(chunk_size, chunk_size, chunk_size), dtype=np.uint8)
    ds[:] = vol
    print(f"{TAG} binary zarr written: {out_path}  shape={vol.shape}", flush=True)


def _downsample_any(vol: np.ndarray, step: int) -> np.ndarray:
    """Downsample a 3D binary volume by *step* using max-pooling.

    Pads each axis to be divisible by *step*, then reshapes and takes max
    along the pooling dimensions.
    """
    if step == 1:
        return vol
    z, y, x = vol.shape
    pz = -z % step
    py = -y % step
    px = -x % step
    if pz or py or px:
        vol = np.pad(vol, ((0, pz), (0, py), (0, px)))
    z2, y2, x2 = vol.shape
    return (
        vol.reshape(z2 // step, step, y2 // step, step, x2 // step, step)
        .max(axis=(1, 3, 5))
    )


def _downsample_mean(vol: np.ndarray, step: int) -> np.ndarray:
    """Downsample a 3D float volume by *step* using mean-pooling."""
    if step == 1:
        return vol
    z, y, x = vol.shape
    pz = -z % step
    py = -y % step
    px = -x % step
    if pz or py or px:
        vol = np.pad(vol, ((0, pz), (0, py), (0, px)))
    z2, y2, x2 = vol.shape
    return (
        vol.reshape(z2 // step, step, y2 // step, step, x2 // step, step)
        .mean(axis=(1, 3, 5))
    )


def _compute_pred_dt(binary: np.ndarray, step: int) -> np.ndarray:
    """Compute distance-transform of inverted binary mask at full res, downscale, encode uint8.

    DT = distance from each voxel to the nearest foreground (label=1) surface.
    0 on the surface, increasing away from it.
    Stored as raw distance in voxels, clamped to 255 (matching preprocess_cos_omezarr.py).
    """
    print(f"{TAG} computing distance transform at full res {binary.shape}...", flush=True)
    dt = distance_transform_edt(~binary.astype(bool)).astype(np.float32)
    dt_max = float(dt.max())
    print(f"{TAG} DT max = {dt_max:.1f} voxels", flush=True)

    # Downscale to step resolution via mean-pooling
    dt_ds = _downsample_mean(dt, step).astype(np.float32)

    # Encode: raw distance clamped to 255 (same as preprocess_cos_omezarr.py)
    dt_u8 = np.clip(dt_ds, 0, 255).astype(np.uint8)

    print(f"{TAG} pred_dt downsampled shape={dt_u8.shape}  "
          f"max_dist={float(dt_ds.max()):.1f}", flush=True)
    return dt_u8


def _hemisphere_encode(
    nx_vol: np.ndarray, ny_vol: np.ndarray, nz_vol: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray]:
    """vc_ngrids uint8 (nx, ny, nz) -> stored uint8 (nx, ny) with nz >= 0, plus normal validity.

    vc_ngrids writes (128, 128, 128) where it has no normal. Once z is dropped
    that stores as (128, 128), the same pair as a valid normal along z, so
    validity is taken here, while all three components are still available,
    and written as its own channel. Valid normals keep their exact encoding.

    Returns (nx_u8, ny_u8, n_flipped, valid) with valid a bool array.
    """
    missing = (nx_vol == 128) & (ny_vol == 128) & (nz_vol == 128)
    nx_f = (nx_vol.astype(np.float32) - 128.0) / 127.0
    ny_f = (ny_vol.astype(np.float32) - 128.0) / 127.0
    nz_f = (nz_vol.astype(np.float32) - 128.0) / 127.0
    flip = np.where(nz_f < 0, np.float32(-1.0), np.float32(1.0))
    nx_f *= flip
    ny_f *= flip
    nx_u8 = np.clip(np.round(nx_f * 127.0 + 128.0), 0, 255).astype(np.uint8)
    ny_u8 = np.clip(np.round(ny_f * 127.0 + 128.0), 0, 255).astype(np.uint8)
    return nx_u8, ny_u8, int((flip < 0).sum()), ~missing


_JOURNAL_TOOL = "labels_to_lasagna_normals"


def _journal_path(output: Path) -> Path:
    return output.with_name(output.name + ".replace-journal.json")


def _read_journal(output: Path) -> dict | None:
    """The converter's record of a replacement in progress, or None.

    Only directories named in this journal are the converter's own. Any other sibling, including a
    user's own `<output>.previous` or `<output>.partial`, is never read, moved or deleted. A journal
    file this converter did not write stops the run before anything is touched.
    """
    journal = _journal_path(output)
    if not journal.exists():
        return None
    pattern = re.escape(output.name) + r"\.(partial|previous)-[0-9a-f]{32}"
    try:
        d = json.loads(journal.read_text(encoding="utf-8"))
        ok = (isinstance(d, dict) and d.get("tool") == _JOURNAL_TOOL and d.get("state") in ("writing", "swapping")
              and isinstance(d.get("partial"), str) and re.fullmatch(pattern, d["partial"]) is not None
              and isinstance(d.get("previous"), str) and re.fullmatch(pattern, d["previous"]) is not None)
    except (OSError, ValueError):
        ok = False
    if not ok:
        raise RuntimeError(f"{journal} exists but was not written by {_JOURNAL_TOOL}; nothing was changed. "
                           "Move it away and run again.")
    return d


def _write_journal(output: Path, d: dict) -> None:
    journal = _journal_path(output)
    tmp = journal.with_name(f".{journal.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}")
    tmp.write_text(json.dumps(d) + "\n", encoding="utf-8")
    os.replace(tmp, journal)


def _restore_interrupted_output(output: Path) -> None:
    """Finish or undo a replacement that a previous run of this converter did not complete.

    main() calls this before any preprocessing, so even a retry that fails while reading its input
    leaves the last complete volume at the path saved manifests use. It acts only on the staging and
    backup directories named in the converter's journal (see _read_journal).
    """
    d = _read_journal(output)
    if d is None:
        return
    partial, previous = output.with_name(d["partial"]), output.with_name(d["previous"])
    if d["state"] == "swapping" and previous.exists():
        if output.exists():
            shutil.rmtree(previous)          # the swap finished; only the cleanup was missed
        else:
            previous.rename(output)          # stopped between the renames: put the old volume back
    if partial.exists():
        shutil.rmtree(partial)               # never complete, or already superseded by the restore above
    _journal_path(output).unlink()


def _replace_when_complete(output: Path, write) -> None:
    """Run `write` into a staging directory and move the result to `output` only once it has returned,
    i.e. once both the channel data and preprocess_params (the layout the loaders check) are on disk.

    A run that fails or is interrupted leaves an existing `output` exactly as it was, so a saved
    manifest keeps reading the previous, consistent volume instead of a half-written one whose slot 4
    may hold a different channel. The staging (<output>.partial-<id>) and backup (<output>.previous-<id>)
    directories get fresh names and are recorded in <output>.replace-journal.json before they exist, so
    the converter only ever removes directories it created. The one moment `output` is absent is
    between the two renames below; the complete old volume is then at the journal's backup path, and
    the next run (whether it succeeds or fails) first moves it back to `output`.
    """
    _restore_interrupted_output(output)
    output.parent.mkdir(parents=True, exist_ok=True)   # a first conversion may name a new directory
    tag = uuid.uuid4().hex
    d = {"tool": _JOURNAL_TOOL, "state": "writing",
         "partial": f"{output.name}.partial-{tag}", "previous": f"{output.name}.previous-{tag}"}
    partial, previous = output.with_name(d["partial"]), output.with_name(d["previous"])
    _write_journal(output, d)
    try:
        write(partial)
    except BaseException:
        if partial.exists():
            shutil.rmtree(partial)
        _journal_path(output).unlink()
        raise
    _write_journal(output, dict(d, state="swapping"))
    if output.exists():
        output.rename(previous)
    partial.rename(output)
    if previous.exists():
        shutil.rmtree(previous)
    _journal_path(output).unlink()


def _channel_stack(cos_ch, grad_mag_ch, nx_ch, ny_ch, pred_dt_ch, nvalid_ch):
    """Channel arrays and names in file order. normal_valid (only with --export-normal-valid) is always
    LAST: existing manifests list [cos, grad_mag, nx, ny(, pred_dt)], and those indices must keep
    meaning the same thing."""
    channels = [cos_ch, grad_mag_ch, nx_ch, ny_ch]
    channel_names = ["cos", "grad_mag", "nx", "ny"]
    if pred_dt_ch is not None:
        channels.append(pred_dt_ch)
        channel_names.append("pred_dt")
    if nvalid_ch is not None:
        channels.append(nvalid_ch)
        channel_names.append("normal_valid")
    return channels, channel_names


def _write_lasagna_zarr(
    ngrids_zarr: Path,
    binary: np.ndarray,
    output: Path,
    step: int,
    density: int,
    chunk_size: int,
    pred_dt_u8: np.ndarray | None = None,
    export_normal_valid: bool = False,
) -> None:
    """Read ngrids x/0, y/0, z/0 + binary pred + ignore mask → write flat lasagna Zarr array."""
    # Read normals from ngrids output (raw, NOT hemisphere-encoded)
    ng = open_group(ngrids_zarr)
    nx_vol = np.array(ng["x/0"])  # (Z_ds, Y_ds, X_ds) uint8
    ny_vol = np.array(ng["y/0"])
    nz_vol = np.array(ng["z/0"])

    # Apply +z hemisphere encoding: flip (nx, ny) where nz < 0
    # vc_ngrids stores raw aligned normals; the optimizer expects hemisphere-encoded
    # (nx, ny) with nz = sqrt(1 - nx² - ny²) >= 0.
    nx_vol, ny_vol, n_flipped, nvalid = _hemisphere_encode(nx_vol, ny_vol, nz_vol)
    print(f"{TAG} hemisphere encoding: flipped {n_flipped}/{nx_vol.size} normals "
          f"({100.0*n_flipped/max(1,nx_vol.size):.1f}%); "
          f"{int((~nvalid).sum())} voxels without a normal", flush=True)

    # Downsample binary prediction to step resolution
    pred_ds = _downsample_any(binary, step)

    # Ensure shapes match (ngrids may be full-volume sized)
    dz, dy, dx = pred_ds.shape
    nx_vol = nx_vol[:dz, :dy, :dx]
    ny_vol = ny_vol[:dz, :dy, :dx]
    nvalid = nvalid[:dz, :dy, :dx]

    mask = pred_ds > 0

    # Build channels
    # cos: 255 where prediction, 0 elsewhere
    cos_ch = np.where(mask, np.uint8(255), np.uint8(0))
    # grad_mag: density everywhere — ignore label only affects loss, not mesh validity
    grad_mag_ch = np.full_like(cos_ch, density, dtype=np.uint8)

    nx_ch = nx_vol.astype(np.uint8)
    ny_ch = ny_vol.astype(np.uint8)

    # normal_valid (opt-in): 255 where vc_ngrids produced a normal, 0 where it did not. Only the
    # direction loss reads it (--normal-mask-zero 1); density above stays positive. It has to be
    # captured here, while nz is still known: (nx, ny) alone cannot tell a missing normal from one along z.
    nvalid_ch = np.where(nvalid, np.uint8(255), np.uint8(0)) if export_normal_valid else None

    channels, channel_names = _channel_stack(cos_ch, grad_mag_ch, nx_ch, ny_ch,
                                             None if pred_dt_u8 is None else pred_dt_u8[:dz, :dy, :dx],
                                             nvalid_ch)

    out_vol = np.stack(channels, axis=0)  # (C, Z, Y, X)

    def write(path: Path) -> None:
        arr = ZarrWriter.create(path, shape=out_vol.shape, chunks=(1, chunk_size, chunk_size, chunk_size),
                                dtype=np.uint8, overwrite=True)
        arr[:] = out_vol
        arr.attrs["preprocess_params"] = {
            "scaledown": step,
            "channels": channel_names,
            "grad_mag_encode_scale": float(density),
        }

    _replace_when_complete(Path(output), write)
    print(
        f"{TAG} lasagna zarr written: {output}  shape={out_vol.shape}  "
        f"pred voxels={int(mask.sum())}",
        flush=True,
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Label TIFF → binary zarr → vc normal grids → lasagna normals zarr",
    )
    p.add_argument("--input", required=True,
                    help="Multi-layer label TIFF (ZYX): 0=bg, 1=pred, 2=ignore")
    p.add_argument("--work-dir", required=True,
                    help="Working directory for intermediate files")
    p.add_argument("--output", required=True,
                    help="Output lasagna-format normals zarr (C,Z,Y,X)")
    p.add_argument("--step", type=int, default=4,
                    help="Sample step for vc_ngrids (also becomes scaledown in lasagna zarr, default: 4)")
    p.add_argument("--density", type=int, default=128,
                    help="grad_mag channel value where prediction is active (default: 128)")
    p.add_argument("--sparse-volume", type=int, default=1,
                    help="vc_gen_normalgrids --sparse-volume (default: 1)")
    p.add_argument("--chunk-size", type=int, default=64,
                    help="Zarr chunk size per axis")
    p.add_argument("--skip-gen-normalgrids", action="store_true",
                    help="Skip vc_gen_normalgrids (reuse existing grids in work-dir)")
    p.add_argument("--skip-fit-normals", action="store_true",
                    help="Skip vc_ngrids --fit-normals (reuse existing ngrids zarr)")
    p.add_argument("--no-pred-dt", action="store_true",
                    help="Skip computing pred_dt channel (distance transform)")
    p.add_argument("--export-normal-valid", action="store_true",
                    help="Append a normal_valid channel (255 = vc_ngrids produced a normal) for fit.py "
                         "--normal-mask-zero 1, which then keeps valid normals along z")
    args = p.parse_args(argv)

    input_path = Path(args.input)
    work_dir = Path(args.work_dir)
    output_path = Path(args.output)
    _restore_interrupted_output(output_path)   # before anything that can fail
    work_dir.mkdir(parents=True, exist_ok=True)

    binary_zarr_path = work_dir / "binary.zarr"
    grids_path = work_dir / "normalgrids"
    ngrids_zarr_path = work_dir / "ngrids_normals.zarr"

    # -- Step 1: Read TIFF, write binary zarr --------------------------------
    print(f"{TAG} step 1: reading {input_path}", flush=True)
    vol = images.read(str(input_path))
    if vol.ndim == 2:
        vol = vol[np.newaxis]
    assert vol.ndim == 3, f"expected 3D volume, got shape {vol.shape}"

    n_bg = int((vol == 0).sum())
    n_fg = int((vol == 1).sum())
    n_ign = int((vol == 2).sum())
    print(f"{TAG} volume shape={vol.shape}  bg={n_bg}  pred={n_fg}  ignore={n_ign}", flush=True)

    binary = (vol == 1).astype(np.uint8)

    if not args.skip_gen_normalgrids:
        _write_binary_zarr(binary, binary_zarr_path, args.chunk_size)

    # -- Step 2: vc_gen_normalgrids ------------------------------------------
    if not args.skip_gen_normalgrids:
        grids_path.mkdir(parents=True, exist_ok=True)
        cmd = [
            "vc_gen_normalgrids",
            "-i", str(binary_zarr_path),
            "-o", str(grids_path),
        ]
        if args.sparse_volume > 1:
            cmd += ["--sparse-volume", str(args.sparse_volume)]
        _run(cmd, "vc_gen_normalgrids")
    else:
        print(f"{TAG} step 2: skipping vc_gen_normalgrids (--skip-gen-normalgrids)", flush=True)

    # -- Step 3: vc_ngrids --fit-normals -------------------------------------
    if not args.skip_fit_normals:
        if ngrids_zarr_path.exists():
            shutil.rmtree(ngrids_zarr_path)
        cmd = [
            "vc_ngrids",
            "-i", str(grids_path),
            "--fit-normals",
            "--output-zarr", str(ngrids_zarr_path),
            "--step", str(args.step),
        ]
        _run(cmd, "vc_ngrids --fit-normals")
    else:
        print(f"{TAG} step 3: skipping vc_ngrids --fit-normals (--skip-fit-normals)", flush=True)

    # -- Step 4: Compute pred_dt (distance transform) ------------------------
    if not args.no_pred_dt:
        pred_dt_u8 = _compute_pred_dt(binary, args.step)
    else:
        pred_dt_u8 = None
        print(f"{TAG} step 4: skipping pred_dt (--no-pred-dt)", flush=True)

    # -- Step 5: Assemble lasagna zarr from ngrids + binary ------------------
    _write_lasagna_zarr(
        ngrids_zarr_path, binary, output_path,
        args.step, args.density, args.chunk_size,
        pred_dt_u8=pred_dt_u8,
        export_normal_valid=args.export_normal_valid,
    )

    print(f"{TAG} pipeline complete: {output_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
