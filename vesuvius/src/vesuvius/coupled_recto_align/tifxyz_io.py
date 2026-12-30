"""Read tifxyz grids, extract normal CT slabs, export atomically, and verify signed displacements."""
from __future__ import annotations

import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
from scipy.ndimage import map_coordinates

from .solver import normal_axis


def _require_tifffile():
    try:
        import tifffile
    except ImportError as exc:
        raise RuntimeError("vesuvius.coupled_recto_align requires tifffile") from exc
    return tifffile


@dataclass(frozen=True)
class Surface:
    root: Path
    points: np.ndarray
    valid: np.ndarray
    metadata: bytes


def safe_location(location: str | Path) -> str:
    """Redact remote path/query/userinfo/fragment so credentials are never echoed in logs or reports."""
    text = str(location)
    try:
        parsed = urlsplit(text)
        if parsed.scheme.lower() in ("http", "https", "s3") or "://" in text:
            host = parsed.hostname or "remote"
            return f"{parsed.scheme.lower()}://{host}/[redacted]"
    except ValueError:
        return "remote://[redacted]"
    return text


def _mask(path: Path, shape: tuple[int, int]) -> np.ndarray:
    tifffile = _require_tifffile()
    h, w = shape
    with tifffile.TiffFile(path) as tif:
        channel = tif.asarray()
        if channel.ndim == 3 and tif.pages[0].samplesperpixel > 1:
            channel = channel[0] if tif.pages[0].planarconfig == 2 else channel[..., 0]
    if channel.ndim != 2 or channel.shape[0] % h or channel.shape[1] % w:
        raise ValueError("mask.tif must have integer scale factors on both axes")
    return (channel >= 255).reshape(h, channel.shape[0] // h, w, -1).all(axis=(1, 3))


def read_tifxyz(path: str | Path) -> Surface:
    tifffile = _require_tifffile()
    root = Path(path).resolve(strict=True)
    metadata = (root / "meta.json").read_bytes()
    meta = json.loads(metadata)
    scale = np.asarray(meta.get("scale", []), dtype=float)
    if (
        meta.get("format") != "tifxyz"
        or scale.shape != (2,)
        or not np.isfinite(scale).all()
        or np.any(scale <= 0)
    ):
        raise ValueError("Expected tifxyz metadata and a positive [sx, sy] scale")
    coordinates = [tifffile.imread(root / f"{axis}.tif") for axis in "xyz"]
    if any(v.ndim != 2 or v.dtype.kind not in "iuf" for v in coordinates):
        raise ValueError("Expected single-channel coordinate TIFFs")
    shapes = {v.shape for v in coordinates}
    if len(shapes) != 1:
        raise ValueError("Coordinate TIFFs x.tif, y.tif, z.tif must have identical shapes")
    points = np.stack(coordinates, axis=-1).astype(np.float64, copy=False)
    valid = np.isfinite(points).all(axis=-1) & (points[..., 2] > 0)
    if (root / "mask.tif").is_file():
        valid &= _mask(root / "mask.tif", valid.shape)
    if not valid.any():
        raise ValueError("No valid surface vertices")
    return Surface(root, points, valid, metadata)


def surface_normals(surface: Surface, flip: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Oriented dP/dcolumn cross dP/drow. Never differentiate across a hole."""
    p = np.where(surface.valid[..., None], surface.points, 0.0)

    def tangent(axis: int) -> np.ndarray:
        before, after = np.roll(p, 1, axis), np.roll(p, -1, axis)
        left = np.roll(surface.valid, 1, axis)
        right = np.roll(surface.valid, -1, axis)
        np.swapaxes(left, 0, axis)[0] = False
        np.swapaxes(right, 0, axis)[-1] = False
        return np.where(right[..., None], after, p) - np.where(left[..., None], before, p)

    n = np.cross(tangent(1), tangent(0))
    length = np.linalg.norm(n, axis=-1)
    supported = surface.valid & np.isfinite(length) & (length > 1e-10)
    n[~supported] = 0.0
    n[supported] /= length[supported, None]
    return (-n if flip else n), supported


def _is_remote(source: str) -> bool:
    return source.startswith(("s3://", "http://", "https://"))


def open_volume(source: str | Path, *, level: int = 0, anonymous: bool = False, vc_reader: bool = False):
    """Open a ZYX CT volume read-only. Coordinates must already match the selected level."""
    source = str(source)
    if level < 0:
        raise ValueError("Level must be nonnegative")
    location = Path(source)
    remote = _is_remote(source)
    native = vc_reader or source.rstrip("/").endswith(".vcd3d.zarr")
    if not native and not remote and (location / "zarr.json").is_file():
        # Zarr v2 cannot read zarr.json stores natively; route them to vc_reader.
        try:
            import zarr as _zarr

            zarr_major = int(str(getattr(_zarr, "__version__", "2")).split(".")[0])
        except Exception:
            zarr_major = 2
        if zarr_major < 3:
            native = True

    if native:
        try:
            from vc_reader.reader import ZarrReader
        except ImportError as exc:
            raise RuntimeError("Install vc_reader from Villa for Zarr v3 or VCD3D volumes") from exc
        standalone = (
            not remote
            and (location / "zarr.json").is_file()
            and json.loads((location / "zarr.json").read_text(encoding="utf-8")).get("node_type") == "array"
        )
        if standalone and level:
            raise ValueError("A standalone array has no other levels")
        volume = ZarrReader.open(
            source,
            level=None if standalone else level,
            auth=None if anonymous else "auto",
            cache_writes=False,
            threads=2,
            connections=4,
            memory_cache=64 << 20,
        )
        if volume.ndim != 3 or np.dtype(volume.dtype).kind not in "iuf":
            volume.close()
            raise ValueError("Expected a numeric ZYX volume")
        return volume

    if source.endswith(".npy") and not remote:
        if level or anonymous:
            raise ValueError("NPY input has no pyramid or anonymous access mode")
        array = np.load(source, mmap_mode="r", allow_pickle=False)
    else:
        import zarr

        store = source
        if source.startswith("s3://"):
            try:
                import s3fs
            except ImportError as exc:
                raise RuntimeError("Install s3fs or use --vc-reader for S3 input") from exc
            fs = s3fs.S3FileSystem(anon=anonymous)
            fsspec_store = getattr(getattr(zarr, "storage", None), "FsspecStore", None)
            if fsspec_store is not None:
                store = fsspec_store(fs=fs, path=source.removeprefix("s3://"), read_only=True)
            else:
                store = fs.get_mapper(source, check=False)
        elif source.startswith(("http://", "https://")):
            try:
                import fsspec
            except ImportError as exc:
                raise RuntimeError("Install fsspec or use --vc-reader for HTTP Zarr input") from exc
            fsspec_store = getattr(getattr(zarr, "storage", None), "FsspecStore", None)
            if fsspec_store is not None:
                store = fsspec_store.from_url(source, read_only=True)
            else:
                store = fsspec.get_mapper(source)
        elif anonymous:
            raise ValueError("Anonymous mode is for S3 only")

        data = zarr.open(store, mode="r")
        if isinstance(data, zarr.Array):
            if level:
                raise ValueError("A standalone array has no other levels")
            array = data
        else:
            scales = data.attrs.get("multiscales")
            key = str(level)
            if scales:
                if len(scales) != 1:
                    raise ValueError("Select one multiscale image group")
                multiscale = scales[0]
                axes = [a if isinstance(a, str) else a["name"] for a in multiscale.get("axes", [])]
                if axes and axes != ["z", "y", "x"]:
                    raise ValueError("Expected ZYX spatial axes only")
                datasets = multiscale["datasets"]
                if level >= len(datasets):
                    raise ValueError("Requested resolution level is absent")
                key = datasets[level]["path"]
            array = data[key]

    if array.ndim != 3 or np.dtype(array.dtype).kind not in "iuf":
        raise ValueError("Expected a numeric ZYX volume")
    return array


def sample_slab(
    volume,
    surface: Surface,
    normals: np.ndarray,
    supported: np.ndarray,
    *,
    window: tuple[float, float] | list[float] | None = None,
    block: int = 96,
) -> tuple[np.ndarray, np.ndarray]:
    """Trilinear sampling in bounded boxes. Freeze vertices without full slab support."""
    if block < 1:
        raise ValueError("Block size must be positive")
    if window is not None:
        low, high = map(float, window)
        if not (np.isfinite(low) and np.isfinite(high) and low < high):
            raise ValueError("Window must have two increasing finite bounds")
    pos = surface.points[..., ::-1]
    normal = normals[..., ::-1]
    extent = 12.0 * np.abs(normal)
    valid = supported & (pos >= extent).all(-1) & (pos + extent <= np.array(volume.shape) - 1).all(-1)
    if not valid.any():
        raise ValueError("No vertex has a valid normal with full volume support")
    offsets = normal_axis()
    slab = np.zeros((len(offsets), *valid.shape), dtype=np.float32)

    def extract(rows: np.ndarray, cols: np.ndarray):
        if not len(rows):
            return
        centers = pos[rows, cols]
        steps = normal[rows, cols]
        bounds = extent[rows, cols]
        lo = np.floor((centers - bounds).min(0)).astype(int)
        hi = np.ceil((centers + bounds).max(0)).astype(int) + 1
        if len(rows) > 1 and np.prod(hi - lo, dtype=float) > 4_000_000:
            mid = len(rows) // 2
            extract(rows[:mid], cols[:mid])
            extract(rows[mid:], cols[mid:])
            return
        crop = np.asarray(volume[tuple(slice(a, b) for a, b in zip(lo, hi))], dtype=np.float32)
        coords = (centers - lo)[None] + offsets[:, None, None] * steps[None]
        values = map_coordinates(crop, coords.transpose(2, 0, 1), order=1, mode="nearest", prefilter=False)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite CT intensities on a sampled column")
        if window is not None:
            values = np.clip((values - low) * (255.0 / (high - low)), 0, 255)
        elif values.min() < -1e-5 or values.max() > 255.0001:
            raise ValueError("Use --window LOW HIGH to map this CT range into [0,255]")
        slab[:, rows, cols] = values

    for r in range(0, valid.shape[0], block):
        for c in range(0, valid.shape[1], block):
            rows, cols = np.nonzero(valid[r:r + block, c:c + block])
            extract(rows + r, cols + c)
    return slab, valid


def write_tifxyz(
    surface: Surface,
    out: str | Path,
    normals: np.ndarray,
    offset: np.ndarray,
    supported: np.ndarray,
    *,
    extra_files: dict[str, bytes] | None = None,
    extra_npz: dict[str, np.ndarray] | None = None,
) -> Surface:
    """Apply a signed normal displacement and publish atomically without overwriting existing targets."""
    tifffile = _require_tifffile()
    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError("Output directory already exists; choose a new path")
    if out == surface.root or surface.root in out.parents:
        raise ValueError("Output must be separate from input")
    if offset.shape != surface.valid.shape or normals.shape != surface.points.shape:
        raise ValueError("Incompatible displacement field")

    selected = surface.valid & supported
    points = surface.points.copy()
    points[selected] += normals[selected] * offset[selected, None]
    if not np.isfinite(points[selected]).all() or np.any(points[selected, 2] <= 0):
        raise ValueError("Displacement would invalidate a vertex")

    out.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{out.name}.staging-", dir=str(out.parent)))
    try:
        for i, axis in enumerate("xyz"):
            tifffile.imwrite(staging / f"{axis}.tif", points[..., i], photometric="minisblack", metadata=None)
        for extra in surface.root.iterdir():
            if (
                extra.name.startswith(".")
                or extra.name in {"x.tif", "y.tif", "z.tif"}
                or extra.suffix.lower() not in {".tif", ".tiff"}
            ):
                continue
            if not extra.is_file() or extra.is_symlink():
                raise ValueError("Auxiliary channels must be ordinary files")
            shutil.copyfile(extra, staging / extra.name)
        if extra_npz is not None:
            np.savez_compressed(staging / "alignment.npz", **extra_npz)
        if extra_files is not None:
            for name, payload in extra_files.items():
                (staging / name).write_bytes(payload)
        (staging / "meta.json").write_bytes(surface.metadata)

        saved_staged = read_tifxyz(staging)
        if (
            saved_staged.metadata != surface.metadata
            or not np.array_equal(saved_staged.valid, surface.valid)
            or not np.array_equal(saved_staged.points, points, equal_nan=True)
        ):
            raise IOError("Reopened staged surface does not match expected geometry")

        if out.exists():
            raise FileExistsError("Output directory appeared concurrently; preserving existing target")
        staging.rename(out)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    return read_tifxyz(out)


def verify_aligned_surface(
    reference_dir: str | Path,
    aligned_dir: str | Path,
    *,
    flip_normals: bool | None = None,
    atol_vox: float = 1e-3,
) -> dict:
    """Verify signed XYZ displacements against independently oriented normals and separation constraints.

    Rejects reversed-normal outputs, mutated frozen/invalid vertices, metadata or
    mask drift, and unresolved separation violations.
    """
    ref = read_tifxyz(reference_dir)
    out = read_tifxyz(aligned_dir)
    aligned_root = Path(aligned_dir).resolve(strict=True)
    diag_npz_path = aligned_root / "alignment.npz"
    diag_json_path = aligned_root / "alignment.json"
    if not diag_npz_path.is_file() or not diag_json_path.is_file():
        raise ValueError("Aligned directory must contain alignment.npz and alignment.json (--save-diagnostics)")

    if ref.points.shape != out.points.shape:
        raise ValueError("Surface grid shape changed between reference and aligned tifxyz")
    if ref.metadata != out.metadata:
        raise ValueError("Surface meta.json (including scale/UUID) changed between reference and aligned tifxyz")
    if not np.array_equal(ref.valid, out.valid):
        raise ValueError("Surface validity mask changed between reference and aligned tifxyz")

    report = json.loads(diag_json_path.read_text(encoding="utf-8"))
    flip = bool(report.get("flip_normals", False)) if flip_normals is None else bool(flip_normals)
    normals, geo_supported = surface_normals(ref, flip=flip)

    with np.load(diag_npz_path, allow_pickle=False) as diag:
        supported = np.asarray(diag["supported"], dtype=bool)
        z_recto = np.asarray(diag["z_recto_v5"], dtype=np.float64)
        z_lo = np.asarray(diag["z_lower_v5"], dtype=np.float64)
        z_core = np.asarray(diag["z_core_v5"], dtype=np.float64)
        z_hi = np.asarray(diag["z_upper_v5"], dtype=np.float64)

    if supported.shape != ref.valid.shape:
        raise ValueError("Diagnostics supported mask shape does not match surface grid")
    if np.any(supported & ~geo_supported):
        raise ValueError("Diagnostics marked vertices supported that lack valid oriented normals")

    frozen = ~supported
    if frozen.any() and not np.array_equal(out.points[frozen], ref.points[frozen], equal_nan=True):
        raise ValueError("Frozen or invalid vertices were modified during alignment")

    actual_delta = out.points[supported] - ref.points[supported]
    expected_delta = normals[supported] * z_recto[supported, None]
    vec_err = np.linalg.norm(actual_delta - expected_delta, axis=-1)
    max_vec_err = float(vec_err.max()) if len(vec_err) else 0.0
    if max_vec_err > atol_vox:
        raise ValueError(
            f"Signed XYZ displacement does not match oriented normals "
            f"(max vector error {max_vec_err:.6f} vox > {atol_vox} vox; check --flip-normals)"
        )

    lower_clear = float((z_core - z_lo)[supported].min()) if supported.any() else 0.0
    upper_clear = float((z_hi - z_core)[supported].min()) if supported.any() else 0.0
    d_min = float(report["d_min_vox"])
    violations = int(
        (supported & (((z_core - z_lo) < d_min - 1e-5) | ((z_hi - z_core) < d_min - 1e-5))).sum()
    )
    if report.get("projection") != "legacy" and violations > 0:
        raise ValueError(f"Aligned surface has {violations} dense separation violations below d_min={d_min:.4f} vox")

    return {
        "verified": True,
        "flip_normals": flip,
        "supported_vertices": int(supported.sum()),
        "frozen_vertices": int((ref.valid & ~supported).sum()),
        "max_signed_vector_error_vox": round(max_vec_err, 6),
        "d_min_vox": d_min,
        "lower_clearance_vox": round(lower_clear, 6),
        "upper_clearance_vox": round(upper_clear, 6),
        "edge_limited": bool(report.get("edge_limited", False)),
        "measured_sheet_separation_vox": report.get("measured_sheet_separation_vox"),
        "recto_export_offset_vox": report.get("recto_export_offset_vox", report.get("h_recto_med")),
        "dense_violations": violations,
    }
