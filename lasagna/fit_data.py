from __future__ import annotations

import math
import json
import os
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from urllib.parse import quote, urlsplit, urlunsplit

import numpy as np
from dtypes import numpy_float_hi
import torch
import torch.nn.functional as F
from vc_reader.reader import open_zarr

from lasagna_volume import ChannelGroup, LasagnaVolume, is_remote_location

# --- Chunk sampling statistics ---
CHUNK_STATS_ENABLED = False
_CHUNK_SIZE = 32


@dataclass(frozen=True)
class StreamingZarrSource:
	"""A complete local Zarr array or the authoritative remote catalog array."""

	zarr_path: str
	remote: bool = False


def _safe_relative_zarr_key(raw_path: str) -> tuple[str, ...]:
	"""Return a catalog-safe relative Zarr key without normalizing traversal."""

	value = str(raw_path).strip()
	posix = PurePosixPath(value.replace("\\", "/"))
	windows = PureWindowsPath(value)
	parts = posix.parts
	if (not value or posix.is_absolute() or windows.is_absolute() or windows.drive
			or not parts or any(part in ("", ".", "..") for part in parts)):
		raise ValueError(f"catalog remote Zarr path must be a safe relative path: {raw_path!r}")
	return tuple(parts)


def _read_validated_lasagna_remote_marker(vol: LasagnaVolume) -> str:
	"""Return the authoritative artifact URL from VC3D's adjacent marker."""

	marker_path = vol.path.parent / "lasagna-remote.json"
	try:
		marker = json.loads(marker_path.read_text(encoding="utf-8"))
	except FileNotFoundError as exc:
		raise ValueError(
			"VC3D split Lasagna cache has metadata outside the chunk tree but "
			"no adjacent lasagna-remote.json marker; refusing to treat partial "
			"local chunks as a complete Zarr store"
		) from exc
	except json.JSONDecodeError as exc:
		raise ValueError(f"invalid VC3D lasagna-remote.json: {marker_path}") from exc
	if not isinstance(marker, dict):
		raise ValueError(f"VC3D lasagna-remote.json must be an object: {marker_path}")
	manifest_file = marker.get("manifest_file")
	if not isinstance(manifest_file, str) or not manifest_file.strip():
		raise ValueError("VC3D lasagna-remote.json has no manifest_file")
	if (vol.path.parent / manifest_file).resolve() != vol.path.resolve():
		raise ValueError("VC3D lasagna-remote.json does not identify the opened manifest")
	artifact_url = marker.get("artifact_url")
	if not isinstance(artifact_url, str) or not artifact_url.strip():
		raise ValueError("VC3D lasagna-remote.json has no artifact_url")
	url = artifact_url.strip().rstrip("/")
	parsed_url = urlsplit(url)
	if parsed_url.scheme not in {"http", "https", "s3"} or not parsed_url.netloc:
		raise ValueError("VC3D lasagna-remote.json artifact_url must use http, https, or s3")
	return url


def _join_remote_artifact_url(artifact_url: str, key_parts: tuple[str, ...]) -> str:
	"""Append a relative Zarr key before any query or fragment component."""

	parsed = urlsplit(artifact_url)
	encoded_key = "/".join(quote(part, safe="-._~") for part in key_parts)
	path = parsed.path.rstrip("/") + "/" + encoded_key
	return urlunsplit((parsed.scheme, parsed.netloc, path, parsed.query, parsed.fragment))


def resolve_streaming_zarr_source(
	vol: LasagnaVolume, group: ChannelGroup
) -> StreamingZarrSource:
	"""Resolve a group without ever accepting VC3D's incomplete sparse cache.

	VC3D deliberately keeps Zarr metadata under ``.lasagna-zarr-metadata`` while
	chunk objects live in the visible sibling tree.  Opening that visible tree
	locally would turn every not-yet-cached chunk into Zarr's fill value.  For a
	split cache, use the marker's authoritative remote artifact instead.

	As in the native loader, a group path that is an absolute remote URL is used
	as given, and a manifest opened from a remote location resolves relative
	group paths against the manifest's remote directory.
	"""

	group_path = str(group.zarr_path)
	if is_remote_location(group_path):
		parsed = urlsplit(group_path.strip())
		return StreamingZarrSource(
			urlunsplit(parsed._replace(path=parsed.path.rstrip("/"))), remote=True
		)
	if vol.remote_base:
		return StreamingZarrSource(
			_join_remote_artifact_url(vol.remote_base, _safe_relative_zarr_key(group_path)),
			remote=True,
		)
	marker_path = vol.path.parent / "lasagna-remote.json"
	if marker_path.is_file():
		# A VC3D marker means the artifact is authoritative.  A copied .zarray
		# beside incomplete cached chunks would otherwise make Zarr return fills.
		key_parts = _safe_relative_zarr_key(group_path)
		artifact_url = _read_validated_lasagna_remote_marker(vol)
		return StreamingZarrSource(
			_join_remote_artifact_url(artifact_url, key_parts),
			remote=True,
		)

	local_path = vol.path.parent / group_path
	if any((local_path / name).is_file() for name in (".zarray", "zarr.json")):
		return StreamingZarrSource(str(local_path), remote=False)

	key_parts = _safe_relative_zarr_key(group_path)
	metadata_root = vol.path.parent / ".lasagna-zarr-metadata" / Path(*key_parts)
	has_split_metadata = any(
		(metadata_root / name).is_file() for name in (".zarray", "zarr.json")
	)
	if not has_split_metadata:
		# Preserve the normal local-Zarr failure when this is not a VC3D catalog cache.
		return StreamingZarrSource(str(local_path), remote=False)

	artifact_url = _read_validated_lasagna_remote_marker(vol)
	return StreamingZarrSource(
		_join_remote_artifact_url(artifact_url, key_parts),
		remote=True,
	)


def _dilate26(t: torch.Tensor) -> torch.Tensor:
    """26-connected dilation of a 3D bool tensor (full 3x3x3 neighborhood)."""
    d = t.clone()
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dz == 0 and dy == 0 and dx == 0:
                    continue
                sz = slice(max(0, dz), t.shape[0] + min(0, dz))
                sy = slice(max(0, dy), t.shape[1] + min(0, dy))
                sx = slice(max(0, dx), t.shape[2] + min(0, dx))
                tz = slice(max(0, -dz), t.shape[0] + min(0, -dz))
                ty = slice(max(0, -dy), t.shape[1] + min(0, -dy))
                tx = slice(max(0, -dx), t.shape[2] + min(0, -dx))
                d[sz, sy, sx] |= t[tz, ty, tx]
    return d


class ChunkStats:
    """Track which 32-voxel chunks are sampled per optimizer iteration."""

    def __init__(self) -> None:
        self._current: dict[str, torch.Tensor] = {}   # channel -> bool (cZ, cY, cX)
        self._grp_nch: dict[tuple[int, int, int], int] = {}
        # per-group previous state
        self._grp_prev: dict[tuple[int, int, int], torch.Tensor] = {}
        self._grp_prev_dil: dict[tuple[int, int, int], torch.Tensor] = {}
        # accumulators: cur, new, dil, miss
        self._grp_acc: dict[tuple[int, int, int], list[int]] = {}
        self._iter_count: int = 0
        self._hdr_printed: bool = False

    def _ensure_channel(self, channel: str, vol_shape_zyx: tuple[int, int, int],
                        device: torch.device) -> None:
        if channel in self._current:
            return
        cz = (vol_shape_zyx[0] + _CHUNK_SIZE - 1) // _CHUNK_SIZE
        cy = (vol_shape_zyx[1] + _CHUNK_SIZE - 1) // _CHUNK_SIZE
        cx = (vol_shape_zyx[2] + _CHUNK_SIZE - 1) // _CHUNK_SIZE
        self._current[channel] = torch.zeros(cz, cy, cx, dtype=torch.bool, device=device)
        key = (cz, cy, cx)
        if key not in self._grp_acc:
            self._grp_prev[key] = torch.zeros(cz, cy, cx, dtype=torch.bool, device=device)
            self._grp_prev_dil[key] = torch.zeros(cz, cy, cx, dtype=torch.bool, device=device)
            self._grp_acc[key] = [0, 0, 0, 0]
            self._grp_nch[key] = 0
        self._grp_nch[key] += 1

    def begin_iteration(self) -> None:
        for t in self._current.values():
            t.zero_()

    def record(self, channel: str, xyz_local: torch.Tensor,
               vol_shape_zyx: tuple[int, int, int], device: torch.device) -> None:
        """Record sampled positions. xyz_local: (..., 3) as (x, y, z) in channel voxels."""
        self._ensure_channel(channel, vol_shape_zyx, device)
        ct = self._current[channel]
        cZ, cY, cX = ct.shape
        with torch.no_grad():
            flat = xyz_local.reshape(-1, 3)
            ci_x = (flat[:, 0] / _CHUNK_SIZE).long().clamp(0, cX - 1)
            ci_y = (flat[:, 1] / _CHUNK_SIZE).long().clamp(0, cY - 1)
            ci_z = (flat[:, 2] / _CHUNK_SIZE).long().clamp(0, cZ - 1)
            ct[ci_z, ci_y, ci_x] = True

    def _union_current(self) -> dict[tuple[int, int, int], torch.Tensor]:
        """Union per-channel current tensors into per-group."""
        grp: dict[tuple[int, int, int], torch.Tensor] = {}
        for ch, ct in self._current.items():
            key = tuple(ct.shape)
            if key not in grp:
                grp[key] = ct.clone()
            else:
                grp[key] |= ct
        return grp

    def end_iteration(self) -> None:
        self._iter_count += 1
        grp_cur = self._union_current()
        # Compute per-iteration stats
        self._grp_snap: dict[tuple[int, int, int], list[int]] = {}
        for key, cur in grp_cur.items():
            prev = self._grp_prev[key]
            prev_dil = self._grp_prev_dil[key]
            cur_dil = _dilate26(cur)
            self._grp_snap[key] = [
                int(cur.sum()),
                int((cur & ~prev).sum()),
                int(cur_dil.sum()),
                int((cur & ~prev_dil).sum()),
            ]
            acc = self._grp_acc[key]
            for i in range(4):
                acc[i] += self._grp_snap[key][i]
            self._grp_prev[key] = cur
            self._grp_prev_dil[key] = cur_dil
        if self._iter_count <= 100:
            self._print_line(avg=False)
        elif self._iter_count % 100 == 0:
            self._print_line(avg=True)
        if self._iter_count % 100 == 0:
            for acc in self._grp_acc.values():
                acc[:] = [0, 0, 0, 0]

    def _print_line(self, *, avg: bool) -> None:
        grp_keys = sorted(self._grp_acc.keys())
        if not grp_keys:
            return
        mib_per_chunk = _CHUNK_SIZE ** 3 / 1024 ** 2
        _N = 4
        _cols = ("cur", "new", "dil", "miss")
        if not self._hdr_printed:
            h1 = f"{'[chunk]  it':14s}"
            h2 = f"{'':14s}"
            col_hdr = "".join(f"{c:>7s}" for c in _cols)
            for key in grp_keys:
                nch = self._grp_nch[key]
                cZ, cY, cX = key
                label = f"{cZ}\u00d7{cY}\u00d7{cX} ({nch}ch)"
                w = 7 * _N
                h1 += f"  {label:^{w}s}"
                h2 += f"  {col_hdr}"
            h1 += f"  {'total chunks':^{7*_N}s}  {'total MiB':^{7*_N}s}"
            h2 += f"  {col_hdr}  {col_hdr}"
            print(h1)
            print(h2)
            self._hdr_printed = True
        row = f"[chunk] {self._iter_count:>5d} "
        tot = [0.0] * _N
        if avg:
            n = 100
            for key in grp_keys:
                vals = [self._grp_acc[key][i] / n for i in range(_N)]
                row += "  " + "".join(f"{v:7.3f}" for v in vals)
                for i in range(_N):
                    tot[i] += vals[i]
            row += "  " + "".join(f"{v:7.3f}" for v in tot)
            m = [v * mib_per_chunk for v in tot]
            row += "  " + "".join(f"{v:7.3f}" for v in m)
        else:
            for key in grp_keys:
                vals = self._grp_snap[key]
                row += "  " + "".join(f"{v:7d}" for v in vals)
                for i in range(_N):
                    tot[i] += vals[i]
            row += "  " + "".join(f"{v:7.0f}" for v in tot)
            m = [v * mib_per_chunk for v in tot]
            row += "  " + "".join(f"{v:7.3f}" for v in m)
        print(row)


_chunk_stats = ChunkStats()


def _debug_check_sample_coords(
	xyz_fullres: torch.Tensor,
	*,
	context: str,
	origin_fullres: tuple[float, float, float],
	spacing: tuple[float, float, float],
	size_zyx: tuple[int, int, int],
) -> None:
	"""Fail early on NaN/Inf sample coordinates when debug guards are enabled."""
	if os.environ.get("LASAGNA_CHECK_SPARSE_CACHE", "0") == "0":
		return
	with torch.no_grad():
		flat = xyz_fullres.reshape(-1, 3)
		finite = torch.isfinite(flat).all(dim=1)
		if bool(finite.all().detach().cpu()):
			return
		bad = (~finite).nonzero(as_tuple=False).flatten()
		first = bad[:8]
		first_full = flat[first].detach().cpu().tolist()
		origin = torch.tensor(origin_fullres, dtype=torch.float32, device=flat.device)
		sp = torch.tensor(spacing, dtype=torch.float32, device=flat.device)
		local = (flat[first] - origin.view(1, 3)) / sp.view(1, 3)
		raise RuntimeError(
			"non-finite coordinates before grid_sample_fullres: "
			f"context={context} bad={int(bad.numel())}/{int(flat.shape[0])} "
			f"size_zyx={tuple(int(v) for v in size_zyx)} "
			f"origin={tuple(float(v) for v in origin_fullres)} "
			f"spacing={tuple(float(v) for v in spacing)} "
			f"first_full_xyz={first_full} "
			f"first_local_xyz={local.detach().cpu().tolist()}"
		)


def _omezarr_level_shape(
	base_shape: tuple[int, int, int],
	level: int,
) -> tuple[int, int, int]:
	"""Shape at a pyramid level, matching the writer's ceil-halving rule."""
	z, y, x = (int(v) for v in base_shape)
	for _ in range(max(0, int(level))):
		z = max(1, (z + 1) // 2)
		y = max(1, (y + 1) // 2)
		x = max(1, (x + 1) // 2)
	return z, y, x


def _zarr_spatial_shape(zarr_path: str, shape: tuple[int, ...]) -> tuple[tuple[int, int, int], bool]:
	"""Return ((Z, Y, X), is_3d) for a 3D/4D channel zarr shape."""
	is_3d = len(shape) == 3
	if is_3d:
		return (int(shape[0]), int(shape[1]), int(shape[2])), True
	if len(shape) == 4:
		return (int(shape[1]), int(shape[2]), int(shape[3])), False
	raise ValueError(f"expected 3D or 4D zarr at {zarr_path}, got shape={shape}")


def _check_flat_group_channels(*, group_name: str, group: object, zarr_path: str, attrs: object) -> None:
	"""A flat CZYX array written by labels_to_lasagna_normals.py records its channel order in
	preprocess_params.channels. Both loaders read channels by the manifest's positions, so a manifest
	must name the same channels in the same slots: either the whole recorded list or a leading part
	of it (a manifest saved before normal_valid was appended). Arrays that record nothing are not
	checked. `attrs` may be a callable so that per-channel 3D arrays never touch their metadata.
	If the metadata cannot be read, the layout is unknown: slots 0-3 (cos, grad_mag, nx, ny) are the
	same in every layout, but slot 4 is pred_dt or normal_valid depending on --no-pred-dt, so a
	manifest that declares more than four channels stops with the read error.
	"""
	declared = [str(c) for c in getattr(group, "channels", [])]
	try:
		if callable(attrs):
			attrs = attrs()
		params = attrs.get("preprocess_params") if attrs is not None else None
	except Exception as exc:
		if len(declared) <= 4:
			return
		raise ValueError(
			f"manifest group {group_name!r} declares channels {declared} for {zarr_path}, but that array's "
			f"metadata could not be read ({type(exc).__name__}: {exc}). Slot 4 holds pred_dt or normal_valid "
			f"depending on how the array was written, so it cannot be read by position safely. Make the array's "
			f".zattrs readable, or declare only its first four channels {declared[:4]}."
		) from exc
	written = params.get("channels") if isinstance(params, dict) else None
	if not isinstance(written, (list, tuple)) or not written:
		return
	written = [str(c) for c in written]
	if declared == written[: len(declared)]:
		return
	raise ValueError(
		f"manifest group {group_name!r} declares channels {declared} for {zarr_path}, but that array was "
		f"written with channels {written} (its preprocess_params.channels). Channels are read by position, so "
		f"they would be mixed up. Set this group's \"channels\" in the manifest to {written} (or a leading "
		f"part of it, e.g. {written[:4]}) and load again. This happens when a label volume is regenerated "
		f"with a different --no-pred-dt setting under a saved manifest."
	)


def _validate_group_zarr_shape(
	*,
	vol: LasagnaVolume,
	group_name: str,
	group: object,
	zarr_path: str,
	shape: tuple[int, ...],
	attrs: object = None,
) -> tuple[int, int, int, bool]:
	"""Validate opened zarr shape against manifest base_shape_zyx when available, and a flat
	array's recorded channel layout against the manifest's channel list."""
	(Z, Y, X), is_3d = _zarr_spatial_shape(zarr_path, shape)
	if not is_3d:
		_check_flat_group_channels(group_name=group_name, group=group, zarr_path=zarr_path, attrs=attrs)
	if vol.base_shape_zyx is not None:
		expected = _omezarr_level_shape(vol.base_shape_zyx, int(group.scaledown))
		if (Z, Y, X) != expected:
			raise ValueError(
				f"zarr shape mismatch for group {group_name!r} at {zarr_path}: "
				f"shape={(Z, Y, X)} expected={expected} from "
				f"base_shape_zyx={vol.base_shape_zyx} scaledown={group.scaledown}"
			)
	return Z, Y, X, is_3d


def _record_chunks(data: "FitData3D", xyz_fullres: torch.Tensor) -> None:
    """Record which 32-voxel chunks are touched by this sampling call."""
    dev = xyz_fullres.device
    origin = torch.tensor(data.origin_fullres, dtype=torch.float32, device=dev)
    channels = [
        ("cos", data.cos), ("grad_mag", data.grad_mag),
        ("nx", data.nx), ("ny", data.ny), ("pred_dt", data.pred_dt),
    ]
    with torch.no_grad():
        for ch_name, ch_tensor in channels:
            if ch_tensor is None:
                continue
            sp = data._spacing_for(ch_name)
            spacing = torch.tensor(sp, dtype=torch.float32, device=dev)
            local_xyz = (xyz_fullres - origin) / spacing
            vol_shape = data._size_of(ch_tensor)
            _chunk_stats.record(ch_name, local_xyz, vol_shape, dev)


@dataclass(frozen=True)
class CorrPoints3D:
	points_xyz_winda: torch.Tensor  # (K, 4) — x, y, z, central-relative winding from d.tif
	collection_idx: torch.Tensor    # (K,) — integer collection ID per point
	point_ids: torch.Tensor         # (K,) — integer point ID per point
	is_absolute: torch.Tensor       # (K,) bool — True if winding is absolute (not relative/averaged)


@dataclass(frozen=True)
class AtlasLines3D:
	target_xyz: torch.Tensor        # (K, 3) original line/fiber target points
	normal_xyz: torch.Tensor        # (K, 3) atlas base-shell normals at mapped anchors; atlas-line loss ignores these
	model_h: torch.Tensor           # (K,) initial continuous model row from atlas V
	model_w: torch.Tensor           # (K,) initial continuous model column from actual atlas U
	object_ids: tuple[str, ...] = ()
	source_indices: tuple[int, ...] = ()
	is_control_point: torch.Tensor | None = None  # (K,) bool — True for VC3D fiber control points
	is_snap_point: torch.Tensor | None = None     # (K,) bool — True for pred-snap attachment targets
	atlas_winding_model_ranges: tuple[tuple[int, float, float], ...] = ()  # (winding, model_w_start, model_w_end)


@dataclass(frozen=True)
class FitData3D:
	cos: torch.Tensor | None       # (1, 1, Z, Y, X) uint8 on GPU, or None if skipped
	grad_mag: torch.Tensor | None  # (1, 1, Z, Y, X) uint8 on GPU, or None in streaming mode
	nx: torch.Tensor | None        # (1, 1, Z, Y, X) uint8 on GPU — hemisphere-encoded normal x
	ny: torch.Tensor | None        # (1, 1, Z, Y, X) uint8 on GPU — hemisphere-encoded normal y
	pred_dt: torch.Tensor | None
	corr_points: CorrPoints3D | None
	winding_volume: torch.Tensor | None  # (1, 1, Z, Y, X) float32 on GPU
	origin_fullres: tuple[float, float, float]  # (x0, y0, z0) in fullres voxels
	spacing: tuple[float, float, float]          # (sx, sy, sz) voxel size in fullres units (cos channel)
	atlas_lines: AtlasLines3D | None = None
	normal_valid: torch.Tensor | None = None  # (1, 1, Z, Y, X) uint8: 255 = source normal present (optional channel)
	channel_spacing: dict[str, tuple[float, float, float]] | None = None  # per-channel override
	source_to_base: float = 1.0                  # source-to-base factor for tifxyz coord conversion
	winding_min: float | None = None     # min valid winding value (from zarr metadata)
	winding_max: float | None = None     # max valid winding value (from zarr metadata)
	grad_mag_scale: float = 255.0                # encoding scale for grad_mag channel
	cuda_gridsample: bool = True                  # use custom CUDA uint8 kernel vs PyTorch F.grid_sample
	sparse_caches: dict | None = None            # group_name -> SparseChunkGroupCache (streaming mode)
	_vol_size: tuple[int, int, int] | None = None  # fallback size when grad_mag is None
	umbilicus_points: torch.Tensor | None = None   # (K, 3) x/y/z control points in fullres coords
	umbilicus_xy_lookup: torch.Tensor | None = None  # (M, 2) x/y sampled every umbilicus_z_step
	umbilicus_z0: float = 0.0
	umbilicus_z_step: float = 1000.0

	@property
	def size(self) -> tuple[int, int, int]:
		"""(Z, Y, X) spatial dimensions."""
		if self.grad_mag is not None:
			_, _, z, y, x = self.grad_mag.shape
			return int(z), int(y), int(x)
		if self._vol_size is not None:
			return self._vol_size
		raise ValueError("no size available: grad_mag is None and _vol_size not set")

	@property
	def normal_3d(self) -> torch.Tensor | None:
		"""(D, H, W, 3) unit normals from hemisphere-encoded (nx, ny). nz >= 0."""
		if self.nx is None:
			return None
		nx = self.nx.squeeze(0).squeeze(0)  # (D, H, W)
		ny = self.ny.squeeze(0).squeeze(0)
		nz = torch.sqrt(torch.clamp(1.0 - nx * nx - ny * ny, min=1e-8))
		n = torch.stack([nx, ny, nz], dim=-1)  # (D, H, W, 3)
		return n / (n.norm(dim=-1, keepdim=True) + 1e-8)

	def umbilicus_xy_at_z(self, z_fullres: torch.Tensor) -> torch.Tensor:
		"""Interpolate required umbilicus xy for arbitrary fullres z coordinates."""
		if self.umbilicus_xy_lookup is None:
			raise ValueError("FitData3D missing required umbilicus lookup")
		with torch.no_grad():
			z = z_fullres.detach()
			table = self.umbilicus_xy_lookup.to(device=z.device, dtype=z.dtype)
			M = int(table.shape[0])
			if M <= 0:
				raise ValueError("FitData3D umbilicus lookup is empty")
			if M == 1:
				return table[0].expand(*z.shape, 2)
			step = float(self.umbilicus_z_step)
			if not math.isfinite(step) or step <= 0.0:
				raise ValueError(f"invalid umbilicus_z_step={step}")
			t = ((z - float(self.umbilicus_z0)) / step).clamp(min=0.0, max=float(M - 1))
			i0 = torch.floor(t).to(dtype=torch.long).clamp(min=0, max=M - 1)
			i1 = (i0 + 1).clamp(max=M - 1)
			frac = (t - i0.to(dtype=z.dtype)).unsqueeze(-1)
			xy0 = table.index_select(0, i0.reshape(-1)).reshape(*z.shape, 2)
			xy1 = table.index_select(0, i1.reshape(-1)).reshape(*z.shape, 2)
			return xy0 + frac * (xy1 - xy0)

	def _spacing_for(self, channel: str) -> tuple[float, float, float]:
		"""Return spacing for a specific channel."""
		if self.channel_spacing and channel in self.channel_spacing:
			return self.channel_spacing[channel]
		return self.spacing

	def _size_of(self, t: torch.Tensor | None) -> tuple[int, int, int]:
		"""Return (Z, Y, X) from a (1,1,Z,Y,X) tensor."""
		if t is None:
			return self.size
		return int(t.shape[2]), int(t.shape[3]), int(t.shape[4])

	def has_channel(self, channel: str) -> bool:
		if getattr(self, channel, None) is not None:
			return True
		if self.sparse_caches:
			return any(channel in cache.channels for cache in self.sparse_caches.values())
		return False

	def grid_sample_fullres(
		self,
		xyz_fullres: torch.Tensor,
		*,
		diff: bool = False,
		channels: set[str] | None = None,
	) -> "FitData3D":
		"""Sample at fullres positions.

		xyz_fullres: (D, H, W, 3) where last dim is (x, y, z) in fullres coords.
		Returns FitData3D with float32 decoded values in (1, 1, D, H, W).
		Uses custom CUDA uint8 kernel when cuda_gridsample=True, else PyTorch F.grid_sample.
		diff=True: use differentiable CUDA kernel (gradients flow through xyz).
		channels: optional channel names to sample; omitted channels are returned as None.
		"""
		xyz_sample = xyz_fullres if diff else xyz_fullres.detach()
		if CHUNK_STATS_ENABLED:
			_record_chunks(self, xyz_sample)
		first_channel = next(iter(channels)) if channels else "grad_mag"
		_debug_check_sample_coords(
			xyz_sample,
			context=f"FitData3D.grid_sample_fullres(channels={sorted(channels) if channels else 'all'}, diff={diff})",
			origin_fullres=self.origin_fullres,
			spacing=self._spacing_for(first_channel),
			size_zyx=self._size_of(getattr(self, first_channel, None)),
		)
		if self.sparse_caches:
			return self._grid_sample_sparse(xyz_sample, diff=diff, channels=channels)
		if self.cuda_gridsample:
			return self._grid_sample_cuda(xyz_sample, diff=diff, channels=channels)
		return self._grid_sample_torch(xyz_sample, channels=channels)

	def _grid_sample_cuda(
		self,
		xyz_fullres: torch.Tensor,
		*,
		diff: bool = False,
		channels: set[str] | None = None,
	) -> "FitData3D":
		import importlib.util, os
		if diff:
			_spec = importlib.util.spec_from_file_location(
				"grid_sample_3d_u8_diff",
				os.path.join(os.path.dirname(__file__), "grid_sample_3d_u8_diff.py"),
			)
			_mod = importlib.util.module_from_spec(_spec)
			_spec.loader.exec_module(_mod)
			_kernel = _mod.grid_sample_3d_u8_diff
		else:
			_spec = importlib.util.spec_from_file_location(
				"grid_sample_3d_u8",
				os.path.join(os.path.dirname(__file__), "grid_sample_3d_u8.py"),
			)
			_mod = importlib.util.module_from_spec(_spec)
			_spec.loader.exec_module(_mod)
			_kernel = _mod.grid_sample_3d_u8

		dev = xyz_fullres.device
		offset = torch.tensor(self.origin_fullres, dtype=torch.float32, device=dev)
		_want = channels

		def _gs(t: torch.Tensor | None, decode, channel: str) -> torch.Tensor | None:
			if _want is not None and channel not in _want:
				return None
			if t is None:
				return None
			sp = self._spacing_for(channel)
			inv_scale = torch.tensor([1.0 / s for s in sp], dtype=torch.float32, device=dev)
			vol = t.squeeze(0)  # (1, Z, Y, X) — C=1
			raw = _kernel(vol, xyz_fullres, offset, inv_scale)  # (1, D, H, W) float32
			if not diff:
				raw = raw.float()
			return decode(raw).unsqueeze(0)  # (1, 1, D, H, W) float32

		return FitData3D(
			cos=_gs(self.cos, lambda t: t / 255.0, "cos"),
			grad_mag=_gs(self.grad_mag, lambda t: t / self.grad_mag_scale, "grad_mag"),
			nx=_gs(self.nx, lambda t: (t - 128.0) / 127.0, "nx"),
			ny=_gs(self.ny, lambda t: (t - 128.0) / 127.0, "ny"),
			pred_dt=_gs(self.pred_dt, lambda t: t, "pred_dt"),
			normal_valid=_gs(self.normal_valid, lambda t: t / 255.0, "normal_valid"),
			corr_points=self.corr_points,
			winding_volume=self.winding_volume,
			origin_fullres=self.origin_fullres,
			spacing=self.spacing,
			channel_spacing=self.channel_spacing,
			source_to_base=self.source_to_base,
			winding_min=self.winding_min,
			winding_max=self.winding_max,
			grad_mag_scale=self.grad_mag_scale,
			cuda_gridsample=self.cuda_gridsample,
			umbilicus_points=self.umbilicus_points,
			umbilicus_xy_lookup=self.umbilicus_xy_lookup,
			umbilicus_z0=self.umbilicus_z0,
			umbilicus_z_step=self.umbilicus_z_step,
		)

	def _print_sparse_cuda_oom_diagnostics(
		self,
		*,
		context: str,
		exc: BaseException,
		xyz_fullres: torch.Tensor | None = None,
		channels: set[str] | None = None,
	) -> None:
		try:
			shape = tuple(int(v) for v in xyz_fullres.shape) if xyz_fullres is not None else None
			print(
				f"[fit_data_oom] {context}: channels={sorted(channels) if channels else 'all'} "
				f"sample_shape={shape} oom={exc}",
				flush=True,
			)
			for group_name, cache in self.sparse_caches.items():
				if hasattr(cache, "cache_diagnostics"):
					print(
						f"[fit_data_oom] {context}: cache_group={group_name} "
						f"{cache.cache_diagnostics()}",
						flush=True,
					)
				else:
					loaded = cache.loaded_chunks() if hasattr(cache, "loaded_chunks") else "unknown"
					print(
						f"[fit_data_oom] {context}: cache_group={group_name} "
						f"type={type(cache).__name__} loaded_chunks={loaded}",
						flush=True,
					)
			if torch.cuda.is_available():
				dev = xyz_fullres.device if xyz_fullres is not None and xyz_fullres.is_cuda else torch.cuda.current_device()
				allocated = torch.cuda.memory_allocated(dev)
				reserved = torch.cuda.memory_reserved(dev)
				free, total = torch.cuda.mem_get_info(dev)
				print(
					f"[fit_data_oom] {context}: torch_alloc={allocated / 1024**2:.1f}MiB "
					f"torch_reserved={reserved / 1024**2:.1f}MiB "
					f"free={free / 1024**2:.1f}MiB total={total / 1024**2:.1f}MiB",
					flush=True,
				)
		except Exception as diag_exc:
			print(
				f"[fit_data_oom] {context}: diagnostics failed: {diag_exc}; original_oom={exc}",
				flush=True,
			)

	def _grid_sample_sparse(
		self,
		xyz_fullres: torch.Tensor,
		*,
		diff: bool = False,
		channels: set[str] | None = None,
	) -> "FitData3D":
		"""Sample from sparse chunk caches."""
		from sparse_cache import SparseChunkGroupCache

		dev = xyz_fullres.device
		offset = torch.tensor(self.origin_fullres, dtype=torch.float32, device=dev)
		_want = channels

		# Collect raw samples from each cache group
		raw: dict[str, torch.Tensor] = {}  # channel_name -> (1, D, H, W)
		for group_name, cache in self.sparse_caches.items():
			selected = [
				(i, ch_name)
				for i, ch_name in enumerate(cache.channels)
				if _want is None or ch_name in _want
			]
			if not selected:
				continue
			sp = self._spacing_for(cache.channels[0])
			inv_scale = torch.tensor([1.0 / s for s in sp], dtype=torch.float32, device=dev)
			# (C, D, H, W) raw interpolated values
			try:
				sampled = cache.grid_sample(
					xyz_fullres,
					offset,
					inv_scale,
					diff=diff,
					context=f"FitData3D.grid_sample_fullres(diff={diff})",
				)
				if not diff:
					sampled = sampled.float()
			except torch.OutOfMemoryError as exc:
				self._print_sparse_cuda_oom_diagnostics(
					context=f"FitData3D._grid_sample_sparse(group={group_name}, diff={diff})",
					exc=exc,
					xyz_fullres=xyz_fullres,
					channels=channels,
				)
				raise
			for i, ch_name in selected:
				raw[ch_name] = sampled[i:i+1].unsqueeze(0)  # (1, 1, D, H, W)

		# Decode per-channel (same as _grid_sample_cuda)
		cos_t = raw.get("cos")
		if cos_t is not None:
			cos_t = cos_t / 255.0
		gm_t = raw.get("grad_mag")
		if gm_t is not None:
			gm_t = gm_t / self.grad_mag_scale
		nx_t = raw.get("nx")
		if nx_t is not None:
			nx_t = (nx_t - 128.0) / 127.0
		ny_t = raw.get("ny")
		if ny_t is not None:
			ny_t = (ny_t - 128.0) / 127.0
		pred_dt_t = raw.get("pred_dt")
		nvalid_t = raw.get("normal_valid")
		if nvalid_t is not None:
			nvalid_t = nvalid_t / 255.0

		return FitData3D(
			cos=cos_t,
			grad_mag=gm_t,
			nx=nx_t,
			ny=ny_t,
			pred_dt=pred_dt_t,
			normal_valid=nvalid_t,
			corr_points=self.corr_points,
			winding_volume=self.winding_volume,
			origin_fullres=self.origin_fullres,
			spacing=self.spacing,
			channel_spacing=self.channel_spacing,
			source_to_base=self.source_to_base,
			winding_min=self.winding_min,
			winding_max=self.winding_max,
			grad_mag_scale=self.grad_mag_scale,
			cuda_gridsample=self.cuda_gridsample,
			umbilicus_points=self.umbilicus_points,
			umbilicus_xy_lookup=self.umbilicus_xy_lookup,
			umbilicus_z0=self.umbilicus_z0,
			umbilicus_z_step=self.umbilicus_z_step,
		)

	def _grid_sample_torch(
		self,
		xyz_fullres: torch.Tensor,
		*,
		channels: set[str] | None = None,
	) -> "FitData3D":
		_want = channels
		def _make_grid(channel: str, t: torch.Tensor | None) -> torch.Tensor:
			sp = self._spacing_for(channel)
			Z, Y, X = self._size_of(t)
			g = xyz_fullres.clone()
			g[..., 0] = (g[..., 0] - self.origin_fullres[0]) / sp[0]
			g[..., 1] = (g[..., 1] - self.origin_fullres[1]) / sp[1]
			g[..., 2] = (g[..., 2] - self.origin_fullres[2]) / sp[2]
			g[..., 0] = g[..., 0] / max(1, X - 1) * 2 - 1
			g[..., 1] = g[..., 1] / max(1, Y - 1) * 2 - 1
			g[..., 2] = g[..., 2] / max(1, Z - 1) * 2 - 1
			return g

		def _gs(t: torch.Tensor | None, decode, channel: str) -> torch.Tensor | None:
			if _want is not None and channel not in _want:
				return None
			if t is None:
				return None
			grid_5d = _make_grid(channel, t).unsqueeze(0)
			t_f = decode(t.float())
			return F.grid_sample(t_f, grid_5d, mode="bilinear", padding_mode="zeros", align_corners=True)

		return FitData3D(
			cos=_gs(self.cos, lambda t: t / 255.0, "cos"),
			grad_mag=_gs(self.grad_mag, lambda t: t / self.grad_mag_scale, "grad_mag"),
			nx=_gs(self.nx, lambda t: (t - 128.0) / 127.0, "nx"),
			ny=_gs(self.ny, lambda t: (t - 128.0) / 127.0, "ny"),
			pred_dt=_gs(self.pred_dt, lambda t: t, "pred_dt"),
			normal_valid=_gs(self.normal_valid, lambda t: t / 255.0, "normal_valid"),
			corr_points=self.corr_points,
			winding_volume=self.winding_volume,
			origin_fullres=self.origin_fullres,
			spacing=self.spacing,
			channel_spacing=self.channel_spacing,
			source_to_base=self.source_to_base,
			winding_min=self.winding_min,
			winding_max=self.winding_max,
			grad_mag_scale=self.grad_mag_scale,
			cuda_gridsample=self.cuda_gridsample,
			umbilicus_points=self.umbilicus_points,
			umbilicus_xy_lookup=self.umbilicus_xy_lookup,
			umbilicus_z0=self.umbilicus_z0,
			umbilicus_z_step=self.umbilicus_z_step,
		)


def load_winding_volume(
	*,
	path: str,
	device: torch.device,
	crop: tuple[int, int, int, int, int, int] | None,
	downscale: float,
) -> tuple[torch.Tensor, float, float]:
	"""Load winding volume zarr, apply crop, return ((1,1,Z,Y,X) tensor, min_winding, max_winding)."""
	p = Path(path)
	zsrc = open_zarr(p)
	wv_scaledown = int(zsrc.attrs.get("scaledown", 1))
	wv_min = float(zsrc.attrs.get("min_winding", 1.0))
	wv_max = float(zsrc.attrs.get("max_winding", 1.0))
	ds_i = max(1, int(round(downscale)))

	Z_all, Y_all, X_all = (int(v) for v in zsrc.shape)

	if crop is not None:
		x0, y0, z0, cw, ch, cd = (int(v) for v in crop)
		x0v = max(0, x0 // ds_i)
		y0v = max(0, y0 // ds_i)
		z0v = max(0, z0 // ds_i)
		x1v = min(X_all, (x0 + cw + ds_i - 1) // ds_i)
		y1v = min(Y_all, (y0 + ch + ds_i - 1) // ds_i)
		z1v = min(Z_all, (z0 + cd + ds_i - 1) // ds_i)
	else:
		x0v, y0v, z0v = 0, 0, 0
		x1v, y1v, z1v = X_all, Y_all, Z_all

	print(f"[fit_data] load_winding_volume: zarr shape=({Z_all},{Y_all},{X_all}) "
		  f"scaledown={wv_scaledown} winding=[{wv_min:.2f}, {wv_max:.2f}] "
		  f"reading z=[{z0v}:{z1v}] y=[{y0v}:{y1v}] x=[{x0v}:{x1v}]",
		  flush=True)

	arr = np.asarray(zsrc[z0v:z1v, y0v:y1v, x0v:x1v])
	print(f"[fit_data] load_winding_volume: loaded min={float(arr.min()):.3f} max={float(arr.max()):.3f}",
		  flush=True)
	t = torch.from_numpy(arr).to(device=device, dtype=torch.float32)
	return t.unsqueeze(0).unsqueeze(0), wv_min, wv_max  # (1, 1, Z, Y, X)


def auto_crop_for_mesh(
	mesh_bbox: tuple[float, float, float, float, float, float],
	volume_extent_fullres: tuple[int, int, int],
	margin: float = 3.0,
) -> tuple[int, int, int, int, int, int]:
	"""Compute crop = margin x mesh extent, centered on mesh, clamped to volume.

	Returns (x0, y0, z0, w, h, d) in fullres voxels.
	"""
	x_min, y_min, z_min, x_max, y_max, z_max = mesh_bbox
	vol_x, vol_y, vol_z = volume_extent_fullres

	cx = (x_min + x_max) / 2.0
	cy = (y_min + y_max) / 2.0
	cz = (z_min + z_max) / 2.0

	ex = max((x_max - x_min) * margin / 2.0, 100.0)
	ey = max((y_max - y_min) * margin / 2.0, 100.0)
	ez = max((z_max - z_min) * margin / 2.0, 100.0)

	x0 = max(0, int(cx - ex))
	y0 = max(0, int(cy - ey))
	z0 = max(0, int(cz - ez))
	x1 = min(vol_x, int(cx + ex))
	y1 = min(vol_y, int(cy + ey))
	z1 = min(vol_z, int(cz + ez))

	return (x0, y0, z0, x1 - x0, y1 - y0, z1 - z0)


def erode_grad_mag(data: FitData3D, radius: int) -> None:
	"""Erode grad_mag validity mask in-place by dilating the invalid (==0) region."""
	if radius <= 0:
		return
	t_gm = data.grad_mag
	if t_gm is None:
		return
	ks = 2 * radius + 1
	invalid_u8 = (t_gm == 0).byte()
	Z = t_gm.shape[2]
	for zi in range(0, Z, 16):
		ze = min(zi + 16, Z)
		z0 = max(zi - radius, 0)
		z1 = min(ze + radius, Z)
		chunk_f = invalid_u8[:, :, z0:z1].float()
		# Pad volume boundaries with 1.0 (=invalid) so erosion works from edges
		pad_z_before = radius - (zi - z0)
		pad_z_after = radius - (z1 - ze)
		chunk_f = F.pad(chunk_f, (radius, radius, radius, radius, pad_z_before, pad_z_after), value=1.0)
		dilated = F.max_pool3d(chunk_f, kernel_size=ks, stride=1, padding=0)
		t_gm[:, :, zi:ze][dilated > 0.5] = 0
	del invalid_u8


def load_single_channel(
	*, path: str, device: torch.device, channel: str,
	crop: tuple[int, int, int, int, int, int] | None = None,
) -> tuple[torch.Tensor, tuple[float, float, float]]:
	"""Load one channel from a .lasagna.json volume.

	Returns (tensor (1,1,Z,Y,X) uint8, spacing (sx,sy,sz) in base coords).
	"""
	vol = LasagnaVolume.load(path)
	s2b = vol.source_to_base
	if channel not in vol.all_channels():
		raise ValueError(f"channel '{channel}' not in volume (available: {vol.all_channels()})")
	group, ch_idx = vol.channel_group(channel)
	zarr_path = str(vol.path.parent / group.zarr_path)
	zsrc = open_zarr(zarr_path)
	shape = tuple(int(v) for v in zsrc.shape)
	Z_all, Y_all, X_all, is_3d = _validate_group_zarr_shape(
		vol=vol,
		group_name=next((name for name, g in vol.groups.items() if g is group), channel),
		group=group,
		zarr_path=zarr_path,
		shape=shape,
		attrs=lambda: getattr(zsrc, "attrs", None),
	)
	ds_i = int(round(group.sd_fac * s2b))
	if crop is not None:
		x0, y0, z0, cw, ch_, cd = (int(v) for v in crop)
		x0v = max(0, x0 // ds_i)
		y0v = max(0, y0 // ds_i)
		z0v = max(0, z0 // ds_i)
		x1v = min(X_all, (x0 + cw + ds_i - 1) // ds_i)
		y1v = min(Y_all, (y0 + ch_ + ds_i - 1) // ds_i)
		z1v = min(Z_all, (z0 + cd + ds_i - 1) // ds_i)
	else:
		x0v, y0v, z0v = 0, 0, 0
		x1v, y1v, z1v = X_all, Y_all, Z_all
	print(f"[fit_data] load_single_channel {channel} from {group.zarr_path} "
		  f"ds_base={ds_i} z=[{z0v}:{z1v}] y=[{y0v}:{y1v}] x=[{x0v}:{x1v}]", flush=True)
	if is_3d:
		a = np.asarray(zsrc[z0v:z1v, y0v:y1v, x0v:x1v])
	else:
		a = np.asarray(zsrc[ch_idx, z0v:z1v, y0v:y1v, x0v:x1v])
	t = torch.from_numpy(a).to(device=device, dtype=torch.uint8)
	sd = float(group.sd_fac) * s2b
	return t.unsqueeze(0).unsqueeze(0), (sd, sd, sd)


def _load_umbilicus_lookup(
	vol: LasagnaVolume,
	*,
	device: torch.device,
	z_step: float = 1000.0,
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
	"""Load umbilicus control points and a fixed-z xy lookup table."""
	path = vol.umbilicus_abs_path()
	try:
		raw = json.loads(path.read_text(encoding="utf-8"))
	except FileNotFoundError as exc:
		raise ValueError(f"umbilicus_json not found: {path}") from exc
	points_raw = raw.get("control_points")
	if not isinstance(points_raw, list) or not points_raw:
		raise ValueError(f"umbilicus_json {path} must contain non-empty 'control_points'")

	rows: list[tuple[float, float, float]] = []
	for i, p in enumerate(points_raw):
		if not isinstance(p, dict):
			raise ValueError(f"umbilicus control point {i} must be an object")
		try:
			x = float(p["x"])
			y = float(p["y"])
			z = float(p["z"])
		except KeyError as exc:
			raise ValueError(f"umbilicus control point {i} missing {exc.args[0]!r}") from exc
		if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
			raise ValueError(f"umbilicus control point {i} has non-finite coordinates")
		rows.append((x, y, z))

	pts_np = np.asarray(rows, dtype=numpy_float_hi)
	order = np.argsort(pts_np[:, 2], kind="mergesort")
	pts_np = pts_np[order]

	z_vals = pts_np[:, 2]
	uniq_z, inv = np.unique(z_vals, return_inverse=True)
	if uniq_z.shape[0] != z_vals.shape[0]:
		xy_sum = np.zeros((uniq_z.shape[0], 2), dtype=numpy_float_hi)
		count = np.zeros((uniq_z.shape[0], 1), dtype=numpy_float_hi)
		np.add.at(xy_sum, inv, pts_np[:, :2])
		np.add.at(count, inv, 1.0)
		xy_vals = xy_sum / np.maximum(count, 1.0)
		pts_np = np.concatenate([xy_vals, uniq_z[:, None]], axis=1)
		z_vals = uniq_z

	if z_step <= 0.0 or not math.isfinite(z_step):
		raise ValueError(f"invalid umbilicus z_step={z_step}")
	z0 = math.floor(float(z_vals[0]) / z_step) * z_step
	z1 = math.ceil(float(z_vals[-1]) / z_step) * z_step
	count = max(1, int(round((z1 - z0) / z_step)) + 1)
	z_lookup = z0 + np.arange(count, dtype=numpy_float_hi) * z_step
	x_lookup = np.interp(z_lookup, z_vals, pts_np[:, 0])
	y_lookup = np.interp(z_lookup, z_vals, pts_np[:, 1])
	lookup_np = np.stack([x_lookup, y_lookup], axis=1).astype(np.float32)

	points = torch.from_numpy(pts_np.astype(np.float32)).to(device=device)
	lookup = torch.from_numpy(lookup_np).to(device=device)
	print(f"[fit_data] umbilicus: {path.name} control_points={points.shape[0]} "
		  f"lookup={lookup.shape[0]} z0={z0:.0f} step={z_step:.0f}", flush=True)
	return points, lookup, float(z0), float(z_step)


def _maybe_load_umbilicus_lookup(
	vol: LasagnaVolume,
	*,
	device: torch.device,
	require_umbilicus: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, float, float]:
	"""Load umbilicus metadata when present, or when explicitly required."""
	if vol.umbilicus_json or require_umbilicus:
		return _load_umbilicus_lookup(vol, device=device)
	return None, None, 0.0, 1000.0


def load_3d_for_model(
	*, path: str, device: torch.device, model: object,
	blur_sigma: float = 0.0,
	erode_valid_mask: int = 0,
	cuda_gridsample: bool = True,
	skip_channels: set[str] | None = None,
	require_umbilicus: bool = False,
) -> FitData3D:
	"""Load 3D data auto-cropped around model mesh bbox. Optionally blurs."""
	with torch.no_grad():
		xyz = model._grid_xyz()
		mesh_bbox = (xyz[..., 0].min().item(), xyz[..., 1].min().item(), xyz[..., 2].min().item(),
					 xyz[..., 0].max().item(), xyz[..., 1].max().item(), xyz[..., 2].max().item())
	print(f"[fit_data] mesh bbox: "
		  f"min=({mesh_bbox[0]:.0f},{mesh_bbox[1]:.0f},{mesh_bbox[2]:.0f}) "
		  f"max=({mesh_bbox[3]:.0f},{mesh_bbox[4]:.0f},{mesh_bbox[5]:.0f})", flush=True)
	prep = get_preprocessed_params(path)
	crop = auto_crop_for_mesh(mesh_bbox, prep["volume_extent_fullres"])
	print(f"[fit_data] auto-crop: x={crop[0]} y={crop[1]} z={crop[2]} "
		  f"w={crop[3]} h={crop[4]} d={crop[5]}", flush=True)
	data = load_3d(path=path, device=device, crop=crop, cuda_gridsample=cuda_gridsample,
				  skip_channels=skip_channels, require_umbilicus=require_umbilicus)
	if blur_sigma > 0:
		blur_3d(data, sigma=blur_sigma)
		print(f"[fit_data] blurred data sigma={blur_sigma}", flush=True)
	if erode_valid_mask > 0:
		erode_grad_mag(data, radius=erode_valid_mask)
		print(f"[fit_data] eroded valid mask by {erode_valid_mask} voxels", flush=True)
	return data


def _blur_normals_tensor(data: FitData3D, _blur_separable) -> None:
	"""Smooth nx/ny in-place using sign-invariant outer-product tensor representation."""
	nx_t = data.nx
	ny_t = data.ny
	if nx_t is None or ny_t is None:
		return

	Z, Y, X = nx_t.shape[2], nx_t.shape[3], nx_t.shape[4]
	dev = nx_t.device

	def _decode(t, zi, ze):
		return (t[:, :, zi:ze].float() - 128.0) / 127.0

	def _blur_product_to_cpu(chunk_fn):
		"""Build product volume from uint8 chunks, blur on GPU, return float16 on CPU."""
		vol = torch.empty(1, 1, Z, Y, X, dtype=torch.float32, device=dev)
		for zi in range(0, Z, 16):
			ze = min(zi + 16, Z)
			vol[:, :, zi:ze] = chunk_fn(zi, ze)
		_blur_separable(vol)
		result = vol.half().cpu()
		del vol
		return result

	def _nz(zi, ze):
		nx_c = _decode(nx_t, zi, ze)
		ny_c = _decode(ny_t, zi, ze)
		return torch.sqrt((1.0 - nx_c * nx_c - ny_c * ny_c).clamp(min=0.0))

	# Compute and blur 6 outer-product tensor components one at a time.
	# Products are built from uint8 in chunks (no full float32 decoded volumes).
	# Each blurred result is stored as float16 on CPU to free GPU memory.
	xx = _blur_product_to_cpu(lambda zi, ze: _decode(nx_t, zi, ze) ** 2)
	xy = _blur_product_to_cpu(lambda zi, ze: _decode(nx_t, zi, ze) * _decode(ny_t, zi, ze))
	yy = _blur_product_to_cpu(lambda zi, ze: _decode(ny_t, zi, ze) ** 2)
	xz = _blur_product_to_cpu(lambda zi, ze: _decode(nx_t, zi, ze) * _nz(zi, ze))
	yz = _blur_product_to_cpu(lambda zi, ze: _decode(ny_t, zi, ze) * _nz(zi, ze))
	zz = _blur_product_to_cpu(lambda zi, ze: _nz(zi, ze) ** 2)

	# Extract dominant eigenvector per Z-slice via power iteration.
	# Avoids cuSOLVER eigh which has huge workspace / internal errors for large batches.
	for zi in range(Z):
		# Load tensor components from CPU to GPU as float32
		c0 = torch.stack([xx[0, 0, zi].reshape(-1), xy[0, 0, zi].reshape(-1), xz[0, 0, zi].reshape(-1)], dim=-1).to(dev, dtype=torch.float32)
		c1 = torch.stack([xy[0, 0, zi].reshape(-1), yy[0, 0, zi].reshape(-1), yz[0, 0, zi].reshape(-1)], dim=-1).to(dev, dtype=torch.float32)
		c2 = torch.stack([xz[0, 0, zi].reshape(-1), yz[0, 0, zi].reshape(-1), zz[0, 0, zi].reshape(-1)], dim=-1).to(dev, dtype=torch.float32)
		# Power iteration: v ← M v / |M v|, 8 iters converges for 3x3 with separated eigenvalues
		v = c0  # (N, 3) — initialize with first column
		for _ in range(8):
			Mv = v[:, 0:1] * c0 + v[:, 1:2] * c1 + v[:, 2:3] * c2  # (N, 3)
			v = Mv / (Mv.norm(dim=-1, keepdim=True) + 1e-12)
		# Hemisphere convention: flip if nz < 0
		flip = (v[:, 2] < 0).unsqueeze(-1)
		v = torch.where(flip, -v, v)
		# Re-encode to uint8 directly into data tensors
		nx_t[0, 0, zi] = (v[:, 0].view(Y, X) * 127.0 + 128.0).round().clamp(0, 255).to(torch.uint8)
		ny_t[0, 0, zi] = (v[:, 1].view(Y, X) * 127.0 + 128.0).round().clamp(0, 255).to(torch.uint8)


def blur_3d(data: FitData3D, sigma: float) -> None:
	"""Apply separable 3D Gaussian blur in-place to all uint8 data channels."""
	radius = int(math.ceil(2 * sigma))
	ks = 2 * radius + 1
	# 1D Gaussian kernel
	x = torch.arange(ks, dtype=torch.float32, device=data.cos.device) - radius
	k1d = torch.exp(-0.5 * (x / sigma) ** 2)
	k1d = k1d / k1d.sum()

	def _blur_separable(t: torch.Tensor) -> torch.Tensor:
		"""Separable 3D Gaussian blur with chunked conv3d to limit peak memory."""
		v = t  # (1, 1, Z, Y, X) float32 — modified in-place
		Z, Y, X = v.shape[2], v.shape[3], v.shape[4]
		kz = k1d.view(1, 1, ks, 1, 1)
		ky = k1d.view(1, 1, 1, ks, 1)
		kx = k1d.view(1, 1, 1, 1, ks)
		# Z-blur: iterate over Y-chunks (each Y-row is independent along Z)
		for yi in range(0, Y, 64):
			ye = min(yi + 64, Y)
			s = v[:, :, :, yi:ye, :].contiguous()
			s = F.conv3d(F.pad(s, (0, 0, 0, 0, radius, radius), mode='reflect'), kz)
			v[:, :, :, yi:ye, :] = s
		# Y+X blur: iterate over Z-chunks (Y and X kernels don't cross Z)
		for zi in range(0, Z, 16):
			ze = min(zi + 16, Z)
			s = v[:, :, zi:ze, :, :].contiguous()
			s = F.conv3d(F.pad(s, (0, 0, radius, radius, 0, 0), mode='reflect'), ky)
			s = F.conv3d(F.pad(s, (radius, radius, 0, 0, 0, 0), mode='reflect'), kx)
			v[:, :, zi:ze, :, :] = s
		return v

	def _blur_to_u8(src_u8: torch.Tensor) -> None:
		"""Blur float copy of src_u8 in-place and write back as uint8."""
		blurred = _blur_separable(src_u8.float())
		blurred.round_().clamp_(0, 255)
		Z = blurred.shape[2]
		for zi in range(0, Z, 16):
			ze = min(zi + 16, Z)
			src_u8[:, :, zi:ze] = blurred[:, :, zi:ze].byte()
		del blurred

	# Blur scalar channels
	t_cos = data.cos
	if t_cos is not None:
		_blur_to_u8(t_cos)

	t_gm = data.grad_mag
	if t_gm is not None:
		# grad_mag == 0 encodes invalid voxels; save mask before blur (uint8 to save memory)
		invalid_u8 = (t_gm == 0).byte()
		_blur_to_u8(t_gm)
		# Dilate invalid region by blur radius, chunked along Z to limit memory
		Z = t_gm.shape[2]
		for zi in range(0, Z, 16):
			ze = min(zi + 16, Z)
			z0 = max(zi - radius, 0)
			z1 = min(ze + radius, Z)
			chunk_f = invalid_u8[:, :, z0:z1].float()
			dilated = F.max_pool3d(chunk_f, kernel_size=ks, stride=1, padding=radius)
			out_start = zi - z0
			out_end = out_start + (ze - zi)
			t_gm[:, :, zi:ze][dilated[:, :, out_start:out_end] > 0.5] = 0
		del invalid_u8

	# Blur normals with sign-invariant tensor method
	_blur_normals_tensor(data, _blur_separable)


def get_preprocessed_params(path: str) -> dict:
	"""Probe .lasagna.json metadata for scaledown and volume extent.

	Returns dict with keys 'scaledown', 'volume_extent_fullres', 'source_to_base'.
	volume_extent_fullres is in base (VC3D) coordinates.
	scaledown is the finest channel scaledown relative to source volume.
	"""
	vol = LasagnaVolume.load(path)
	if not vol.groups:
		raise ValueError(f"no groups in {path}")
	s2b = vol.source_to_base
	min_sd = min(g.sd_fac for g in vol.groups.values())

	def _params_from_shape(*, scaledown: int, shape_zyx: tuple[int, int, int]) -> dict:
		Z, Y, X = (int(v) for v in shape_zyx)
		return {
			"scaledown": float(scaledown),
			"base_shape_zyx": (int(Z), int(Y), int(X)),
			"volume_extent_fullres": (
				int(X * s2b),
				int(Y * s2b),
				int(Z * s2b),
			),
			"source_to_base": s2b,
			"init_shell_dir": (
				str(vol.init_shell_dir_abs_path())
				if vol.init_shell_dir
				else None
			),
		}

	if vol.base_shape_zyx is not None:
		return _params_from_shape(scaledown=min_sd, shape_zyx=vol.base_shape_zyx)

	# Legacy manifests without base_shape_zyx need one zarr open to infer extent.
	# This is a fallback only; modern manifests do not validate data at startup.
	last_exc: Exception | None = None
	for group_name, g in sorted(vol.groups.items(), key=lambda item: item[1].sd_fac):
		try:
			zarr_path = resolve_streaming_zarr_source(vol, g).zarr_path
			zsrc = open_zarr(zarr_path)
			shape = tuple(int(v) for v in zsrc.shape)
			Z, Y, X, _is_3d = _validate_group_zarr_shape(
				vol=vol,
				group_name=group_name,
				group=g,
				zarr_path=zarr_path,
				shape=shape,
				attrs=lambda: getattr(zsrc, "attrs", None),
			)
			return _params_from_shape(
				scaledown=g.sd_fac,
				shape_zyx=(Z * g.sd_fac, Y * g.sd_fac, X * g.sd_fac),
			)
		except Exception as exc:
			last_exc = exc
			continue
	# Name the last group's error here too: when this is printed as the final
	# traceback line, the layout or shape mismatch that caused it stays visible.
	raise ValueError(f"could not open any zarr group from {path}: {last_exc}") from last_exc


def load_3d(
	*,
	path: str,
	device: torch.device,
	crop: tuple[int, int, int, int, int, int] | None = None,
	cuda_gridsample: bool = True,
	skip_channels: set[str] | None = None,
	require_umbilicus: bool = False,
) -> FitData3D:
	"""Load 3D sub-volume from .lasagna.json manifest.

	crop: (x0, y0, z0, w, h, d) in base-coord voxels, or None for full volume.
	skip_channels: channel names to skip (set to None instead of loading).
	"""
	vol = LasagnaVolume.load(path, require_umbilicus=require_umbilicus)
	# Effective decode scale: encode_scale / factor
	# Higher factor → larger decoded grad_mag values
	gmag_enc = vol.grad_mag_encode_scale / vol.grad_mag_factor
	s2b = vol.source_to_base
	umb_pts, umb_lookup, umb_z0, umb_z_step = _maybe_load_umbilicus_lookup(
		vol,
		device=device,
		require_umbilicus=require_umbilicus,
	)
	_skip = skip_channels or set()

	# Resolve which channels are available
	all_ch = vol.all_channels()
	req = [ch for ch in ["cos", "grad_mag", "nx", "ny"] if ch not in _skip]
	miss = [k for k in req if k not in all_ch]
	if miss:
		raise ValueError(f"lasagna volume missing required channels: {miss}; available={all_ch}")

	def _read_channel(name: str) -> torch.Tensor:
		"""Read a single channel from its group zarr.

		Supports both 3D (Z,Y,X) OME-Zarr level arrays and legacy
		4D (C,Z,Y,X) zarr arrays.
		"""
		group, ch_idx = vol.channel_group(name)
		zarr_path = str(vol.path.parent / group.zarr_path)
		zsrc = open_zarr(zarr_path)
		shape = tuple(int(v) for v in zsrc.shape)
		Z_all, Y_all, X_all, is_3d = _validate_group_zarr_shape(
			vol=vol,
			group_name=next((group_name for group_name, g in vol.groups.items() if g is group), name),
			group=group,
			zarr_path=zarr_path,
			shape=shape,
			attrs=lambda: getattr(zsrc, "attrs", None),
		)

		# Full base-to-zarr factor: crop is in base coords
		ds_i = int(round(group.sd_fac * s2b))

		if crop is not None:
			x0, y0, z0, cw, ch, cd = (int(v) for v in crop)
			x0v = max(0, x0 // ds_i)
			y0v = max(0, y0 // ds_i)
			z0v = max(0, z0 // ds_i)
			x1v = min(X_all, (x0 + cw + ds_i - 1) // ds_i)
			y1v = min(Y_all, (y0 + ch + ds_i - 1) // ds_i)
			z1v = min(Z_all, (z0 + cd + ds_i - 1) // ds_i)
		else:
			x0v, y0v, z0v = 0, 0, 0
			x1v, y1v, z1v = X_all, Y_all, Z_all

		print(f"[fit_data] read {name} from {group.zarr_path} ch_idx={ch_idx} "
			  f"ds_base={ds_i} (sd_fac={group.sd_fac}*s2b={s2b}) shape={shape} "
			  f"z=[{z0v}:{z1v}] y=[{y0v}:{y1v}] x=[{x0v}:{x1v}]", flush=True)

		if is_3d:
			a = np.asarray(zsrc[z0v:z1v, y0v:y1v, x0v:x1v])
		else:
			a = np.asarray(zsrc[ch_idx, z0v:z1v, y0v:y1v, x0v:x1v])
		t = torch.from_numpy(a).to(device=device, dtype=torch.uint8)
		return t.unsqueeze(0).unsqueeze(0)  # (1, 1, Z, Y, X)

	cos_t = None if "cos" in _skip else _read_channel("cos")
	mag_t = _read_channel("grad_mag")
	nx_t = _read_channel("nx")
	ny_t = _read_channel("ny")
	pred_dt_t = None if ("pred_dt" in _skip or "pred_dt" not in all_ch) else _read_channel("pred_dt")
	nvalid_t = None if ("normal_valid" in _skip or "normal_valid" not in all_ch) else _read_channel("normal_valid")

	# Build per-channel spacing in base (VC3D) coordinates.
	# spacing = channel_scaledown * source_to_base  (base voxels per zarr voxel)
	# Primary spacing always from grad_mag (always loaded, matches size())
	gm_group, _ = vol.channel_group("grad_mag")
	primary_sd = float(gm_group.sd_fac) * s2b
	primary_spacing = (primary_sd, primary_sd, primary_sd)

	channel_spacing: dict[str, tuple[float, float, float]] = {}
	loaded_channel_names = [
		name for name, tensor in [
			("cos", cos_t),
			("grad_mag", mag_t),
			("nx", nx_t),
			("ny", ny_t),
			("pred_dt", pred_dt_t),
			("normal_valid", nvalid_t),
		]
		if tensor is not None
	]
	for name in loaded_channel_names:
		g, _ = vol.channel_group(name)
		sd = float(g.sd_fac) * s2b
		channel_spacing[name] = (sd, sd, sd)

	# Origin in base (VC3D) coords
	if crop is not None:
		x0, y0, z0 = (int(v) for v in crop[:3])
		# Align to finest resolution grid (in base coords)
		finest_sd = min(g.sd_fac for g in vol.groups.values())
		base_step = finest_sd * s2b
		origin_fullres = (
			float(int(x0 / base_step) * base_step),
			float(int(y0 / base_step) * base_step),
			float(int(z0 / base_step) * base_step),
		)
	else:
		origin_fullres = (0.0, 0.0, 0.0)

	print(f"[fit_data] load_3d: origin={origin_fullres} primary_spacing={primary_spacing} "
		  f"source_to_base={s2b}", flush=True)

	return FitData3D(
		cos=cos_t,
		grad_mag=mag_t,
		nx=nx_t,
		ny=ny_t,
		pred_dt=pred_dt_t,
		normal_valid=nvalid_t,
		corr_points=None,
		winding_volume=None,
		origin_fullres=origin_fullres,
		spacing=primary_spacing,
		channel_spacing=channel_spacing,
		source_to_base=vol.source_to_base,
		grad_mag_scale=gmag_enc,
		cuda_gridsample=cuda_gridsample,
		umbilicus_points=umb_pts,
		umbilicus_xy_lookup=umb_lookup,
		umbilicus_z0=umb_z0,
		umbilicus_z_step=umb_z_step,
	)


def load_3d_streaming(
	*,
	path: str,
	device: torch.device,
	skip_channels: set[str] | None = None,
	require_umbilicus: bool = False,
) -> FitData3D:
	"""Load .lasagna.json as sparse streaming cache — no upfront data load.

	Chunks are loaded on demand via prefetch/sync. The returned FitData3D has
	dense channel tensors set to None and sparse_caches populated instead.
	"""
	from sparse_cache import READER_MEMORY_CACHE_BYTES, SparseChunkGroupCache
	from sparse_pool_cache import POOLED_READER_MEMORY_CACHE_BYTES, PooledChunkGroupCache

	vol = LasagnaVolume.load(path, require_umbilicus=require_umbilicus)
	gmag_enc = vol.grad_mag_encode_scale / vol.grad_mag_factor
	s2b = vol.source_to_base
	umb_pts, umb_lookup, umb_z0, umb_z_step = _maybe_load_umbilicus_lookup(
		vol,
		device=device,
		require_umbilicus=require_umbilicus,
	)
	_skip = skip_channels or set()

	# Build sparse caches per group
	sparse_caches: dict[str, SparseChunkGroupCache | PooledChunkGroupCache] = {}
	channel_spacing: dict[str, tuple[float, float, float]] = {}

	# Track finest scaledown for origin alignment
	finest_sd = min(g.sd_fac for g in vol.groups.values())
	# Track primary spacing (from grad_mag group)
	primary_spacing: tuple[float, float, float] | None = None
	# Track vol size for the size property (use finest resolution)
	vol_size: tuple[int, int, int] | None = None

	for group_name, group in vol.groups.items():
		# Filter out skipped channels
		channels = [ch for ch in group.channels if ch not in _skip]
		if not channels:
			continue

		source = resolve_streaming_zarr_source(vol, group)
		zarr_path = source.zarr_path
		# Off CUDA the pooled cache keeps every chunk in host memory already, so the reader's
		# decoded-chunk cache only has to serve halo re-reads between syncs.
		memory_cache = READER_MEMORY_CACHE_BYTES if torch.device(device).type == "cuda" else POOLED_READER_MEMORY_CACHE_BYTES
		reader = open_zarr(zarr_path, memory_cache=memory_cache)
		shape = tuple(int(v) for v in reader.shape)
		Z, Y, X, is_3d = _validate_group_zarr_shape(
			vol=vol,
			group_name=group_name,
			group=group,
			zarr_path=zarr_path,
			shape=shape,
			attrs=lambda: getattr(reader, "attrs", None),
		)

		# Build channel index mapping
		channel_indices: dict[str, int] = {}
		for ch in channels:
			ch_idx = group.channels.index(ch)
			channel_indices[ch] = ch_idx

		# CUDA (ROCm included) keeps its device-pointer cache and .cu kernels; every
		# other device (CPU, MPS) gets the pooled cache with torch-op/Metal samplers.
		cache_cls = SparseChunkGroupCache if torch.device(device).type == "cuda" else PooledChunkGroupCache
		cache = cache_cls(
			channels=channels,
			reader=reader,
			vol_shape_zyx=(Z, Y, X),
			channel_indices=channel_indices,
			is_3d_zarr=is_3d,
			device=device,
		)
		sparse_caches[group_name] = cache

		# Per-channel spacing
		sd = float(group.sd_fac) * s2b
		for ch in channels:
			channel_spacing[ch] = (sd, sd, sd)

		# Primary spacing + vol size from grad_mag (matches old size property)
		if "grad_mag" in channels:
			primary_spacing = (sd, sd, sd)
			vol_size = (Z, Y, X)

	if primary_spacing is None:
		raise ValueError("grad_mag channel not found in any group")

	# Origin at (0, 0, 0) for streaming — no crop
	origin_fullres = (0.0, 0.0, 0.0)

	print(f"[fit_data] load_3d_streaming: origin={origin_fullres} "
		  f"primary_spacing={primary_spacing} source_to_base={s2b} "
		  f"groups={list(sparse_caches.keys())}", flush=True)

	return FitData3D(
		cos=None,
		grad_mag=None,
		nx=None,
		ny=None,
		pred_dt=None,
		corr_points=None,
		winding_volume=None,
		origin_fullres=origin_fullres,
		spacing=primary_spacing,
		channel_spacing=channel_spacing,
		source_to_base=vol.source_to_base,
		grad_mag_scale=gmag_enc,
		cuda_gridsample=True,
		sparse_caches=sparse_caches,
		_vol_size=vol_size,
		umbilicus_points=umb_pts,
		umbilicus_xy_lookup=umb_lookup,
		umbilicus_z0=umb_z0,
		umbilicus_z_step=umb_z_step,
	)
