from __future__ import annotations

import torch

import model as fit_model

_mask_zero_normals: bool = False
# A sample counts as backed by source normals when voxels with a normal carry at least 254.5 / 255
# (99.8 %) of its interpolation weight; the byte of slack absorbs the streaming sampler's rounding.
_NORMAL_VALID_MIN: float = 254.5 / 255.0


def set_mask_zero_normals(enabled: bool) -> None:
	global _mask_zero_normals
	_mask_zero_normals = enabled


def mask_zero_normals_enabled() -> bool:
	return _mask_zero_normals


def _vertex_normals(xyz_lr: torch.Tensor) -> torch.Tensor:
	"""Compute unit vertex normals from quad mesh grid.

	Central differences for interior vertices, one-sided for edges.
	xyz_lr: (D, Hm, Wm, 3) -> normals: (D, Hm, Wm, 3)
	"""
	# h-direction tangent
	dh = torch.cat([
		xyz_lr[:, 1:2, :, :] - xyz_lr[:, 0:1, :, :],
		xyz_lr[:, 2:, :, :] - xyz_lr[:, :-2, :, :],
		xyz_lr[:, -1:, :, :] - xyz_lr[:, -2:-1, :, :],
	], dim=1)
	# w-direction tangent
	dw = torch.cat([
		xyz_lr[:, :, 1:2, :] - xyz_lr[:, :, 0:1, :],
		xyz_lr[:, :, 2:, :] - xyz_lr[:, :, :-2, :],
		xyz_lr[:, :, -1:, :] - xyz_lr[:, :, -2:-1, :],
	], dim=2)
	n = torch.cross(dh, dw, dim=-1)
	return n * torch.rsqrt((n * n).sum(dim=-1, keepdim=True) + 1e-12)


def normal_loss_maps(*, res: fit_model.FitResult3D) -> tuple[torch.Tensor, torch.Tensor]:
	"""Compare per-vertex mesh normal to stored data normal.

	Vertex normals: central differences interior, one-sided at edges.
	Data normal is hemisphere-encoded (nx, ny); nz = sqrt(1 - nx² - ny²).

	Loss: 1 - dot²(vertex_normal, data_normal).
	Mask: grad_mag > 0 at vertex positions.

	Returns (lm, mask) both of shape (D, 1, Hm, Wm).
	"""
	normal = _vertex_normals(res.xyz_lr)  # (D, Hm, Wm, 3)

	# GT normals from lasagna volume (pre-computed in forward pass)
	target = res.gt_normal_lr  # (D, Hm, Wm, 3) or None
	if target is None:
		D, Hm, Wm, _ = res.xyz_lr.shape
		return (torch.zeros(D, 1, Hm, Wm, device=res.xyz_lr.device),
				(torch.zeros(D, 1, Hm, Wm, device=res.xyz_lr.device) > 0).to(dtype=torch.float32))

	# Loss: 1 - dot² = sin²(θ), sign-invariant
	dot = (normal * target).sum(dim=-1)
	lm = 1.0 - dot * dot

	# Mask: grad_mag > 0
	mask = res.mask_lr.squeeze(1) > 0.0
	if _mask_zero_normals:
		valid = getattr(res, "normal_valid_lr", None)
		if valid is not None:
			# the volume says where the source had normals (labels_to_lasagna_normals.py)
			mask = mask & (valid.squeeze(1) >= _NORMAL_VALID_MIN)
		else:
			# older volumes: only the stored pair is left, and (0, 0) is both "missing" and "along z"
			mask = mask & ((target[..., 0] != 0.0) | (target[..., 1] != 0.0))
	mask = mask.to(dtype=normal.dtype)

	return lm.unsqueeze(1), mask.unsqueeze(1)


def normal_loss(*, res: fit_model.FitResult3D) -> tuple[torch.Tensor, tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
	"""Normal direction loss: mesh normal vs stored data normal."""
	lm, mask = normal_loss_maps(res=res)
	wsum = mask.sum()
	if float(wsum.detach().cpu()) > 0.0:
		loss = (lm * mask).sum() / wsum
	elif _mask_zero_normals:
		loss = (lm * mask).sum()
	else:
		loss = lm.mean()
	return loss, (lm,), (mask,)
