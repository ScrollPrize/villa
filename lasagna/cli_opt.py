from __future__ import annotations

import argparse
from dataclasses import dataclass


@dataclass(frozen=True)
class OptConfig:
	device: str
	snapshot_interval: int
	normal_mask_zero: bool


def add_args(p: argparse.ArgumentParser) -> None:
	g = p.add_argument_group("opt")
	g.add_argument("--snapshot-interval", type=int, default=1000)
	g.add_argument("--normal-mask-zero", type=int, default=0,
		help="Drop vertices without a source normal from the normal loss. Uses the normal_valid channel "
			"written by labels_to_lasagna_normals.py (a vertex counts only if voxels with a normal carry at "
			"least 99.8 %% of its sample's interpolation weight). Volumes or manifests without that channel "
			"fall back to dropping stored (nx, ny) = (0, 0), "
			"which also drops valid normals along z.")
	# device arg is provided by data part for now


def from_args(args: argparse.Namespace) -> OptConfig:
	return OptConfig(
		device=str(args.device),
		snapshot_interval=int(args.snapshot_interval),
		normal_mask_zero=bool(int(getattr(args, "normal_mask_zero", 0))),
	)
