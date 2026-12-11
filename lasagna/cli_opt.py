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
		help="Drop vertices whose stored normal pair is (nx, ny) = (128, 128) from the normal loss. "
			"labels_to_lasagna_normals.py stores missing normals that way and valid z-axis normals as "
			"(128, 129), so with its output this drops missing normals only. Other zarrs may store "
			"valid z-axis normals as (128, 128); do not use it with those.")
	# device arg is provided by data part for now


def from_args(args: argparse.Namespace) -> OptConfig:
	return OptConfig(
		device=str(args.device),
		snapshot_interval=int(args.snapshot_interval),
		normal_mask_zero=bool(int(getattr(args, "normal_mask_zero", 0))),
	)
