"""Vesuvius-Lasagna: CleanScan, Global Multi-Sheet Numbering, and Bijective ARAP Unrolling."""
from __future__ import annotations

__version__ = "0.2.0+villa.1"

from .volume_sampler import VolumeSampler, detect_best_backend

__all__ = ["__version__", "VolumeSampler", "detect_best_backend"]
