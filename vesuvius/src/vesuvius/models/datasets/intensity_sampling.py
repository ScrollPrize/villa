"""
Multiprocessing-enabled intensity property computation for normalization.

Re-exports the shared implementation from :mod:`vesuvius.models.datasets.intensity_properties`
so both modules stay in sync without duplicating logic.
"""
from .intensity_properties import (
    compute_intensity_properties_parallel,
    sample_from_zarr_with_progress,
    sample_volume_task,
)

__all__ = [
    "compute_intensity_properties_parallel",
    "sample_from_zarr_with_progress",
    "sample_volume_task",
]
