"""vc_tomography: compact helical (extended-FOV) tomography reconstruction.

C++ core with CPU and CUDA kernels; this package exposes them through nanobind.
"""
from . import _core
from ._core import (cuda_available, built_with_cuda, release_pinned_memory, release_device_scratch, flatfield, backproject, FourierFilter, ghbp, ghbp_plan_info,
                    filter_types, filter_margin, filter_describe, apply_filters, roundfft, minus_log, rebalance, ramp_filter, ramp_geometry,
                    RawReader, ScanData, make_scan_data, SliceReconstructor, MosaicCanvas, StripFilter, span_info, ProgressBar, OutputMask, ReferenceMask,
                    BlockCorrelator, RegisteredVolume, resample_affine, add_resampled, zarr_levels, zarr_read,
                    is_remote, set_stream_directory, stream_directory, remote_counts, hide_remote_files,
                    ProjectionCache, set_projection_cache, projection_cache)
from .omezarr import to_uint8

__all__ = ["cuda_available", "built_with_cuda", "release_pinned_memory", "release_device_scratch", "flatfield", "backproject", "FourierFilter", "ghbp", "ghbp_plan_info", "filter_types", "filter_margin", "filter_describe", "apply_filters",
           "roundfft", "minus_log", "rebalance", "ramp_filter", "ramp_geometry", "RawReader", "ScanData", "make_scan_data",
           "SliceReconstructor", "MosaicCanvas", "StripFilter", "ProgressBar", "OutputMask", "ReferenceMask", "BlockCorrelator", "RegisteredVolume",
           "resample_affine", "add_resampled", "zarr_levels", "zarr_read", "to_uint8", "devices",
           "is_remote", "set_stream_directory", "stream_directory", "remote_counts", "hide_remote_files",
           "ProjectionCache", "set_projection_cache", "projection_cache"]
__version__ = "0.1.0"


def devices():
    """Devices usable in this build: ['cpu'] or ['cpu', 'cuda']."""
    return ["cpu", "cuda"] if cuda_available() else ["cpu"]
