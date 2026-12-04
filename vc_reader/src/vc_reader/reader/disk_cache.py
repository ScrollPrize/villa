"""The on-disk caches of remote stores.

The native reader finds a cache, checks that it holds the requested array, and
reads and appends to it (``vc_reader/zarr.hpp``). A remote store is immutable to
its readers, so what was read from it is kept and not asked for again.

Every node of a store has one folder, at its URL's own place under a cache
directory, ``<root>/<scheme>/<host or bucket>/<path>/``:

* its chunks, as a zarr v2 array of the decoded chunks, uncompressed or
  (``compress_cache``) losslessly Delta3D-encoded, as its ``.zarray`` says (also
  what vesuvius' ``RemoteChunkedArray`` writes). A chunk the store does not
  have is marked ``<key>.missing``; vesuvius writes those as fill-valued
  chunks, which read the same.
* the store's own files - its Zarr documents and its sidecars (``meta.json``,
  ``metadata.json``) - under ``.vc_reader_source/<name>``, and
  ``.vc_reader_source/<name>.missing`` for one the store does not have.

``refresh=True`` at an open drops what is kept of the store's files and reads
them as published. The entry ``"vc3d"`` in ``cache_dir`` stands for VC3D's
configured remote cache root.
"""

from __future__ import annotations

import os
from pathlib import Path

from .. import _reader

CacheLayer = _reader.CacheLayer
disk_budget = _reader.disk_budget
vc3d_volume_id = _reader.vc3d_volume_id


def vc3d_cache_root() -> Path | None:
    """VC3D's remote cache root, resolved the way VC3D resolves it.

    ``{"version": 1, "root": "/absolute/path"}`` in ``$VC3D_CONFIG_DIR/cache.json``
    (default ``~/.VC3D/cache.json``; malformed raises), created or not; else the first
    that exists of ``[viewer] remote_cache_dir`` in ``VC3D.ini`` beside it,
    ``/volpkgs/remote_cache``, ``/ephemeral/remote_cache`` and ``~/.VC3D/remote_cache``;
    None when none does.
    """
    root = _reader.vc3d_cache_root()
    return Path(root) if root is not None else None


def selected_vc3d_cache_root() -> Path:
    """Where a writer puts VC3D's cache: the first of the order :func:`vc3d_cache_root` searches, existing or not."""
    return Path(_reader.selected_vc3d_cache_root())


def vc3d_config_directory() -> Path:
    """``$VC3D_CONFIG_DIR``, else ``.VC3D`` in the home directory. Nothing is created."""
    return Path(_reader.vc3d_config_directory())


def decoded_cache_path(cache_dir: str | os.PathLike[str], url: str) -> str:
    """``cache_dir/<scheme>/<host or bucket>/<path>``; known public buckets are keyed by their s3:// form.

    That is the layout of vesuvius' ``RemoteChunkedArray`` caches, so they are
    found and reused, and the https and s3 spellings of a URL share one cache.
    """
    return _reader.decoded_cache_path(os.fspath(cache_dir), url)


__all__ = ["CacheLayer", "decoded_cache_path", "disk_budget", "selected_vc3d_cache_root", "vc3d_cache_root", "vc3d_config_directory", "vc3d_volume_id"]
