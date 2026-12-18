"""Remote flat inference fetches each source chunk once and writes the same TIFFs."""

from __future__ import annotations

from collections import Counter
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading

import numpy as np
import pytest
import tifffile
import torch
from vc_reader.reader import ZarrWriter

from vesuvius.ink_detection.config import InkConfig
from vesuvius.ink_detection.inference.infer import (
    DEFAULT_NUM_WORKERS,
    REMOTE_CHUNK_CACHE_BYTES,
    main,
    parse_args,
    resolve_patch_loading,
)
from vesuvius.ink_detection.models.model import make_model

from .helpers import config_mapping


def test_remote_input_without_loader_flags_reads_on_threads_through_one_cache():
    url = "https://example.org/surface.zarr"
    remote = resolve_patch_loading(parse_args([]), url)
    assert (remote.num_workers, remote.loader_threads, remote.chunk_cache_size) == (
        0,
        DEFAULT_NUM_WORKERS,
        0,
    )
    assert remote.memory_cache.max_bytes == REMOTE_CHUNK_CACHE_BYTES

    local = resolve_patch_loading(parse_args([]), Path("surface.zarr"))
    assert (local.num_workers, local.loader_threads, local.chunk_cache_size) == (
        DEFAULT_NUM_WORKERS,
        0,
        0,
    )
    assert local.memory_cache is None

    for flags, expected in (
        (["--num-workers", "2"], (2, 0, 0)),
        (["--loader-threads", "3"], (DEFAULT_NUM_WORKERS, 3, 0)),
        (["--chunk-cache-size", "64"], (DEFAULT_NUM_WORKERS, 0, 64)),
    ):
        explicit = resolve_patch_loading(parse_args(flags), url)
        assert (
            explicit.num_workers,
            explicit.loader_threads,
            explicit.chunk_cache_size,
        ) == expected
        assert explicit.memory_cache is None


@pytest.fixture
def served_surface(tmp_path):
    """A 3x64x64 uint8 surface volume in 16x16 chunks over HTTP, with GET paths."""

    requests: list[str] = []

    class CountingHandler(SimpleHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            super().do_GET()

        def log_message(self, format, *args):
            pass

    path = tmp_path / "surface.zarr"
    values = np.random.default_rng(0).integers(0, 256, (3, 64, 64), dtype=np.uint8)
    ZarrWriter.create(
        path, shape=values.shape, chunks=(3, 16, 16), dtype="u1", version=2
    )[:] = values
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), partial(CountingHandler, directory=str(tmp_path))
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/surface.zarr", path, requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


def test_remote_flat_inference_fetches_each_chunk_once_with_identical_tiffs(
    tmp_path, served_surface
):
    url, local_path, requests = served_surface
    torch.manual_seed(0)
    mapping = config_mapping("vesuvius_unet_2p5d", depth=3, side=16)
    mapping["image_normalization"] = "robust_mad"
    model = make_model(InkConfig.from_mapping(mapping))
    checkpoint = tmp_path / "model.pth"
    torch.save({"config": mapping, "model": model.state_dict()}, checkpoint)

    def run(name, source, *flags):
        requests.clear()
        output = tmp_path / f"{name}.tif"
        assert main(
            [str(source), str(checkpoint), str(output), "--device", "cpu",
             "--no-compile", "--direction", "both", *flags]
        ) == 0
        chunk_gets = Counter(
            path for path in requests if path.rsplit("/", 1)[-1][:1].isdigit()
        )
        images = [tifffile.imread(output), tifffile.imread(tmp_path / f"{name}_reverse.tif")]
        return images, chunk_gets

    reference, _ = run("local", local_path, "--workers", "0")
    uncached, uncached_gets = run("remote_uncached", url, "--workers", "0")
    cached, cached_gets = run("remote_default", url)

    # 7x7 patches of 16 px at stride 8 over 4x4 chunks of 16 px: every patch at
    # an odd multiple of 8 spans two chunks per axis, 100 chunk reads a pass.
    assert sum(uncached_gets.values()) == 2 * 100
    assert len(cached_gets) == 16
    assert set(cached_gets.values()) == {1}
    assert reference[0].std() > 0
    for images in (uncached, cached):
        for image, expected in zip(images, reference):
            np.testing.assert_array_equal(image, expected)
