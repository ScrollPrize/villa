"""vesuvius.predict --tta_type alternating: each patch runs once, mirrored on the axes where its
index in the patch grid of the whole volume is odd, and its output is mirrored back before blending.

The expected output comes from a plain loop over the grid, one patch at a time.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from vc_reader.reader import ZarrWriter, open_node, open_zarr

from vesuvius.models.run import inference, tta
from vesuvius.models.run.blending import generate_gaussian_map, merge_inference_outputs
from vesuvius.models.run.inference import Inferer, build_parser

PATCH = (8, 8, 8)
VOLUME = (20, 19, 26)
# Patch starts at overlap 0.5. The steps along Y and X are uneven (4, 3, 4 and 4, 3, 4, 3, 4), so
# start // 4 is not the index.
GRID = ([0, 4, 8, 12], [0, 4, 7, 11], [0, 4, 7, 11, 14, 18])
CHUNK = (8, 8, 8)
NUM_CLASSES = 3


class _Net(torch.nn.Module):
    """A small random network, not symmetric under any mirroring; two targets if multi_task."""

    def __init__(self, multi_task: bool = False):
        super().__init__()
        torch.manual_seed(0)
        self.layers = torch.nn.Sequential(
            torch.nn.Conv3d(1, 4, 3, padding=1), torch.nn.ReLU(), torch.nn.Conv3d(4, NUM_CLASSES, 3, padding=1))
        with torch.no_grad():
            for parameter in self.parameters():
                parameter.mul_(3)
        self.multi_task = multi_task
        self.batch_sizes = []

    def forward(self, x):
        self.batch_sizes.append(x.shape[0])
        out = self.layers(x)
        # Not in the order of the targets, so the outputs have to be put in order.
        return {"b": out[:, 2:], "a": out[:, :2]} if self.multi_task else out


@pytest.fixture(scope="module")
def volume() -> np.ndarray:
    data = np.random.default_rng(0).integers(1, 255, VOLUME, dtype=np.uint8)
    data[:12, :8, :12] = 0  # holds whole patches, which are skipped as empty
    return data


@pytest.fixture(scope="module")
def expected(volume: np.ndarray) -> np.ndarray:
    """Blended logits (C, Z, Y, X) of the plain loop."""
    net = _Net()
    gaussian = generate_gaussian_map(PATCH)[0]
    logits = np.zeros((NUM_CLASSES, *VOLUME))
    weights = np.zeros(VOLUME)
    for i, z in enumerate(GRID[0]):
        for j, y in enumerate(GRID[1]):
            for k, x in enumerate(GRID[2]):
                where = (slice(z, z + 8), slice(y, y + 8), slice(x, x + 8))
                patch = volume[where].astype(np.float32)
                if patch.min() == patch.max():
                    continue
                patch = (patch - patch.mean()) / patch.std()
                flip = [axis for axis, index in enumerate((i, j, k)) if index % 2]
                patch = np.flip(patch, flip).copy()
                with torch.inference_mode():
                    out = net(torch.from_numpy(patch)[None, None])[0].numpy()
                out = np.flip(out, [axis + 1 for axis in flip])
                logits[(slice(None), *where)] += out * gaussian
                weights[where] += gaussian
    return logits / (weights + 1e-8)  # normalised as the blend does


def _run(monkeypatch, tmp_path: Path, volume: np.ndarray, *, net=None, targets=None, in_memory=True,
         num_parts=1, batch_size=1, reverse=False, **kwargs) -> np.ndarray:
    """Blended logits (C, Z, Y, X) of a predict run in num_parts parts."""
    net = net or _Net()
    monkeypatch.setattr(inference, "load_model_for_inference", lambda **_: {
        "network": net, "patch_size": PATCH, "num_seg_heads": NUM_CLASSES, "targets": targets})
    source, blended = tmp_path / "volume.zarr", tmp_path / "blended.zarr"
    if not source.exists():
        ZarrWriter.create(str(source), shape=VOLUME, chunks=CHUNK, dtype=np.uint8)[:] = volume

    class ReversedInferer(Inferer):
        def _limit_dataset_patches(self):
            super()._limit_dataset_patches()
            self.dataset.all_positions = self.dataset.all_positions[::-1]
            if self.dataset.non_empty_mask is not None:
                self.dataset.non_empty_mask = self.dataset.non_empty_mask[::-1]

    for part_id in range(num_parts):
        (ReversedInferer if reverse else Inferer)(
            model_path=str(tmp_path / "model"), input_dir=str(source), output_dir=str(tmp_path / "parts"),
            tta_type="alternating", num_parts=num_parts, part_id=part_id, batch_size=batch_size,
            device="cpu", num_dataloader_workers=0, writer_workers=1,
            in_memory_blend={"output_path": str(blended), "chunk_size": CHUNK, "run_id": "test"} if in_memory else None,
            **kwargs,
        )._run_inference()
    if not in_memory:
        merge_inference_outputs(str(tmp_path / "parts"), str(blended), chunk_size=CHUNK, num_workers=1, verbose=False)
    return np.asarray(open_zarr(str(blended))[:])


def _assert_matches(actual: np.ndarray, expected: np.ndarray) -> None:
    # Patch logits and blended logits are both stored as float16.
    np.testing.assert_allclose(actual, expected, rtol=0, atol=0.01)


@pytest.mark.parametrize("num_parts", [1, 3])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("batch_size", [1, 4, 7])
def test_matches_the_reference_loop(monkeypatch, tmp_path, volume, expected, num_parts, reverse, batch_size):
    actual = _run(monkeypatch, tmp_path, volume, num_parts=num_parts, reverse=reverse, batch_size=batch_size)
    _assert_matches(actual, expected)


@pytest.mark.parametrize("num_parts", [1, 3])
def test_written_logits_match_the_reference_loop(monkeypatch, tmp_path, volume, expected, num_parts):
    actual = _run(monkeypatch, tmp_path, volume, in_memory=False, num_parts=num_parts, batch_size=4)
    _assert_matches(actual, expected)
    attrs = dict(open_node(tmp_path / "parts" / "logits_part_0.zarr").attrs)
    assert attrs["tta"] is True and attrs["tta_type"] == "alternating"


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_a_wrong_parity_does_not_match(monkeypatch, tmp_path, volume, expected, axis):
    right = Inferer._patch_grid_index

    def wrong(self):
        grid = right(self)
        grid[axis] = {start: index + 1 for start, index in grid[axis].items()}
        return grid

    monkeypatch.setattr(Inferer, "_patch_grid_index", wrong)
    with pytest.raises(AssertionError):
        _assert_matches(_run(monkeypatch, tmp_path, volume, batch_size=4), expected)


def test_bbox_keeps_the_parity_of_the_full_run(monkeypatch, tmp_path, volume, expected):
    # The first patches that reach this region have odd indices in the grid of the whole volume.
    actual = _run(monkeypatch, tmp_path, volume, bbox=(8, 16, 8, 16, 8, 16), batch_size=4)
    region = (slice(None), slice(8, 16), slice(8, 16), slice(8, 16))
    _assert_matches(actual[region], expected[region])


def test_multi_task_model(monkeypatch, tmp_path, volume, expected):
    targets = {"a": {"out_channels": 2}, "b": {"out_channels": 1}}
    actual = _run(monkeypatch, tmp_path, volume, net=_Net(multi_task=True), targets=targets, batch_size=4)
    _assert_matches(actual, expected)


def test_patches_run_once_and_batches_are_not_split(monkeypatch, tmp_path, volume):
    net = _Net()
    _run(monkeypatch, tmp_path, volume, net=net, batch_size=8, skip_empty_patches=False)
    assert net.batch_sizes == [8] * (4 * 4 * 6 // 8)


def test_2d_patches_are_mirrored_on_their_own_axes():
    torch.manual_seed(0)
    model = torch.nn.Conv2d(1, 2, 3, padding=1)
    inputs = torch.randn(4, 1, 6, 8)
    mirror_axes = [(), (-1,), (-2,), (-2, -1)]
    with torch.inference_mode():
        out = tta.infer_with_tta(model, inputs, "alternating", mirror_axes=mirror_axes)
        for patch, axes, actual in zip(inputs, mirror_axes, out):
            torch.testing.assert_close(actual, model(patch.flip(axes)[None])[0].flip(axes))


@pytest.mark.parametrize("name, config", [
    ("normals", {"out_channels": 3}),
    ("surface_frame", {"out_channels": 3}),
    ("aux", {"out_channels": 3, "task_type": "structure_tensor"}),
])
def test_direction_targets_are_refused_before_any_output(monkeypatch, tmp_path, volume, name, config):
    with pytest.raises(ValueError, match=f"cannot be used with the target.*{name}"):
        _run(monkeypatch, tmp_path, volume, targets={name: config}, in_memory=False)
    assert not list((tmp_path / "parts").iterdir())


def test_mirroring_stays_the_default():
    required = ["--model_path", "m", "--input_dir", "i", "--output_dir", "o"]
    assert build_parser().parse_args(required).tta_type == "mirroring"
    assert build_parser().parse_args([*required, "--tta_type", "alternating"]).tta_type == "alternating"
