"""download_model_weights must pick the highest epoch, not the first name in alphabetical order.
The S3 listing and the Hugging Face snapshot are replaced by fakes; no network is used."""

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import entrypoint  # noqa: E402


class _FakeStore:
    def __init__(self, names):
        self._names = names

    def keys(self, prefix):
        return [prefix + n for n in self._names]

    def read_file(self, key, out):
        with open(out, "wb") as f:
            f.write(b"x")
        return True


def _from_s3(monkeypatch, tmp_path, names):
    monkeypatch.setattr(entrypoint, "s3_bucket", lambda bucket: _FakeStore(names))
    return os.path.basename(entrypoint.download_model_weights("m", str(tmp_path / "dest")))


def _from_hf(monkeypatch, tmp_path, names, revision="r1"):
    def no_s3(bucket):
        raise RuntimeError("no s3")

    def snapshot(repo_id, cache_dir, **kwargs):
        local_dir = os.path.join(cache_dir, "snapshots", revision)
        os.makedirs(local_dir, exist_ok=True)
        for n in names:
            with open(os.path.join(local_dir, n), "wb") as f:
                f.write(b"x")
        return local_dir

    monkeypatch.setattr(entrypoint, "s3_bucket", no_s3)
    monkeypatch.setattr(entrypoint, "snapshot_download", snapshot)
    return os.path.basename(entrypoint.download_model_weights("m", str(tmp_path / "dest")))


BRANCHES = [_from_s3, _from_hf]


@pytest.mark.parametrize("branch", BRANCHES)
def test_highest_epoch_is_chosen(branch, monkeypatch, tmp_path):
    names = ["epoch=13.ckpt", "epoch=9.ckpt", "last.ckpt"]
    assert branch(monkeypatch, tmp_path, names) == "epoch=13.ckpt"


@pytest.mark.parametrize("branch", BRANCHES)
def test_epoch_with_val_loss_in_the_name(branch, monkeypatch, tmp_path):
    names = ["epoch=9-val_loss=0.31.ckpt", "epoch=13-val_loss=0.42.ckpt", "epoch=2-val_loss=0.90.ckpt"]
    assert branch(monkeypatch, tmp_path, names) == "epoch=13-val_loss=0.42.ckpt"


@pytest.mark.parametrize("branch", BRANCHES)
def test_extension_order_is_unchanged(branch, monkeypatch, tmp_path):
    assert branch(monkeypatch, tmp_path, ["a.pt", "b.ckpt", "c.bin"]) == "b.ckpt"


@pytest.mark.parametrize("branch", BRANCHES)
@pytest.mark.parametrize(
    "names,expected",
    [
        (["epoch=2.ckpt", "epoch=9.ckpt"], "epoch=9.ckpt"),
        (["epoch=11.ckpt", "epoch=12.ckpt", "epoch=10.ckpt"], "epoch=12.ckpt"),
        (["epoch=2-val_loss=0.90.ckpt", "epoch=9-val_loss=0.31.ckpt"], "epoch=9-val_loss=0.31.ckpt"),
    ],
)
def test_highest_epoch_when_names_have_the_same_width(branch, names, expected, monkeypatch, tmp_path):
    assert branch(monkeypatch, tmp_path, names) == expected


def test_hf_ignores_weights_from_an_earlier_revision(monkeypatch, tmp_path):
    _from_hf(monkeypatch, tmp_path, ["epoch=9.ckpt"], revision="r1")
    assert _from_hf(monkeypatch, tmp_path, ["epoch=2.ckpt"], revision="r2") == "epoch=2.ckpt"
