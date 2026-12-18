from pathlib import Path

import pytest

from vesuvius.ink_detection.stos.infer import _prediction_file, main


@pytest.mark.parametrize(
    ("selection", "filename"),
    [
        (["--bbox", "0", "0", "0", "8", "8", "8"], "box.npz"),
        (["--tifxyz", "segment"], "surface.npz"),
        (["--tifxyz", "segment"], "surface.tif"),
    ],
)
def test_infer_refuses_existing_prediction_before_loading_model(
    tmp_path: Path, selection: list[str], filename: str
) -> None:
    out = tmp_path / filename
    out.write_bytes(b"previous run")
    args = ["--checkpoint", str(tmp_path / "unused.pt"), "--volume", "unused.zarr", "--out", str(out)]
    with pytest.raises(FileExistsError, match="--overwrite"):
        main([*args, *selection])
    assert out.read_bytes() == b"previous run"


def test_prediction_file_preserves_other_results(tmp_path: Path) -> None:
    out = tmp_path / "pred.npz"
    with pytest.raises(FileExistsError):
        with _prediction_file(out, overwrite=False) as staged:
            staged.write_bytes(b"ours")
            out.write_bytes(b"other run")
    assert out.read_bytes() == b"other run"

    with pytest.raises(OSError, match="write failed"):
        with _prediction_file(out, overwrite=True) as staged:
            staged.write_bytes(b"partial")
            raise OSError("write failed")
    assert out.read_bytes() == b"other run"

    with _prediction_file(out, overwrite=True) as staged:
        staged.write_bytes(b"complete")
    assert out.read_bytes() == b"complete"
    assert list(tmp_path.iterdir()) == [out]
