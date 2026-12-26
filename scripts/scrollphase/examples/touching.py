"""Create an artificial two-sheet contact to test installation and geometry conventions."""

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter


def demo(folder: Path, count: int = 128) -> None:
    folder.mkdir(parents=True, exist_ok=False)
    z, y, x = np.indices((count,) * 3, dtype=np.float32)
    center = count // 2
    delta = x - center
    height = center + 0.19 * delta + 0.08 * (z - center) + 0.0009 * delta**2
    separation = 12.0 - np.clip(delta - 3, 0, 13) * 0.44
    wall = np.minimum(abs(y - height), abs(y - height - separation))
    rng = np.random.default_rng(433)
    gray = 25 + 177 * gaussian_filter((wall <= 3.24).astype("f"), 0.66)
    ct = np.clip(gray + rng.normal(0, 3, gray.shape), 0, 255).astype("u1")
    scores = np.rint(255 * np.exp(-0.5 * (wall / 1.27) ** 2)).astype("u1")
    np.save(folder / "ct.npy", ct)
    np.save(folder / "scores.npy", scores)


def check(folder: Path) -> None:
    """Check the first patch against the generative geometry in XYZ."""
    import tifffile

    files = folder / "surface"
    xyz = np.stack([tifffile.imread(files / f"{k}.tif") for k in "xyz"], -1)
    center = len(xyz) // 2
    np.testing.assert_array_equal(xyz[center, center], [64, 64, 64])
    x, y, z = xyz[(xyz >= 0).all(-1)].T
    dx = x - 64
    expected = 64 + 0.19 * dx + 0.08 * (z - 64) + 0.0009 * dx**2
    err = np.abs(y - expected)
    if len(err) < 0.97 * xyz.shape[0] * xyz.shape[1] or err.max() > 1:
        raise ValueError("synthetic geometry check failed")
    print(
        "Artificial contact check passed.",
        len(x),
        "vertices, max Y error",
        float(err.max()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["make", "check"])
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    (demo if args.action == "make" else check)(args.folder)
