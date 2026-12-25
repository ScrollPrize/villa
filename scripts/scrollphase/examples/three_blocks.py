"""Write three synthetic blocks with independent IDs on each measured side."""

import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from scrollphase.voxel_io import write_nrrd


def example(folder):
    folder = Path(folder)
    folder.mkdir(parents=True)
    n = 64
    z, y, x = np.indices((48, 80, 3 * n))
    depth = y - 3 * np.sin(x / 27) - 0.055 * z
    hit = np.abs((depth - 9.5 + 9) % 18 - 9) < 3.5
    rank = np.floor((depth - 9.5 + 9) / 18).astype(int)
    hit &= (rank >= 0) & (rank < 4)
    g = np.random.default_rng(824)
    ct = np.clip(38 + 143 * hit + g.normal(0, 7, z.shape), 0, 255).astype("u1")
    write_nrrd(folder / "gap.nrrd", ct[:, :, n : 2 * n], (n, 0, 0))
    rows = []
    for i, name, lut in ((0, "left", [11, 31, 12, 70]), (2, "right", [3, 2, 57, 8])):
        s = np.s_[:, :, n * i : n * (i + 1)]
        a = np.where(hit[s], np.array(lut)[np.clip(rank[s], 0, 3)], 0).astype("u2")
        filename = name + ".nrrd"
        write_nrrd(folder / filename, a, (n * i, 0, 0))
        rows.append(dict(name=name, labels=filename))
    info = dict(
        format="scrollphase/gap/1",
        volume_id="simulated-layers",
        voxel_um=7.91,
        method="connected26",
        initial="individual",
        gap="gap.nrrd",
        tiles=rows,
    )
    (folder / "study.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    example(p.parse_args().directory)
