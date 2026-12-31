"""Create a touching-sheet simulation and run both installed operators end to end."""

import argparse
import json
from pathlib import Path

import numpy as np
from growpatch_retrace_order import cli as pair
from growpatch_witness import cli
from order.simulate import phantom


def run(dest):
    dest = Path(dest)
    dest.mkdir(parents=True)
    source = dest / "contact.npy"
    result = dest / "comparison"
    out = dest / "inspection"
    np.save(source, phantom(135, False, 5.0, "gap")[0], allow_pickle=False)
    args = ["grow", str(source), str(result), "--seed", "60", "60", "60",
            "--normal", "0", "1", "0", "--tangent", "1", "0", "0",
            "--guide", "0", "0", "1", "--volume-id", "simulated",
            "--voxel-um", "7.91", "--extent", "128"]
    info = pair.build(pair.parser().parse_args(args))
    saved = info["comparison_sha256"]
    rec = cli.build(cli.parser().parse_args(
        [str(source), str(result), str(out), "--expected", saved]))
    print(json.dumps(rec, sort_keys=True))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    run(parser.parse_args().dest)
