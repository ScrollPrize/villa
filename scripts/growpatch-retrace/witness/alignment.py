"""Post-lock orientation sensitivity on CT and manual ID occupancy, without sheet names."""

import argparse
from pathlib import Path
import numpy as np

from growpatch_retrace.orient import trials
from order import experiment as exp
from study.sources import DIR, Cache, array, read
from . import audit


def inspect(name, ct, ids):
    if ct.shape != (256, 256, 256) or ids.shape != ct.shape:
        raise ValueError("expected registered 256-cubes")
    fg = (ids > 0).astype("u1")
    for side in (0, 1):
        rng = np.random.default_rng(4247 + side)
        ix = rng.choice(128 * 256 * 256, 65536, replace=False)
        p = np.array(np.unravel_index(ix, (128, 256, 256)))
        p[0] += 128 * side
        result = trials(fg, p, ct[tuple(p)])
        if len(result) != 48:
            raise ValueError("incomplete orientation test")
        high, order, flips = result[0]
        runner = result[1][0]
        direct = order == (0, 1, 2) and not any(flips)
        yield dict(case=name, half=side, best=f"{high:.9f}", runner=f"{runner:.9f}",
                   margin=f"{high-runner:.9f}", direct=int(direct),
                   clear=int(direct and high >= 0.30 and high - runner >= 0.15))


def run(get, dest):
    audit.verify_digest(audit.EVIDENCE, audit.HERE / "FORECAST.sha256")
    bank = read(DIR / "inputs.json")
    labels = read(DIR / "labels.json")
    rows = []
    if len(bank) != 74:
        raise ValueError("inventory")
    for name, entry in sorted(bank.items()):
        origin = np.asarray(entry["origin_xyz"])
        a = array(get, name, "ct", entry["ct"], origin)
        ids = array(get, name, "truth", labels[name]["truth"], origin)
        result = list(inspect(name, a, ids))
        if not all(r["clear"] for r in result):
            print("check", result)
        rows.extend(result)
    print(exp.write(dest, rows))
    print("halves", len(rows), "direct", sum(r["direct"] for r in rows),
          "clear", sum(r["clear"] for r in rows))


def main(get=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--cache", type=Path, required=get is None)
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    run(Cache(args.cache, args.download) if get is None else get, args.output)


if __name__ == "__main__":
    main()
