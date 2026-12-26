"""Independent coordinate and point-biserial replay of all orientation alternatives."""

import argparse
from itertools import permutations, product
from pathlib import Path

from . import audit


def table(ct, ids, side):
    import numpy as np
    rng = np.random.default_rng(4247 + side)
    size = 128 * 256 * 256
    ix = rng.choice(size, 65536, replace=False) + side * size
    coords = (ix // 65536, ix // 256 % 256, ix % 256)
    density = ct.reshape(-1)[ix].astype(float)
    delta = density - density.mean()
    sum_squares = delta @ delta
    if not sum_squares:
        raise ValueError("constant CT sample")
    occupied = ids.reshape(-1) > 0
    for order in permutations(range(3)):
        for flips in product((0, 1), repeat=3):
            # Gather directly in flat ZYX, avoiding the transpose in orient.trials.
            linear = sum((255 - p if f else p) * (256 ** (2 - k))
                         for p, f, k in zip(coords, flips, order, strict=True))
            which = occupied[linear]
            n = int(which.sum())
            variance = n * (len(ix)-n) / len(ix)
            rho = delta[which].sum() / (sum_squares * variance)**0.5 if variance else -1.0
            yield "".join(map(str, order)), "".join(map(str, flips)), float(rho)


def check(rows):
    from collections import defaultdict
    grouped = defaultdict(dict)
    for r in rows:
        g = grouped[r["case"], int(r["half"])]
        key = r["axes"], r["flips"]
        rho = float(r["r"])
        audit.require(key not in g and -1 <= rho <= 1, "repeated or invalid orientation")
        g[key] = rho
    top = audit.old.read(audit.EVIDENCE / "alignment.csv")
    expected = set(product(map("".join, permutations("012")), map("".join, product("01", repeat=3))))
    audit.require(len(rows) == 7104 and len(grouped) == len(top) == 148, "transform roster")
    for ref in top:
        g = grouped[ref["case"], int(ref["half"])]
        audit.require(g.keys() == expected, "missing transform")
        ranked = sorted(((v, k) for k, v in g.items()), reverse=True)
        audit.require((ranked[0][1] == ("012", "000")) == bool(int(ref["direct"])), "orientation")
        for (v, _), name in zip(ranked, ("best", "runner")):
            audit.require(abs(v - float(ref[name])) < 5.1e-10, "correlation changed")
    print(len(rows), "checks on", len(grouped), "halves")


def run(output, get):
    from study.sources import DIR, array, read
    from order import experiment
    import numpy as np
    bank = read(DIR / "inputs.json")
    labels = read(DIR / "labels.json")
    rows = []
    for name, entry in sorted(bank.items()):
        origin = np.asarray(entry["origin_xyz"])
        ct = array(get, name, "ct", entry["ct"], origin)
        ids = array(get, name, "truth", labels[name]["truth"], origin)
        for side in (0, 1):
            for axes, flips, value in table(ct, ids, side):
                rows.append(dict(case=name, half=side, axes=axes, flips=flips, r=f"{value:.13f}"))
    check(rows)
    print(experiment.write(output, rows))


def main(get=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path)
    p.add_argument("--cache", type=Path)
    args = p.parse_args()
    if not args.output:
        check(audit.old.read(audit.EVIDENCE / "orientations.csv.gz"))
    else:
        if args.output.suffixes[-2:] != [".csv", ".gz"] or args.output.resolve().is_relative_to(audit.HERE.parent):
            p.error("use an external .csv.gz")
        if get is None:
            from study.sources import Cache
            if not args.cache:
                p.error("supply the local replay cache")
            get = Cache(args.cache)
        run(args.output, get)


if __name__ == "__main__":
    main()
