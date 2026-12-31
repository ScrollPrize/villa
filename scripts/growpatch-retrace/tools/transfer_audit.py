"""Offline, no numerical packages. Audit transfer digests and aggregate by survey."""

from pathlib import Path
import csv, hashlib, itertools, json, math, statistics, sys

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "evidence" / "transfer"
METHODS = ("spline", "peak", "transport", "half", "balance")


def demand(x, *fields):
    if not x:
        raise ValueError(fields)


def close(a, b, *fields):
    demand(math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-10), a, b, fields)


def read(p):
    with p.open() as s:
        return list(csv.DictReader(s))


def obj(p):
    return json.loads(p.read_bytes())


def summarize(folder=E / "measurements", verbose=True):
    panel = obj(ROOT / "span/transfer.json")
    forecasts = E / "forecasts"
    starts = {k: obj(forecasts / (k + ".json")) for k in panel}
    demand(len(starts) == 9)
    for a, b in itertools.combinations(starts.values(), 2):
        if a["scroll"] != b["scroll"]:
            continue
        demand(
            any(
                a["high"][i] < b["low"][i] or b["high"][i] < a["low"][i]
                for i in range(3)
            ),
            "overlap",
            a["key"],
            b["key"],
        )
    data = []
    for name, block in panel.items():
        k = starts[name]
        demand(
            k["key"] == name
            and k["scroll"] == block["scroll"]
            and k["metadata"]["surface"] == block["sha256"]
        )
        demand(len(k["chunks"]) == 1 + block["planned_chunks"])
        demand(k["shape"] == [11, 17] and set(k["results"]) == set(METHODS))
        for d in (
            k["survey"],
            k["ct_rays"],
            *k["chunks"].values(),
            *k["metadata"].values(),
        ):
            demand(len(bytes.fromhex(d)) == 32)
        c = k["results"]["balance"]
        ratio = (c["inner_power"] - c["anchor_power"]) / max(c["inner_power"], 1.0e-8)
        close(c["gain"], 0.125 + 0.75 * math.sqrt(max(0, min(1, 2 * ratio))))
        close(c["residual_fraction"], ratio)
        close(c["calibration_sites"], 135)
        rows = read(folder / (name + ".geometry.csv"))
        cells = read(folder / (name + ".cells.csv"))
        demand(len(rows) == 5 and {r["method"] for r in rows} == set(METHODS))
        demand(
            len(cells) == 160
            and {(int(r["row"]), int(r["col"])) for r in cells}
            == set(itertools.product(range(10), range(16)))
        )
        demand(all(v["key"] == name for v in cells + rows))
        eligible = sum(int(v["n"]) for v in cells)
        metrics = {}
        for r in rows:
            m = r["method"]
            model = k["results"][m]
            demand(len(bytes.fromhex(model["xyz_sha256"])) == 32)
            demand(
                model["method"] == m
                and model["min_projected"] > 0.1
                and model["longest_edge"] < 8
                and model["shortest_edge"] > 0.35
            )
            close(model["vertices"], 513 * 321)
            close(model["quads"], 512 * 320)
            close(r["scroll"], k["scroll"])
            close(r["sites"], eligible)
            close(int(r["excluded"]) + eligible, model["vertices"])
            close(r["reference_mm2"], rows[0]["reference_mm2"])
            close(r["hit"], int(r["under2"]) / eligible)
            close(r["tail"], int(r["over5"]) / eligible)
            demand(0 <= int(r["under2"]) + int(r["over5"]) <= eligible)
            value = (
                math.fsum(int(v["n"]) * float(v[m]) for v in cells if int(v["n"]))
                / eligible
            )
            close(value, r["mean_abs_voxels"])
            metrics[m] = value
        timing = read(forecasts / (name + ".cpu.csv"))[0]
        data.append(
            dict(
                key=name,
                scroll=k["scroll"],
                area=float(rows[0]["reference_mm2"]),
                sites=eligible,
                missing=int(rows[0]["missing"]),
                gain=c["gain"],
                **metrics,
                cpu=math.fsum(
                    float(timing[x]) for x in ["samples", "transport", "balance_extra"]
                ),
            )
        )
        if verbose:
            print(name, "MAE", " ".join(f"{metrics[m]:.4f}" for m in METHODS))
    groups = {s: [r for r in data if r["scroll"] == s] for s in (2, 3)}
    results = {}
    for m in METHODS[:-1]:
        stats = {}
        for s, rows in groups.items():
            old = statistics.mean(r[m] for r in rows)
            new = statistics.mean(r["balance"] for r in rows)
            stats[str(s)] = dict(
                base=old, revised=new, relative_pct=100 * (new / old - 1)
            )
        wins = sum(r["balance"] < r[m] for r in data)
        passes = wins >= 5 and all(v["revised"] < v["base"] for v in stats.values())
        results[m] = dict(wins=wins, passes=passes, scrolls=stats)
        if verbose:
            print(
                "Transfer",
                m,
                "wins",
                wins,
                "per-scroll change",
                *(round(v["relative_pct"], 3) for v in stats.values()),
                "gate",
                passes,
            )
    worst = max(data, key=lambda r: r["balance"] - r["spline"])["key"]
    images = sorted(
        set([worst] + [min(r["key"] for r in group) for group in groups.values()])
    )
    totals = dict(
        windows=len(data),
        cells=160 * len(data),
        survey_points=sum(math.prod(k["shape"]) for k in starts.values()),
        area_mm2=sum(r["area"] for r in data),
        eligible=sum(r["sites"] for r in data),
        missing=sum(r["missing"] for r in data),
        mean_cpu=statistics.mean(r["cpu"] for r in data),
        median_cpu=statistics.median(r["cpu"] for r in data),
        worst_by_mae=worst,
        images=images,
    )
    if verbose:
        print("Transfer", totals)
    return dict(results=results, totals=totals, rows=data)


def check_record():
    original = obj(E / "comparison.json")
    current = summarize(verbose=False)
    demand(current == original, "transfer record drift")
    for name in current["totals"]["images"]:
        demand(
            (ROOT / "figures" / ("transfer-" + name + ".jpg")).is_file(),
            "missing figure",
            name,
        )
        demand(
            obj(E / (name + ".view.json"))["uv_origin"]
            == obj(ROOT / "span/transfer.json")[name]["origin"]
        )
    print(
        "Transfer nine charts, methods passing against",
        *[m for m, r in current["results"].items() if r["passes"]],
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=E / "measurements")
    p.add_argument("--record", type=Path)
    a = p.parse_args()
    derived = summarize(a.folder)
    if a.record:
        with a.record.open("x") as f:
            json.dump(derived, f, indent=2, sort_keys=True, allow_nan=False)
            f.write("\n")
