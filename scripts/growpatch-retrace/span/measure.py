"""Independent surface and hand-ID endpoint measurements for the two passages."""

import numpy as np
from .reference import area


def valid_reference(truth, step):
    y, x = np.indices(truth.shape[:2]) % step
    dist = np.minimum(y, step - y) ** 2 + np.minimum(x, step - x) ** 2
    return np.isfinite(truth).all(-1) & (dist > 36)


def compare_geometry(actual, truth, n, m, step):
    valid = valid_reference(truth, step)
    if not valid.any():
        raise ValueError("no measured positions")
    err = actual.astype(float) - truth
    depth = (err * n).sum(-1)
    vox = np.linalg.norm(err, axis=-1)
    v = depth[valid]
    abs_v = np.abs(v)
    quantiles = np.percentile(abs_v, [50, 90, 95])
    inlier = int((abs_v < 2).sum())
    large = int((abs_v > 5).sum())
    geometry = dict(
        method=m,
        sites=v.size,
        excluded=int(valid.size - valid.sum()),
        missing=int((~np.isfinite(truth).all(-1)).sum()),
        reference_mm2=float(np.nansum(area(truth)) * 0.00791**2),
        mean_abs_voxels=float(abs_v.mean()),
        signed_mean=float(v.mean()),
        euclidean=float(vox[valid].mean()),
        median=float(quantiles[0]),
        p90=float(quantiles[1]),
        p95=float(quantiles[2]),
        under2=inlier,
        over5=large,
        hit=inlier / len(v),
        tail=large / len(v),
    )
    return geometry, depth


def by_cell(truth, n, outputs, step):
    valid = valid_reference(truth, step)
    dist = {
        k: np.abs(((t.xyz.astype(float) - truth) * n).sum(-1))
        for k, t in outputs.items()
    }
    shape = tuple((v - 1) // step for v in truth.shape[:2])
    rows = []
    for r, c in np.ndindex(*shape):
        end = lambda i, k: (i + 1) * step + int(i + 1 == shape[k])
        sl = np.s_[r * step : end(r, 0), c * step : end(c, 1)]
        ok = valid[sl]
        rows.append(
            dict(
                row=r,
                col=c,
                n=int(ok.sum()),
                **{
                    k: float(v[sl][ok].mean()) if ok.any() else None
                    for k, v in dist.items()
                },
            )
        )
    if sum(r["n"] for r in rows) != valid.sum():
        raise ValueError("unaccounted surface")
    return rows


def lookup(blocks, points):
    assigned = np.full(points.shape[:2], -1, dtype=np.int32)
    where = np.full_like(assigned, -1)
    good = np.isfinite(points).all(-1)
    for j, (name, origin, arr) in enumerate(blocks):
        ix = np.floor(
            np.where(good[..., None], points, 0.0).astype(float) - origin + 0.5
        ).astype(int)
        ok = good & np.all((ix >= 0) & (ix < np.array(arr.shape)[::-1]), axis=-1)
        if (assigned[ok] >= 0).any():
            raise ValueError("overlap between identity cubes")
        assigned[ok] = arr[tuple(ix[ok].T[::-1])]
        where[ok] = j
    return assigned, where


def hand_checks(blocks, truth, outputs, step):
    ref, where = lookup(blocks, truth)
    eligible = valid_reference(truth, step)
    valid = eligible & (ref > 0)
    rows = []
    codes = {}
    for name, t in outputs.items():
        pred, _ = lookup(blocks, t.xyz)
        matched = valid & (ref == pred)
        wrong = valid & (pred > 0) & ~matched
        unknown = valid & (pred == 0)
        off = valid & (pred < 0)
        codes[name] = np.select([matched, wrong, unknown, off], [6, 4, 3, 1], 0).astype(
            "u1"
        )

        def measure(scope, cond, identity):
            here = cond & valid
            count = lambda a: int((here & a).sum())
            n = int(here.sum())
            result = dict(
                method=name,
                scope=scope,
                reference_id=int(identity) if identity is not None else None,
                target=n,
                right=count(matched),
                other=count(wrong),
                unassigned=count(unknown),
                outside=count(off),
            )
            if identity is None:
                result.update(
                    eligible=int((cond & eligible).sum()),
                    ref_unassigned=int((cond & eligible & (ref == 0)).sum()),
                    ref_outside=int((cond & eligible & (ref < 0)).sum()),
                )
            if n != sum(result[k] for k in ("right", "other", "unassigned", "outside")):
                raise ValueError("hand test accounting")
            rows.append(result)

        measure("all", np.ones_like(valid), None)
        for j, (cube, _, _) in enumerate(blocks):
            measure(cube, where == j, None)
            for k in np.unique(ref[valid & (where == j)]):
                measure(cube, (where == j) & (ref == k), k)
    return rows, codes, ref, where
