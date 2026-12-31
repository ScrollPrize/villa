"""Independently verify the exact known w058 copy, all 13 edits, and the exclusion map."""

from pathlib import Path
import json
import numpy as np
from scrollphase_pinpoint._repair import mesh
from scrollphase_pinpoint._repair.volume import digest, sha


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def doc(path):
    return json.loads(path.read_bytes())


def main():
    root = Path(__file__).resolve().parents[1]
    path = root / "evidence" / "support"
    x = path / "export"
    q, m = mesh.load(x / "w058.tifxyz")
    a, b = mesh.load(x / "reopened.tifxyz")
    record = doc(x / "reopened.tifxyz" / "pinpoint.json")
    review = doc(x / "session" / "review.json")
    choice = doc(x / "test-choice.json")
    item = doc(path / "counts.json")["w058-160-640"]["bound"]
    check(q.shape == a.shape == (72, 72, 3), "mesh extent")
    check(record["source"] == review["original"] == mesh.receipt(q, m), "source")
    check(record["result"] == mesh.receipt(a, b), "output")
    check(
        record["choice"] == choice and choice["review"] == sha(mesh.encode(review)),
        "choice",
    )
    check(
        choice["action"] == "reopen"
        and choice["depth"] == 0
        and choice["patch"] == digest(a),
        "action",
    )
    check(
        digest(q)
        == doc(root / "verification" / "sources" / "catalog.json")["sites"][
            "new/w058-160-640"
        ]["sha256"],
        "reference",
    )
    mask = np.any(q != a, axis=2)
    check(
        mask.sum()
        == record["changed"]
        == record["unresolved"]
        == item["neither"]
        == 13,
        "count",
    )
    check(digest(mask) == item["blocked"] == review["limits"]["blocked"], "map")
    check(
        np.all(a[mask] == -1) and digest(q[~mask]) == digest(a[~mask]),
        "unselected knots",
    )
    exterior = np.ones_like(mask)
    exterior[4:-4, 4:-4] = False
    check(
        not mask[exterior].any() and digest(a[exterior]) == record["exterior_sha256"],
        "exterior",
    )
    print(
        "PASS   PHerc. 1447 copy   13 reopened   5,171 unchanged   1,088 exterior knots included"
    )


if __name__ == "__main__":
    main()
