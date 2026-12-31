"""Build a review from immutable inputs. Replay on acceptance, always into a new chart."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ._repair import mesh
from ._repair.volume import Volume, digest, sha
from .model import Plan, prepare
from .proof import Bound, bound
from .reach import Envelope, half_step, measured
from .scan import no_mask, rectangle


@dataclass
class Review:
    original: np.ndarray
    metadata: dict
    crop: tuple
    plan: Plan
    envelope: Envelope
    limits: Bound
    record: dict

    @property
    def key(self):
        return sha(mesh.encode(self.record))

    @property
    def chart(self):
        return self.original[self.crop]

    def accepted(self, action, depth):
        if action not in ("keep", "repair", "adjust", "leave-open", "reopen"):
            raise ValueError("unknown action")
        half_step(depth)
        if action not in ("adjust", "leave-open") and depth != 0:
            raise ValueError("depth applies to adjustments only")
        p = self.plan
        if action == "keep":
            return self.chart.copy()
        if action == "reopen":
            if not self.limits.impossible.any():
                raise ValueError("nothing is proven unreachable")
            q = self.chart.copy()
            q[self.limits.impossible] = -1
            return q
        if action == "repair":
            return p.repair.copy()
        a = p.apply(depth, self.envelope.ij)
        if action == "leave-open":
            if not self.limits.impossible.any():
                raise ValueError("nothing is proven unreachable")
            a[self.limits.impossible] = -1
        return a

    def decision(self, action, depth=0):
        result = self.accepted(action, depth)
        return dict(
            schema="pinpoint-choice-1",
            review=self.key,
            action=action,
            depth=depth,
            patch=digest(result),
        )


def analyze(q, meta, box, m7, ct, pin=None, cutoff=None):
    if meta.get("scale") != [0.25, 0.25]:
        raise ValueError("repair expects scale [0.25, 0.25]")
    if tuple(ct.shape) != tuple(m7.shape):
        raise ValueError("CT and M7 dimensions must agree")
    mesh.inspect(q)
    sl = rectangle(box, q.shape, edit=True)
    piece = q[sl]
    p = prepare(piece, m7)
    anchor = None
    if pin is not None:
        if len(pin) != 2 or any(type(t) is not int for t in pin):
            raise ValueError("expected full-chart row and column")
        anchor = tuple(t - u.start for t, u in zip(pin, sl))
    e = measured(p, ct, anchor, cutoff)
    b = bound(p, ct, e.threshold)
    if not np.all(e.blocked[b.impossible]) or b.minimum > min(e.count):
        raise ArithmeticError("support ceiling violated")
    record = dict(
        schema="pinpoint-review-1",
        original=mesh.receipt(q, meta),
        box=list(box),
        assigned=list(pin) if pin is not None else None,
        manual_threshold=cutoff,
        predicted=p.receipt(),
        selected=[int(s.start + v) for s, v in zip(sl, e.ij)],
        reach=e.summary(),
        limits=b.summary(),
        volume=dict(
            ct_layout=ct.header,
            m7_layout=m7.header,
            ct=dict(ct.reads),
            m7=dict(m7.reads),
        ),
    )
    return Review(q, meta, sl, p, e, b, record)


def separate(out, *sources):
    out = Path(out)
    if out.is_symlink() or out.exists():
        raise FileExistsError(out)
    for f in sources:
        f = Path(f)
        if f.resolve().is_relative_to(out.resolve()) or out.resolve().is_relative_to(
            f.resolve()
        ):
            raise ValueError("destination must be separate from every input")
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def load_case(source, m7, ct, box, pin=None, cutoff=None):
    no_mask(source)
    if Path(ct).resolve() == Path(m7).resolve():
        raise ValueError("supply distinct original CT and M7 arrays")
    q, meta = mesh.load(source)
    return analyze(q, meta, box, Volume(m7), Volume(ct), pin, cutoff)


def inspect_case(source, m7, ct, out, box, pin=None, cutoff=None):
    from .page import compile_review

    out = separate(out, source, m7, ct)
    review = load_case(source, m7, ct, box, pin, cutoff)
    html = compile_review(review, Volume(ct))
    with TemporaryDirectory(prefix=".pinpoint-", dir=out.parent) as tmp:
        dest = Path(tmp) / "review"
        dest.mkdir()
        mesh.write(dest / "review.json", mesh.encode(review.record))
        mesh.write(dest / "review.html", html)
        mesh.write(
            dest / "display.json", mesh.encode(dict(key=review.key, html=sha(html)))
        )
        if out.exists() or out.is_symlink():
            raise FileExistsError(out)
        dest.rename(out)
    return review


def read_json(file, limit=16_000_000):
    p = Path(file)
    if not p.is_file() or p.stat().st_size > limit:
        raise ValueError("missing or oversized record")
    data = json.loads(p.read_bytes())
    if not isinstance(data, dict):
        raise ValueError("expected JSON object")
    return data


def replay(source, m7, ct, session):
    folder = Path(session)
    report = read_json(folder / "review.json")
    display = read_json(folder / "display.json")
    view = folder / "review.html"
    if (
        not view.is_file()
        or view.stat().st_size > 80_000_000
        or sha(view.read_bytes()) != display.get("html")
    ):
        raise ValueError("review page changed")
    r = load_case(
        source, m7, ct, report["box"], report["assigned"], report["manual_threshold"]
    )
    if r.key != display.get("key") or mesh.encode(r.record) != mesh.encode(report):
        raise ValueError("source or proposal changed, create a new review")
    # Check CT sections used only for display, even when the fit never reads them.
    from .page import compile_review

    if sha(compile_review(r, Volume(ct))) != display["html"]:
        raise ValueError("review visualization or display input changed")
    return r


def apply(source, m7, ct, session, choice, destination):
    out = separate(destination, source, m7, ct, session, choice)
    r = replay(source, m7, ct, session)
    c = read_json(choice, 4096)
    expected = r.decision(c.get("action"), c.get("depth"))
    if c != expected:
        raise ValueError("decision is for another review or a different patch")
    result = r.original.copy()
    result[r.crop] = r.accepted(c["action"], c["depth"])
    y, x, h, w = r.record["box"]
    outside = np.ones(result.shape[:2], bool)
    outside[y : y + h, x : x + w] = False
    if digest(result[outside]) != digest(r.original[outside]):
        raise ValueError("exterior changed")
    changed = (result != r.original).any(-1)
    report = dict(
        choice=c,
        source=r.record["original"],
        box=r.record["box"],
        changed=int(changed.sum()),
        exterior=int(outside.sum()),
        exterior_sha256=digest(result[outside]),
        unresolved=int(np.all(result[~outside] == -1, axis=-1).sum()),
        input_unchanged=True,
    )
    # Bound the write to a freshly staged copy. Never copy masks or stale normals.
    with TemporaryDirectory(prefix=".pinpoint-", dir=out.parent) as tmp:
        dest = Path(tmp) / out.name
        report["result"] = mesh.save(dest, result, r.metadata)
        written, meta = mesh.load(dest)
        if (
            digest(result) != digest(written)
            or mesh.receipt(written, meta) != report["result"]
        ):
            raise ValueError("round trip changed a position")
        no_mask(source)
        orig, orig_meta = mesh.load(source)
        if mesh.receipt(orig, orig_meta) != r.record["original"]:
            raise ValueError("source changed during export")
        mesh.write(dest / "pinpoint.json", mesh.encode(report))
        if out.exists() or out.is_symlink():
            raise FileExistsError(out)
        dest.rename(out)
    return report
