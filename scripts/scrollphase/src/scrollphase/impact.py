"""Rank the physical consequences of a proposed equality or separation."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .repairs import repair


def changed_pairs(old, new, w):
    """Return exact ordered connection losses and gains, no expanded voxel pairs.

    A pair is lost if its endpoints share a row of the contingency table but
    occupy different columns. Gains are the transpose. Every distinct
    unordered pair of *material voxels* that changes its relation occurs once.
    No label-coordinate orientation matters.
    """
    r = np.asarray(old)
    s = np.asarray(new)
    if r.ndim != 1 or r.shape != s.shape or r.shape != w.shape:
        raise ValueError("shape")
    ids = {}
    for k, (a, b, c) in enumerate(zip(r, s, w)):
        if int(c) == 0:
            continue
        if c < 0:
            raise ValueError("negative mass")
        cell = ids.setdefault((int(a), int(b)), [0, []])
        cell[0] += int(c)
        cell[1].append(k)

    def banks(a, b):
        groups = {}
        for key, (value, nodes) in ids.items():
            groups.setdefault(key[a], []).append((value, key[b], nodes))
        pairs = []
        for cells in groups.values():
            for j, (w0, q0, t0) in enumerate(cells):
                for w1, q1, t1 in cells[:j]:
                    d = q0 - q1
                    pairs.append((w0 * w1, t0, t1, d))
        return sorted(pairs, key=lambda t: -t[0])

    return banks(0, 1), banks(1, 0)


def alternatives(p, rank, w, budget=128, augment=0):
    """Ask about an edge that dissents from the solution."""
    e = p.edges[0]
    if len(p.edges) != 1:
        raise ValueError("one graph only")
    x = rank[e.i] - rank[e.j]
    ok = (x == 0) ^ (e.m == 0)
    v = np.minimum(w[e.i], w[e.j])
    usable = np.flatnonzero(ok & (v > 0))
    order = usable[
        np.argsort(-np.sqrt(v[usable]) * (e.w[usable] + 3.0) ** 0.5, kind="stable")[
            :budget
        ]
    ]
    candidates = [
        (int(e.i[j]), int(e.j[j]), int(-e.m[j]), int(e.w[j]), True) for j in order
    ]
    if augment:
        remaining = np.flatnonzero(~ok & (np.abs(x) == 1) & (v > 0))
        order = remaining[
            np.argsort(
                -np.sqrt(v[remaining]) / (e.w[remaining] + 20.0) ** 0.3, kind="stable"
            )[:augment]
        ]
        candidates.extend(
            (int(e.i[j]), int(e.j[j]), 0, int(e.w[j]), False) for j in order
        )
    seen = set()
    for u, v, d, t, contra in candidates:
        try:
            re = repair(p, rank, [(u, v, d)], w)
        except ValueError as exc:
            if "infeasible" in str(exc) or "bound" in str(exc):
                continue
            raise
        s = re.rank
        if s.tobytes() in seen:
            continue
        seen.add(s.tobytes())
        lost, gained = changed_pairs(rank, s, w)
        if not lost and not gained:
            continue
        gap = re.stats["cost"] - re.stats["base"]
        # weight of previously satisfied relations disturbed, and vice versa
        marg = np.abs(s[e.i] - s[e.j] + e.m) - np.abs(x + e.m)
        hit = int(np.maximum(-marg, 0) @ e.w)
        a = sum(q[0] for q in lost)
        b = sum(q[0] for q in gained)
        yield dict(
            u=u,
            v=v,
            delta=d,
            cost=gap,
            weight=t,
            dissent=contra,
            improve=hit,
            moved=re.stats["weight"],
            pairs=a + b,
            lost=a,
            gained=b,
            major=max(lost[0][0] if lost else 0, gained[0][0] if gained else 0),
            top_loss=None if not lost else lost[0],
            top_gain=None if not gained else gained[0],
            ranks=s,
        )


def core_points(pts, groups, nodes):
    """Scores for real centers inside their own assigned material."""
    shape = np.array(nodes.shape)
    coords = np.rint(pts).astype("i4")
    c = np.flatnonzero(np.all((coords >= 3) & (coords <= shape - 4), 1))
    a = coords[c]
    c = c[nodes[tuple(a.T)] == groups[c] + 1]
    z = np.zeros(len(pts), "f")
    a = coords[c]
    g = groups[c] + 1
    q = np.zeros(len(a), "i4")
    for offset in np.ndindex((3, 3, 3)):
        q += nodes[tuple((a + offset - 1).T)] == g
    b = np.zeros_like(q)
    for offset in np.ndindex((3, 3, 3)):
        b += nodes[tuple((a + 3 * (np.array(offset) - 1)).T)] == g
    z[c] = np.minimum(q / 27, 1.0) ** 2 * (0.55 + 0.45 * b / 27.0)
    return z


def consequence(r, w):
    """A testable claim on the dominant change. Return two region IDs and an offset."""
    u = r["top_loss"]
    v = r["top_gain"]
    join = not u or (v and v[0] >= u[0])
    _, left, right, d = v if join else u
    return max(left, key=w.__getitem__), max(right, key=w.__getitem__), 0 if join else d


def stable_choices(p, rank, w, rows):
    """Seek proposals whose endpoints witness their own primary consequence."""
    checked = {}
    seen = set()
    for row in rows:
        q = row
        for step in range(6):
            u, v, d = consequence(q, w)
            if u > v:
                u, v, d = v, u, -d
            key = (u, v, d)
            if key in checked:
                fresh = checked[key]
            elif (q["u"], q["v"], q["delta"]) == key:
                fresh = q
            else:
                re = repair(p, rank, [key], w)
                a, b = changed_pairs(rank, re.rank, w)
                x = sum(i[0] for i in a)
                y = sum(i[0] for i in b)
                gap = re.stats["cost"] - re.stats["base"]
                e = p.edges[0]
                marg = np.abs(re.rank[e.i] - re.rank[e.j] + e.m) - np.abs(
                    rank[e.i] - rank[e.j] + e.m
                )
                hit = int(np.maximum(-marg, 0) @ e.w)
                fresh = dict(
                    u=u,
                    v=v,
                    delta=d,
                    cost=gap,
                    improve=hit,
                    moved=re.stats["weight"],
                    pairs=x + y,
                    lost=x,
                    gained=y,
                    major=max(a[0][0] if a else 0, b[0][0] if b else 0),
                    top_loss=None if not a else a[0],
                    top_gain=None if not b else b[0],
                    ranks=re.rank,
                )
            checked[key] = fresh
            a, b, c = consequence(fresh, w)
            if a > b:
                a, b, c = b, a, -c
            if (a, b, c) != key:
                q = fresh
                continue
            if (u, v) not in seen:
                seen.add((u, v))
                yield dict(fresh, depth=step, mass=int(w[u]) * int(w[v]))
            break


def points_by_group(group, score):
    use = np.flatnonzero(score >= 0.48)
    blocks = use[np.argsort(group[use], kind="stable")]
    ids, beg = np.unique(group[blocks], return_index=True)
    return dict(zip(ids, np.split(blocks, beg[1:])))


def choose_pair(groups, pts, quality, u, v, *, reach=55):
    """Find two nearby centers surrounded by their own material."""
    a = groups.get(u)
    b = groups.get(v)
    if a is None or b is None:
        return None
    if len(a) > len(b):
        result = choose_pair(groups, pts, quality, v, u, reach=reach)
        return None if result is None else (result[1], result[0], result[2])
    # Select a few nearest options for each highly representative first point.
    keep = 12
    dist, idx = cKDTree(pts[b]).query(pts[a], k=min(keep, len(b)))
    if idx.ndim == 1:
        dist = dist[:, None]
        idx = idx[:, None]
    best = quality[a, None] * quality[b[idx]] / (1 + (dist / reach) ** 2)
    t, h = np.unravel_index(np.argmax(best), best.shape)
    return int(a[t]), int(b[idx[t, h]]), float(dist[t, h])


def panel(groups, pts, quality, u, v, limit=3, reach=64):
    """Seek representative close pairs at separated locations, with no label access.

    Primary comparison uses an interior measurement from each region chosen
    among their mutual neighborhoods. Prefer typical contacts over the
    single closest pair. The remaining votes test spatial disagreement.
    """
    a = groups.get(u)
    b = groups.get(v)
    if a is None or b is None:
        return [], 0.0

    def collect(x, y):
        d, idx = cKDTree(pts[y]).query(pts[x], k=1)
        return x, y[idx], d

    i, j, d1 = collect(a, b)
    y, x, d2 = collect(b, a)
    d = np.r_[d1, d2]
    i = np.r_[i, x]
    j = np.r_[j, y]
    # Near, representative choices, chosen on measured CT without supervision.
    neighbors = d <= reach
    coverage = min(float((d1 <= 32.0).mean()), float((d2 <= 32.0).mean()))
    if not np.any(neighbors):
        return [], coverage
    center = (pts[i] + pts[j]) * 0.5
    # Seek internal contacts. Require spatial separation for corroboration.
    target = 0.5 * (
        np.median(d[neighbors]) + np.minimum(32, np.percentile(d[neighbors], 65))
    )
    weight = quality[i] * quality[j] / (1 + ((d - target) / 22.0) ** 2)
    result = []
    avail = neighbors.copy()
    for k in range(limit):
        if not avail.any():
            break
        ix = int(np.argmax(np.where(avail, weight, -1)))
        result.append((int(i[ix]), int(j[ix]), float(d[ix])))
        separation = np.sum((center - center[ix]) ** 2, 1)
        avail &= (separation >= 32**2) & (i != i[ix]) & (j != j[ix])
        weight *= np.clip(separation / 100.0**2, 0.2, 1.0)
    return result, coverage


def propose(p, rank, w, pts, group, nodes, *, limit=48):
    """Return a locked sequence of separated CT comparisons. No score volume required."""
    if p.order or len(p.edges) != 1 or p.n > 8000:
        raise ValueError("guidance requires a compact regional graph")
    if (
        not 1 <= limit <= 256
        or pts.shape != (len(group), 3)
        or not np.isfinite(pts).all()
    ):
        raise ValueError("review parameter")
    if (
        nodes.ndim != 3
        or nodes.size > 320**3
        or nodes.dtype.kind != "u"
        or nodes.max() > p.n
        or not np.array_equal(np.bincount(nodes.ravel(), minlength=p.n + 1)[1:], w)
        or group.ndim != 1
        or group.dtype.kind not in "iu"
        or group.min() < 0
        or group.max() >= p.n
    ):
        raise ValueError("regional footprint")
    rank = p.validate(rank)
    quality = core_points(pts, group, nodes)
    groups = points_by_group(group, quality)
    candidates = alternatives(p, rank, w, 112, 40)
    rows = []
    for r in stable_choices(p, rank, w, candidates):
        # The stable sort below preserves proposal order for a tie.
        rows.append(r)
    rows.sort(key=lambda r: -r["pairs"] / (400.0 + r["cost"]))
    result = []
    for r in rows:
        u, v, d = r["u"], r["v"], r["delta"]
        a, c = panel(groups, pts, quality, u, v)
        if len(a) < 2:
            continue
        if any(int(group[i]) != u or int(group[j]) != v for i, j, _ in a):
            raise ValueError("reversed panel")
        result.append(
            dict(
                number=len(result),
                u=u,
                v=v,
                delta=d,
                old=int(rank[u] - rank[v]),
                moved=r["moved"],
                pairs=r["pairs"],
                lost=r["lost"],
                gained=r["gained"],
                major=r["major"],
                mass=r["mass"],
                cost=r["cost"],
                priority=r["pairs"] / (400.0 + r["cost"]),
                overlap=c,
                checks=[dict(a=i, b=j, distance=z) for i, j, z in a],
            )
        )
        if len(result) == limit:
            break
    return result


def locate(data, labels, nearest, w, limit=48):
    if "group" not in data:
        raise ValueError("guidance requires a regional trace")
    idx = np.zeros(labels.shape, "u2")
    active = labels != 0
    if data["problem"].n > 8000 or np.any(nearest[active] < 0):
        raise ValueError("invalid footprint")
    idx[active] = data["group"][nearest[active]] + 1
    return propose(
        data["problem"],
        data["rank"],
        w,
        data["frame"].points,
        data["group"],
        idx,
        limit=limit,
    )


class Review:
    """An adaptive sequence. Accept a new equation only with two separated witnesses.

    A single contradiction vetoes the proposal. A veto prevents a later edit
    reversing that binary response. Both vetoes and accepts are conditional
    on the fixed region grouping, which can itself be wrong.
    """

    def __init__(self, problem, rank, w, plan, *, votes=2):
        if votes not in (1, 2):
            raise ValueError("confirmations")
        self.p = problem
        self.initial = problem.validate(rank)
        self.rank = self.initial
        self.w = w
        self.plan = list(plan)
        self.votes = votes
        self.accepted = []
        self.held = []
        self.asked = []
        self.skipped = []
        self.pos = 0
        self.offset = 0
        self.agree = 0
        self.preview = None

    def equations(self):
        return [(q["u"], q["v"], q["delta"]) for q in self.accepted]

    def points(self):
        return [
            dict(a=q["a"], b=q["b"], delta=q["delta"])
            for q in self.asked
            if q["action"] == "commit"
        ]

    def advance(self):
        self.pos += 1
        self.preview = None
        self.offset = self.agree = 0

    def _available(self, q):
        u, v, d = q["u"], q["v"], q["delta"]
        if (self.rank[u] == self.rank[v]) == (d == 0):
            return "already satisfied"
        try:
            x = repair(self.p, self.initial, self.equations() + [(u, v, d)], self.w)
        except ValueError as e:
            if "bound" in str(e) or "infeasible" in str(e) or "conflict" in str(e):
                return "infeasible"
            raise
        if any((x.rank[i] == x.rank[j]) != same for i, j, same in self.held):
            return "would reverse a decision"
        self.preview = x
        return None

    def question(self):
        while self.pos < len(self.plan):
            q = self.plan[self.pos]
            if self.preview is None:
                reason = self._available(q)
                if reason:
                    self.skipped.append(dict(number=q["number"], reason=reason))
                    self.advance()
                    continue
            return dict(
                q["checks"][self.offset],
                number=q["number"],
                index=self.offset,
                u=q["u"],
                v=q["v"],
                delta=q["delta"],
                agree=self.agree,
            )
        return None

    def respond(self, same):
        if same is not None and not isinstance(same, (bool, np.bool_)):
            raise ValueError("boolean or unresolved")
        x = self.question()
        if x is None:
            raise ValueError("review already finished")
        q = self.plan[self.pos]
        self.offset += 1
        action = "unsure" if same is None else "verify"
        if same is not None:
            same = bool(same)
            if same == (x["delta"] == 0):
                self.agree += 1
            else:
                self.held.append((x["u"], x["v"], same))
                action = "veto"
        if self.agree >= self.votes:
            self.rank = self.preview.rank
            self.accepted.append(q)
            self.held.append((x["u"], x["v"], x["delta"] == 0))
            action = "commit"
        if action in ("veto", "commit") or self.offset == len(q["checks"]):
            if action not in ("veto", "commit"):
                action = "defer"
            self.advance()
        item = dict(x, same=same, action=action)
        self.asked.append(item)
        return item
