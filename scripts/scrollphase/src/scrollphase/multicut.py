"""Join sheet fragments without identifying two local sheets of a single tile.

The weighted problem is an undirected minimum multicut with all pairs of
distinct same-tile vertices as terminals. The output includes a primal
partition and a checkable certificate of the bound on its deleted weight.
Only integer arithmetic is used. A limited search reports its gap.
"""

from __future__ import annotations

from collections import deque
from numbers import Integral


def _integer(x):
    if not isinstance(x, Integral) or isinstance(x, bool):
        raise ValueError("expected integer")
    return int(x)


class Problem:
    """Nodes have tile colors. Every link has a positive continuation reward."""

    def __init__(self, colors, links):
        self.colors = tuple(map(_integer, colors))
        n = len(self.colors)
        self.links = []
        seen = set()
        for u, v, w in links:
            u, v, w = map(_integer, (u, v, w))
            if u > v:
                u, v = v, u
            if not (0 <= u < v < n) or w < 1 or (u, v) in seen:
                raise ValueError("invalid or duplicate seam link")
            self.links.append((u, v, w))
            seen.add((u, v))
        self.links = tuple(self.links)
        self.n = n
        self.order = tuple(
            sorted(range(len(self.links)), key=lambda i: (-self.links[i][2], i))
        )
        self.weight = tuple(w for _, _, w in self.links)
        self.limit = sum(self.weight) + 1

    def components(self, kept):
        """Canonical minimum-node labels including isolated nodes."""
        leader = list(range(self.n))

        def find(i):
            while leader[i] != i:
                leader[i] = leader[leader[i]]
                i = leader[i]
            return i

        for k in kept:
            k = _integer(k)
            if not 0 <= k < len(self.links):
                raise ValueError("link index")
            a, b, _ = self.links[k]
            j, i = sorted((find(a), find(b)))
            leader[i] = j
        return [find(i) for i in range(self.n)]

    def loss(self, partition):
        if len(partition) != self.n:
            raise ValueError("partition size")
        g = list(map(_integer, partition))
        if len(set(zip(g, self.colors))) != self.n:
            raise ValueError("same tile occurs twice in one sheet")
        retained = [i for i, (a, b, _) in enumerate(self.links) if g[a] == g[b]]
        if self.components(retained) != g:
            raise ValueError("noncanonical or unsupported join")
        return self.limit - 1 - sum(self.weight[j] for j in retained)


class _Forest:
    """Spanning trees with a map from used colors to concrete endpoints."""

    def __init__(self, p):
        self.p = p
        self.leader = list(range(p.n))
        self.colors = [{c: i} for i, c in enumerate(p.colors)]
        self.neighbors = [[] for _ in range(p.n)]

    def find(self, x):
        while self.leader[x] != x:
            self.leader[x] = self.leader[self.leader[x]]
            x = self.leader[x]
        return x

    def walk(self, a, b):
        """Return a directed walk as a sequence of undirected edge IDs."""
        todo = deque([(a, -1, [])])
        while todo:
            i, parent, path = todo.popleft()
            if i == b:
                return path
            for j, e in self.neighbors[i]:
                if j != parent:
                    todo.append((j, i, path + [e]))
        raise RuntimeError("missing tree walk")

    def add(self, e, witness):
        a, b, _ = self.p.links[e]
        i, j = self.find(a), self.find(b)
        if i == j:
            return None
        if len(self.colors[i]) > len(self.colors[j]):
            i, j = j, i
            a, b = b, a
        for c, t in self.colors[i].items():
            if c in self.colors[j]:
                if not witness:
                    return True
                return self.walk(t, a) + [e] + self.walk(b, self.colors[j][c])
        self.leader[i] = j
        self.colors[j].update(self.colors[i])
        self.colors[i].clear()
        self.neighbors[a].append((b, e))
        self.neighbors[b].append((a, e))
        return None


def _greedy(p, kept, cut):
    forest = _Forest(p)
    used = []
    for e in sorted(kept):
        if forest.add(e, False):
            return None
        used.append(e)
    for e in p.order:
        if e not in cut and e not in kept and not forest.add(e, False):
            used.append(e)
    return p.components(used)


def greedy(p):
    """Greedy compatible joins in descending weight order."""
    return _greedy(p, set(), set())


def _packing(p, kept, cut):
    """Charge a bottleneck along each terminal path, then remove saturated edges."""
    left = list(p.weight)
    bound = sum(left[i] for i in cut)
    pack = []
    fixed = sorted(kept)
    while True:
        forest = _Forest(p)
        for i in fixed:
            path = forest.add(i, True)
            if path:
                return p.limit, dict(impossible=path), left
        for e in p.order:
            if e in cut or e in kept or not left[e]:
                continue
            path = forest.add(e, True)
            if path:
                free = [i for i in path if i not in kept]
                z = min(left[i] for i in free)
                for i in free:
                    left[i] -= z
                bound += z
                pack.append([z, path])
                break
        else:
            return bound, dict(pack=pack), left


def _branch(path, kept, cut, p):
    """Disjoint cases ordered by the first removed edge of the path."""
    options = sorted(set(path) - kept, key=lambda i: (p.weight[i], i))
    before = kept.copy()
    for i in options:
        yield before.copy(), cut | {i}
        before.add(i)


def _solve(p, limit, depth):
    best = greedy(p)
    upper = p.loss(best)
    size = 0

    def visit(kept, cut, idx):
        nonlocal size, best, upper
        size += 1
        low, node, _ = _packing(p, kept, cut)
        if low >= upper:
            return node
        g = _greedy(p, kept, cut)
        q = p.loss(g)
        if q < upper:
            best = g
            upper = q
        if low >= upper or idx >= depth:
            return node

        # Branch on a short conflicting path in the current packing. The
        # greedy primal and packing dual are independent feasible bounds.
        def rank(pair):
            z, path = pair
            return len(set(path) - kept), -z

        if not node["pack"]:
            raise RuntimeError("unresolved bound without a path")
        k = min(range(len(node["pack"])), key=lambda i: rank(node["pack"][i]))
        path = node["pack"][k][1]
        extra = len(set(path) - kept)
        if size + extra > limit:
            return node
        # Reserve room for all sibling leaves. A cutoff always leaves a full proof.
        node["choose"] = k
        children = []
        for a, b in _branch(path, kept, cut, p):
            extra -= 1
            size += extra
            child = visit(a, b, idx + 1)
            size -= extra
            children.append(child)
        node["children"] = children
        return node

    proof = visit(set(), set(), 0)
    return best, proof


def solve(p, *, limit=4096, depth=36):
    """A bounded proof search. Limit and depth control proof size, never correctness."""
    limit, depth = map(_integer, (limit, depth))
    if not (1 <= limit <= 200000 and 0 <= depth <= 100):
        raise ValueError("search limits")
    group, tree = _solve(p, limit, depth)
    return dict(group=group, tree=tree, **_summary(p, group, tree))


def _terminals(p, ids):
    """Check a concrete simple path ending in a pair with the same color."""
    if not isinstance(ids, list) or not 1 <= len(ids) < p.n:
        raise ValueError("witness size")
    ids = list(map(_integer, ids))
    if len(set(ids)) != len(ids) or any(not 0 <= i < len(p.links) for i in ids):
        raise ValueError("witness links")
    for head in p.links[ids[0]][:2]:
        x = head
        seen = {x}
        for i in ids:
            a, b, _ = p.links[i]
            if x != a and x != b:
                break
            x = b if x == a else a
            if x in seen:
                break
            seen.add(x)
        else:
            if x != head and p.colors[x] == p.colors[head]:
                return ids
    raise ValueError("not a terminal path")


def _summary(p, group, tree):
    upper = p.loss(group)
    size = 0

    def check(node, kept, cut, depth):
        nonlocal size
        size += 1
        if size > 200000 or depth > 100 or not isinstance(node, dict):
            raise ValueError("certificate size")
        if set(node) == {"impossible"}:
            path = _terminals(p, node["impossible"])
            if any(i not in kept for i in path):
                raise ValueError("unforced conflict")
            return p.limit, None, None
        if set(node) not in ({"pack"}, {"pack", "choose", "children"}):
            raise ValueError("malformed branch")
        pack = node["pack"]
        if not isinstance(pack, list) or len(pack) > len(p.links):
            raise ValueError("packing size")
        cost = sum(p.weight[i] for i in cut)
        slack = list(p.weight)
        for item in pack:
            if not isinstance(item, list) or len(item) != 2:
                raise ValueError("packing item")
            q = _integer(item[0])
            path = _terminals(p, item[1])
            if q <= 0 or not set(path) - kept or cut.intersection(path):
                raise ValueError("unavailable path")
            for j in path:
                if j not in kept:
                    slack[j] -= q
                    if slack[j] < 0:
                        raise ValueError("path charge exceeds capacity")
            cost += q
        low = cost
        if "choose" in node:
            k = _integer(node["choose"])
            if not 0 <= k < len(pack):
                raise ValueError("branch selection")
            choices = node["children"]
            path = pack[k][1]
            if not isinstance(choices, list) or len(choices) != len(set(path) - kept):
                raise ValueError("incomplete branch")
            subdivision = []
            # Check every part of the disjunction, including excluded siblings.
            prior = kept.copy()
            for i, child in zip(
                sorted(set(path) - kept, key=lambda j: (p.weight[j], j)), choices
            ):
                child_low, _, _ = check(child, prior, cut | {i}, depth + 1)
                subdivision.append(child_low)
                prior = prior | {i}
            low = max(cost, min(subdivision))
        return low, cost, slack

    lower, base, left = check(tree, set(), set(), 0)
    if lower > upper:
        raise ValueError("inconsistent certificate")
    # If a cut pays for e, its cost covers the whole root packing AND
    # the unused capacity of e. A strict excess proves a mandatory join.
    guaranteed = [i for i, s in enumerate(left) if base + s > upper]
    strong = p.components(guaranteed)
    p.loss(strong)
    if any(group[p.links[k][0]] != group[p.links[k][1]] for k in guaranteed):
        raise ValueError("indispensable witness rejected")
    return dict(
        lower=lower,
        upper=upper,
        gap=upper - lower,
        exact=lower == upper,
        branches=size,
        total=p.limit - 1,
        retained=p.limit - 1 - upper,
        root_bound=base,
        mandatory=guaranteed,
        strong=strong,
    )


def audit(p, solution):
    """Verify every path and bound, without running the search again."""
    import json

    if (
        not isinstance(solution, dict)
        or not isinstance(solution.get("group"), list)
        or "tree" not in solution
    ):
        raise ValueError("seam proof")
    group = list(map(_integer, solution["group"]))
    checked = dict(
        group=group, tree=solution["tree"], **_summary(p, group, solution["tree"])
    )
    if json.dumps(checked, sort_keys=True, allow_nan=False) != json.dumps(
        solution, sort_keys=True, allow_nan=False
    ):
        raise ValueError("mismatched proof summary")
    return checked["gap"]
