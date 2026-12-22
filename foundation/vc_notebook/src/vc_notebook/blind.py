"""Blind pairwise voting on the images of any comparison.

The browser gets two images of a pair under opaque names and in random order. The server keeps
which is which, and appends each choice to one CSV per comparison in a directory outside the study.
"""

from __future__ import annotations

from collections import Counter, OrderedDict
import csv
from datetime import datetime
import hashlib
import hmac
from itertools import combinations
import json
from math import comb
import os
from pathlib import Path, PurePosixPath
import random
import secrets
from threading import Lock
from urllib.parse import quote, unquote

COLUMNS = ("time", "image_1", "image_2", "winner", "region")  # winner is empty for "can't tell"
QUESTION = "Which image is better?"


def losing(wins, losses):
    """Whether a fair coin would do this badly at most 1 time in 20: 0 wins in 5, 1 in 8, 2 in 11, ..."""
    n = wins + losses
    return 20 * sum(comb(n, k) for k in range(wins + 1)) <= 2**n


class Ballots:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.secret = secrets.token_bytes(32)
        self.random = random.SystemRandom()
        self.lock = Lock()
        self.files = {}  # opaque name -> path under the study root
        self.trials = OrderedDict()

    def path(self, experiment, run):
        return self.directory / f"{quote(experiment, safe='')}--{quote(run, safe='')}.csv"

    def votes(self, experiment, run, pool):
        try:
            with self.path(experiment, run).open(newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
        except FileNotFoundError:
            return []
        return [r for r in rows if r["image_1"] in pool and r["image_2"] in pool]

    def _cuts(self, experiment, run):
        try:
            return json.loads(self.path(experiment, run).with_suffix(".cut.json").read_text(encoding="utf-8"))
        except FileNotFoundError:
            return []

    def _standing(self, experiment, run, pool, votes):
        """The images still in the vote, how often their pairs were judged, and who keeps losing to the others."""
        cut = set(self._cuts(experiment, run))
        active = [i for i in pool if i not in cut]
        if len(active) < 2:  # a link to images that were cut still works
            active = list(pool)
        judged, wins, losses = Counter(), Counter(), Counter()
        for v in votes:
            names = {v["image_1"], v["image_2"]}
            if names <= set(active):
                judged[frozenset(names)] += 1
                if v["winner"]:
                    wins[v["winner"]] += 1
                    losses.update(names - {v["winner"]})
        worst = sorted((i for i in active if losing(wins[i], losses[i])),
                       key=lambda i: (wins[i] / (wins[i] + losses[i]), -losses[i]))
        return active, judged, worst[:len(active) - 2]

    def _progress(self, experiment, run, pool, votes):
        """What the voter may know: counts, never names."""
        active, judged, worst = self._standing(experiment, run, pool, votes)
        counts = [judged[frozenset(p)] for p in combinations(active, 2)]
        return dict(votes=len(votes), pairs=len(counts), round=min(counts) + 1,
                    done=sum(n > min(counts) for n in counts), losing=len(worst), cut=len(pool) - len(active))

    def _select(self, library, experiment, run, images, regions):
        """The comparison, and the images and regions to vote on: all, its own subset, or the link's."""
        data = library.comparison(experiment, run)
        settings = data.get("blind", {})
        pool, spots = {i["id"]: i for i in data["images"]}, {r["id"]: r for r in data.get("regions", [])}
        images = images or settings.get("images") or list(pool)
        regions = regions or settings.get("regions") or list(spots)
        for name, known in [(i, pool) for i in images] + [(r, spots) for r in regions]:
            if name not in known:
                raise ValueError(f"unknown image or region {name}")
        pool = {i: pool[i] for i in images}
        if len(pool) < 2:
            raise ValueError("a blind vote needs at least two images")
        return data, pool, [spots[r] for r in dict.fromkeys(regions)]

    def _opaque(self, image):
        name = unquote(image["src"].removeprefix("/files/"))
        key = hmac.new(self.secret, name.encode(), hashlib.sha256).hexdigest()[:24] + PurePosixPath(name).suffix.lower()
        self.files[key] = name
        return dict(src="/blind/image/" + key, **({"ct": image["ct"]} if image.get("ct") else {}))

    def trial(self, library, experiment, run, images=(), regions=(), after=None):
        """Draw one of the least-judged pairs, a least-used region for it, and a random order.

        ``after`` names the trial on screen: draw as if it had been judged, to load the next pair early.
        """
        data, pool, spots = self._select(library, experiment, run, images, regions)
        with self.lock:
            votes = self.votes(experiment, run, pool)
            progress = self._progress(experiment, run, pool, votes)
            if after in self.trials:
                _, _, first, second, _, _, spot = self.trials[after]
                votes = votes + [dict(image_1=first, image_2=second, winner="", region=spot)]
            active, judged, _ = self._standing(experiment, run, pool, votes)
            pairs = list(combinations(active, 2))
            fewest = min(judged[frozenset(p)] for p in pairs)
            pair = list(self.random.choice([p for p in pairs if judged[frozenset(p)] == fewest]))
            self.random.shuffle(pair)
            region = None
            if spots:
                used = Counter(v["region"] for v in votes if {v["image_1"], v["image_2"]} == set(pair))
                least = min(used[s["id"]] for s in spots)
                region = self.random.choice([s["id"] for s in spots if used[s["id"]] == least])
            token = secrets.token_urlsafe(16)
            self.trials[token] = (experiment, run, *pair, list(pool), {s["id"] for s in spots}, region)
            while len(self.trials) > 1000:
                self.trials.popitem(last=False)
            shown = [dict(self._opaque(pool[name]), label=f"Image {i}") for i, name in enumerate(pair, 1)]
        result = dict(trial=token, blind=True, images=shown, regions=spots, region=region, progress=progress,
                      question=data.get("blind", {}).get("question") or QUESTION)
        result.update({k: data[k] for k in ("size", "window") if k in data})
        return result

    def vote(self, trial, choice, region):
        """Record 1, 2 or 0 (can't tell). A trial counts once. Returns the new progress."""
        if type(choice) is not int or choice not in (0, 1, 2):
            raise ValueError("choose 1, 2 or 0")
        with self.lock:
            experiment, run, first, second, pool, regions, _ = self.trials[trial]
            if region is not None and region not in regions:
                raise ValueError("unknown region")
            path = self.path(experiment, run)
            with path.open("a", newline="", encoding="utf-8") as f:
                out = csv.writer(f)
                if not f.tell():
                    out.writerow(COLUMNS)
                out.writerow([datetime.now().astimezone().isoformat(timespec="seconds"), first, second,
                              ("", first, second)[choice], region or ""])
            del self.trials[trial]
            return self._progress(experiment, run, pool, self.votes(experiment, run, pool))

    def undo(self, library, experiment, run, images=(), regions=()):
        """Remove the last vote in this pool from the CSV and re-open that exact pair."""
        data, pool, spots = self._select(library, experiment, run, images, regions)
        spot_ids = {s["id"] for s in spots}
        with self.lock:
            path = self.path(experiment, run)
            try:
                with path.open(newline="", encoding="utf-8") as f:
                    rows = list(csv.DictReader(f))
            except FileNotFoundError as exc:
                raise ValueError("no vote to undo") from exc
            idx = next((i for i in range(len(rows) - 1, -1, -1)
                        if rows[i]["image_1"] in pool and rows[i]["image_2"] in pool), None)
            if idx is None:
                raise ValueError("no vote to undo")
            last = rows.pop(idx)
            partial = path.with_suffix(".tmp")
            with partial.open("w", newline="", encoding="utf-8") as f:
                out = csv.writer(f)
                out.writerow(COLUMNS)
                for r in rows:
                    out.writerow([r[c] for c in COLUMNS])
            os.replace(partial, path)
            first, second = last["image_1"], last["image_2"]
            region = last["region"] if last["region"] in spot_ids else (spots[0]["id"] if spots else None)
            votes = [r for r in rows if r["image_1"] in pool and r["image_2"] in pool]
            progress = self._progress(experiment, run, pool, votes)
            token = secrets.token_urlsafe(16)
            self.trials[token] = (experiment, run, first, second, list(pool), spot_ids, region)
            while len(self.trials) > 1000:
                self.trials.popitem(last=False)
            shown = [dict(self._opaque(pool[name]), label=f"Image {i}") for i, name in enumerate((first, second), 1)]
        result = dict(trial=token, blind=True, images=shown, regions=spots, region=region, progress=progress,
                      question=data.get("blind", {}).get("question") or QUESTION)
        result.update({k: data[k] for k in ("size", "window") if k in data})
        return result

    def cut(self, trial, *, restore=False):
        """Take the images that keep losing out of the vote of this trial, or bring all of its images back."""
        with self.lock:
            experiment, run, _, _, pool, _, _ = self.trials[trial]
            votes = self.votes(experiment, run, pool)
            cuts = self._cuts(experiment, run)
            if restore:
                cuts = [i for i in cuts if i not in pool]
            else:
                cuts += [i for i in self._standing(experiment, run, pool, votes)[2] if i not in cuts]
            path = self.path(experiment, run).with_suffix(".cut.json")
            partial = path.with_suffix(".tmp")
            partial.write_text(json.dumps(cuts), encoding="utf-8")
            os.replace(partial, path)
            return self._progress(experiment, run, pool, votes)

    def results(self, library, experiment, run, images=()):
        """Identities and tallies. A tie counts half a win for each image."""
        _, pool, _ = self._select(library, experiment, run, images, ())
        with self.lock:
            votes = self.votes(experiment, run, pool)
            active = self._standing(experiment, run, pool, votes)[0]
        table = {name: dict(id=name, cut=name not in active, label=image["label"], votes=0, wins=0, ties=0) for name, image in pool.items()}
        pairs = {}
        for v in votes:
            names, winner = (v["image_1"], v["image_2"]), v["winner"]
            pair = pairs.setdefault(frozenset(names), {**dict.fromkeys(names, 0), "": 0})
            pair[winner] += 1
            for name in names:
                table[name]["votes"] += 1
                table[name]["wins"] += winner == name
                table[name]["ties"] += not winner
        for row in table.values():
            row["score"] = (row["wins"] + row["ties"] / 2) / row["votes"] if row["votes"] else None
        ranked = sorted(table.values(), key=lambda r: (not r["cut"], -1 if r["score"] is None else r["score"]),
                        reverse=True)
        order = [r["id"] for r in ranked]
        heads = [dict(a=a, b=b, a_wins=p[a], b_wins=p[b], ties=p[""]) for a, b in combinations(order, 2)
                 if (p := pairs.get(frozenset((a, b))))]
        return dict(votes=len(votes), decided=sum(bool(v["winner"]) for v in votes),
                    first=sum(v["winner"] == v["image_1"] for v in votes), images=ranked, pairs=heads,
                    file=self.path(experiment, run).name)
