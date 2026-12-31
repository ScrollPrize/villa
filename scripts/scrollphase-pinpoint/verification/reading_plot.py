"""Rebuild the downstream evidence plot from per-winding counts, with no graphics libraries."""

from __future__ import annotations

import argparse
from pathlib import Path
from xml.sax.saxutils import escape


def render(wind, cohort):
    """Use one common scale, including all negative winding changes."""
    ink = "#102f33"
    accent = "#00675d"
    loss = "#9b400e"
    muted = "#415f62"
    line = "#d5e4e1"
    baseline = ("repair", "guided")
    groups = list(cohort)

    def column(k, m, f):
        return int(wind[k, m][f])

    def delta(k, m):
        return column(k, "pin", "hits") - column(k, m, "hits")

    def total(m, f="hits"):
        return sum(column(k, m, f) for k in groups)

    def signed(n):
        return ("+" if n > 0 else "−" if n < 0 else "") + f"{abs(n):,}"

    def color(n):
        return loss if n < 0 else accent if n > 0 else muted

    extrema = max(abs(delta(k, m)) for k in groups for m in baseline)
    zero = (513, 892)
    bar = 102 / max(1, extrema)
    same = all(
        column(k, m, "false") == column(k, "pin", "false")
        for k in groups
        for m in baseline
    )
    count = total("pin", "false")
    summary = (
        f"All three methods made {count:,} false calls each."
        if same
        else "Each method had a 5% false-call limit within each winding."
    )
    desc = " ".join(
        f"{k} changed by {signed(delta(k, 'repair'))} versus Repair and {signed(delta(k, 'guided'))} versus guided M7."
        for k in groups
    )
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="672" viewBox="0 0 1140 672" role="img" aria-labelledby="title desc">',
        '<title id="title">Known ink recovered after one simulated surface correction</title>',
        f'<desc id="desc">{escape(summary + " " + desc)}</desc>',
        '<rect width="1140" height="672" fill="#ffffff"/>',
        '<rect width="1140" height="121" fill="#0c2e32"/>',
        '<rect y="121" width="1140" height="4" fill="#62daca"/>',
        '<g font-family="DejaVu Sans, Arial, sans-serif">',
    ]

    def text(x, y, label, size=18, weight=400, fill=ink, anchor="start", spacing=0):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}" letter-spacing="{spacing}">{escape(label)}</text>'
        )

    def path(x, y, x2, y2, fill=line, w=1):
        svg.append(
            f'<path d="M{x} {y} L{x2} {y2}" stroke="{fill}" stroke-width="{w}"/>'
        )

    text(
        32,
        30,
        "SCROLLPHASE PINPOINT     /     READER V3",
        14,
        700,
        "#9ae3d7",
        spacing=1.3,
    )
    text(32, 69, "Known ink after one simulated surface correction", 31, 700, "#ffffff")
    text(32, 100, f"36 regions on three scrolls. {summary}", 18, 400, "#d3ede8")
    text(32, 165, "PAPYRUS", 14, 700, muted, spacing=1)
    text(159, 165, "TURN", 14, 700, muted, spacing=1)
    text(331, 165, "PIN HITS", 14, 700, muted, "end", 1)
    text(367, 165, "CHANGE VS REPAIR 1.0.0", 15, 700, muted, spacing=0.6)
    text(749, 165, "CHANGE VS GUIDED M7", 15, 700, muted, spacing=0.6)
    for i, k in enumerate(groups):
        s, w = k.split("-")
        y = 205 + 49 * i
        if i in (2, 3):
            svg.append(
                f'<rect x="22" y="{y - 23}" width="1096" height="49" fill="#f1f6f4"/>'
            )
        text(32, y + 6, f"P.Herc. {int(s[5:])}", 16, 400, muted)
        text(159, y + 6, w, 17, 700)
        text(331, y + 6, f"{column(k, 'pin', 'hits'):,}", 19, 400, ink, "end")
        for j, m in enumerate(baseline):
            d = delta(k, m)
            v = zero[j] + d * bar
            if d:
                x = min(zero[j], v)
                svg.append(
                    f'<rect x="{x:.2f}" y="{y - 8}" width="{abs(d) * bar:.2f}" height="16" fill="{color(d)}"/>'
                )
            text((711, 1090)[j], y + 6, signed(d), 18, 700, color(d), "end")
    for x in zero:
        path(x, 182, x, 473, "#73918e", 1.5)
    for y in (181, 280, 378, 476):
        path(22, y, 1118, y)
    for x in (348, 730):
        path(x, 144, x, 527)
    text(32, 511, "All six windings", 19, 700)
    text(331, 511, f"{total('pin'):,}", 21, 700, ink, "end")
    for j, m in enumerate(baseline):
        d = total("pin") - total(m)
        wins = sum(delta(k, m) > 0 for k in groups)
        text((368, 749)[j], 511, f"Higher on {wins} of 6", 16, 400, muted)
        text((711, 1090)[j], 511, signed(d), 21, 700, color(d), "end")
    svg.append('<rect x="0" y="535" width="1140" height="137" fill="#edf3f0"/>')
    text(
        32,
        563,
        "NET CHANGE AFTER OMITTING ONE WINDING AT A TIME",
        14,
        700,
        muted,
        spacing=0.8,
    )
    for j, m in enumerate(baseline):
        arr = [total("pin") - total(m) - delta(k, m) for k in groups]
        label = ("Repair 1.0.0", "Guided M7")[j]
        text((32, 560)[j], 595, label, 18, 700)
        text(
            (196, 714)[j],
            595,
            signed(min(arr)) + " to " + signed(max(arr)) + " hits",
            18,
            400,
        )
    text(
        32,
        628,
        "A hit is one annotated ink pixel. Bars share a scale and point left for losses and right for gains.",
        17,
        400,
        muted,
    )
    text(
        32,
        653,
        "The pin uses one depth from the intact surface. These counts measure pixel recovery, with no letter claims.",
        17,
        400,
        muted,
    )
    svg.append("</g></svg>")
    return ("\n".join(svg) + "\n").encode()


if __name__ == "__main__":
    from reading import COHORT, ROOT, rows

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("destination", type=Path)
    args = cli.parse_args()
    data = render(rows(ROOT / "winding.csv", "winding"), COHORT)
    with args.destination.open("xb") as f:
        f.write(data)
