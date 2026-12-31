"""Reapply the graphical editor's decisions to the original local evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .choices import load_fit
from .cli import emit, trace
from .io import read_box


def apply(fit, source, decision_file, output):
    choices, report = load_fit(fit)
    doc = json.loads(Path(decision_file).read_text())
    if (
        doc.get("format") != "scrollphase-decisions-v1"
        or doc.get("graph_id") != report["graph_id"]
    ):
        raise ValueError("decisions belong to a different fit")
    answers = doc.get("answers")
    if not isinstance(answers, list) or any(
        not isinstance(q, list) or len(q) != 4 for q in answers
    ):
        raise ValueError("interval list required")
    if answers[: len(report["answers"])] != report["answers"]:
        raise ValueError("inherited decisions have changed")
    image = read_box(source, report["local_box_zyx"])
    data, r = trace(
        image,
        report["origin_zyx"],
        report["depth"],
        report["layers"],
        report["gap"],
        report["pitch"],
        report["weights"],
        report["reverse"],
        report["max_spread"],
        report["threshold"],
        margin=report["max_jump"],
        anchors=report["anchors"],
        replay=(choices, report, answers),
    )
    return emit(Path(output), r, data, choices)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fit", help="Original fit directory")
    p.add_argument("source", help="Original evidence array")
    p.add_argument("answers", help="Exported decisions JSON")
    p.add_argument("output", help="Fresh output directory")
    a = p.parse_args()
    r = apply(a.fit, a.source, a.answers, a.output)
    print(
        f"Checked {len(r['answers'])} decisions, primary cost {r['value']}, retained {r['retained']} vertices"
    )
