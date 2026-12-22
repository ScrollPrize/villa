"""Score winding solves against a solved scaffold, through the scaffold x volume cross constraints.

The reference is a ``scaffold_reference`` (``constraints``: the ``field_comparison`` dump of
``vc_scaffold_solve``; ``windings``: that scaffold's solve; optional ``pieces``). A scaffold in pieces (a
solve on its links alone: every link region one rigid piece) numbers each piece on its own, so the
numbering says nothing about where one piece sits against another. Every piece is therefore scored at its
own best offset: the offset, within ``search`` windings of the piece's most frequent perpendicular residual,
that meets most of its sign constraints (nearest that centre on ties). A piece without perpendicular rows
searches around the most frequent residual of all of them. A scaffold in one piece is scored at one offset.

Measures, per solve (volume fibers in the solve's largest component only):

* sign constraints met (``w_v - w_s - target`` on the stated side of the piece's offset);
* perpendicular steps met exactly / off by one / off by more;
* the same by the scaffold fiber's placed winding (its scaffold winding plus its piece's offset against
  piece 0, the largest), in ``bands`` and optionally per winding;
* each piece's offset against piece 0.
"""
import collections
import json
from pathlib import Path

import numpy as np

from .fiber_wgraph_geometry import SCAFFOLD_REFERENCE_KINDS, read_scaffold_reference


def _mode(values):
    return collections.Counter(np.asarray(values, np.int64).tolist()).most_common(1)[0][0]


def score(reference, winding, placed, search=12):
    """Score one solve. ``reference`` is ``read_scaffold_reference``'s result; ``winding`` and ``placed`` are
    per volume fiber of ``reference['volume']`` (``placed``: in the solve's largest component)."""
    rows, piece = reference['rows'], reference['piece']
    scaffold = rows[:, 0].astype(np.int64); volume = rows[:, 1].astype(np.int64); kind = rows[:, 2].astype(np.int64)
    K = SCAFFOLD_REFERENCE_KINDS
    use = (piece[scaffold] >= 0) & np.asarray(placed, bool)[volume]
    raw = np.asarray(winding, np.int64)[volume] - reference['winding'][scaffold] - rows[:, 3].astype(np.int64)
    perpendicular = use & (kind == K['perpendicular'])
    sign = use & ((kind == K['sign_at_least']) | (kind == K['sign_at_most']))
    side = np.where(kind == K['sign_at_least'], 1, -1)
    if not perpendicular.any() and not sign.any():
        raise ValueError('scaffold eval: no cross constraint joins the scaffold and the solve')
    owner = piece[scaffold]
    centre = np.full(reference['pieces'], _mode(raw[perpendicular]) if perpendicular.any() else 0, np.int64)
    for p in np.unique(owner[perpendicular]):
        centre[p] = _mode(raw[perpendicular & (owner == p)])
    shifts = np.arange(-search, search + 1)
    hits = np.zeros((reference['pieces'], len(shifts)), np.int64)
    for column, shift in enumerate(shifts):
        np.add.at(hits[:, column], owner[sign], side[sign] * (raw[sign] - centre[owner[sign]] - shift) >= 0)
    offset = centre + shifts[np.argmax(hits * (len(shifts) + 1) - np.abs(shifts)[None], 1)]
    residual = raw - np.where(owner >= 0, offset[np.maximum(owner, 0)], 0)
    placed_winding = reference['winding'] + np.where(piece >= 0, offset[np.maximum(piece, 0)] - offset[0], 0)
    return dict(sign=sign, perpendicular=perpendicular, met=side * residual >= 0, residual=residual,
                offset=offset - offset[0], placed_winding=placed_winding, scaffold=scaffold)


def summary(scored, rows=None):
    """Sign constraints met and perpendicular steps, over ``rows`` (a mask; default all)."""
    rows = np.ones(len(scored['met']), bool) if rows is None else rows
    sign, perpendicular = scored['sign'] & rows, scored['perpendicular'] & rows
    step = np.abs(scored['residual'][perpendicular])
    share = lambda part, whole: float(100 * part / whole) if whole else None
    return dict(sign_constraints=int(sign.sum()), sign_met=int(scored['met'][sign].sum()),
                sign_met_percent=share(scored['met'][sign].sum(), sign.sum()),
                perpendicular=int(perpendicular.sum()), step_exact_percent=share((step == 0).sum(), len(step)),
                step_off_one_percent=share((step == 1).sum(), len(step)), step_off_more_percent=share((step > 1).sum(), len(step)))


def evaluate(reference, winding, placed, bands=None, per_winding=False, search=12):
    scored = score(reference, winding, placed, search=search)
    at = scored['placed_winding'][scored['scaffold']]
    used = scored['sign'] | scored['perpendicular']
    if bands is None:
        edges = np.linspace(at[used].min(), at[used].max() + 1, 6).astype(np.int64)
        bands = [(int(edges[i]), int(edges[i + 1]) - 1) for i in range(5)]
    report = dict(total=summary(scored), bands={f'{lo}-{hi}': summary(scored, (at >= lo) & (at <= hi)) for lo, hi in bands},
                  piece_offsets={int(p): int(o) for p, o in enumerate(scored['offset'])})
    if per_winding:
        report['per_winding'] = {int(w): summary(scored, at == w) for w in np.unique(at[used])}
    return report


def tables(reports):
    """Markdown: the summary per solve, then sign constraints met by band of placed scaffold windings."""
    percent = lambda value: '-' if value is None else f'{value:.1f} %'
    lines = ['| Solve | Sign constraints met | Perpendicular step exact | off by one | off by more | Pieces off piece 0 |',
             '|---|---|---|---|---|---|']
    for label, r in reports.items():
        t = r['total']; moved = collections.Counter(o for p, o in r['piece_offsets'].items() if p)
        lines.append(f"| {label} | {percent(t['sign_met_percent'])} of {t['sign_constraints']:,} | {percent(t['step_exact_percent'])} | "
                     f"{percent(t['step_off_one_percent'])} | {percent(t['step_off_more_percent'])} | "
                     + (', '.join(f'{o:+d}: {n}' for o, n in sorted(moved.items())) or '-') + ' |')
    names = list(next(iter(reports.values()))['bands'])
    lines += ['', 'Sign constraints met, by the scaffold fiber\'s placed winding:', '',
              '| Solve | ' + ' | '.join(f'windings {b}' for b in names) + ' |', '|---|' + '---|' * len(names)]
    for label, r in reports.items():
        lines.append(f'| {label} | ' + ' | '.join(f"{percent(r['bands'][b]['sign_met_percent'])} of {r['bands'][b]['sign_constraints']:,}"
                                               for b in names) + ' |')
    for label, r in reports.items():
        if 'per_winding' not in r: continue
        lines += ['', f'{label}, per placed scaffold winding:', '', '| Winding | Sign constraints | Met | Perpendicular | Step exact |',
                  '|---|---|---|---|---|']
        for w, s in r['per_winding'].items():
            lines.append(f"| {w} | {s['sign_constraints']:,} | {percent(s['sign_met_percent'])} | {s['perpendicular']:,} | {percent(s['step_exact_percent'])} |")
    return '\n'.join(lines)


def solve_windings(store, volume):
    """Windings of the solve in ``store`` for the fiber ids ``volume``, and whether each is in its largest component."""
    from .fiber_wgraph_stages import _selected_run, _fiber_columns
    columns = _fiber_columns(str(store), _selected_run(str(store), 'winding', None), None,
                             required=('selected_winding', 'component'))
    ids = np.asarray(columns['ids']).astype(str); order = np.argsort(ids); ids = ids[order]
    volume = np.asarray(volume, str); at = np.clip(np.searchsorted(ids, volume), 0, len(ids) - 1)
    valid = (np.asarray(columns['component_valid'], bool) & np.asarray(columns['selected_winding_valid'], bool))[order]
    known = (ids[at] == volume) & valid[at]
    component = np.asarray(columns['component'], np.int64)[order][at]
    placed = known & (component == _mode(component[known])) if known.any() else known
    return np.asarray(columns['selected_winding'], np.int64)[order][at], placed


def run(settings):
    """CLI entry: ``reference`` {constraints, windings, pieces}, ``solves`` {label: store}; optional ``bands``
    [[lo, hi], ...] (inclusive), ``per_winding``, ``search`` and ``output`` (JSON of the reports)."""
    reference = read_scaffold_reference(settings['reference'])
    reports = {}
    for label, store in settings['solves'].items():
        winding, placed = solve_windings(store, reference['volume'])
        reports[label] = evaluate(reference, winding, placed, bands=settings.get('bands'),
                                  per_winding=bool(settings.get('per_winding')), search=int(settings.get('search', 12)))
    if settings.get('output'):
        Path(settings['output']).write_text(json.dumps(reports, indent=1))
    return reports
