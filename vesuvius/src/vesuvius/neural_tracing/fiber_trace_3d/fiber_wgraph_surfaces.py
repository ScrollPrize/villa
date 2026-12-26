"""Surfaces (tifxyz patches) as winding nodes of the fiber winding stage.

``surfaces.contacts`` names what ``vc_fiber_surface_contacts`` wrote: fiber samples in front of or
behind stored surfaces with their measured winding distances, and points that overlapping surfaces
share. Every surface becomes one node after the fibers; the native builder
(vc_object_store/geometry/SurfaceWinding.hpp) turns all samples of one fiber/surface pair into one
relation (their median) and every overlapping pair into one equation. A surface lies on the H layer of its
sheet: a contact from a V fiber states the crossings' perpendicular offset more. Surfaces take part in no sign
constraint.
"""
import json
from pathlib import Path

import numpy as np

CONTACT_COLUMNS = 12
OVERLAP_COLUMNS = 9


def surface_settings(config):
    """``surfaces``: {contacts, weights: {contact, overlap}} or None. The weights are the total of one
    fiber/surface pair and of one overlapping pair (default 1 each, as one crossing's type weight). As the
    crossings, a pair is damped by the stage's ``winding_distance_weight`` (of its median measured distance)
    and a V fiber lies the stage's ``perpendicular_offset`` outward of the H layer the surfaces are on."""
    section = config.get('surfaces')
    if section is None:
        return None
    unknown = set(section) - {'contacts', 'weights'}
    if unknown:
        raise ValueError('Unknown surfaces settings: ' + ', '.join(sorted(unknown)))
    if not isinstance(section.get('contacts'), str) or not section['contacts']:
        raise ValueError('surfaces needs contacts: the output of vc_fiber_surface_contacts')
    weights = dict(contact=1., overlap=1.)
    unknown = set(section.get('weights') or {}) - set(weights)
    if unknown:
        raise ValueError('Unknown surfaces weights: ' + ', '.join(sorted(unknown)))
    weights.update(section.get('weights') or {})
    for name, value in weights.items():
        if not np.isfinite(value) or value < 0:
            raise ValueError(f'surfaces.weights.{name} must be a finite non-negative number')
    return dict(contacts=section['contacts'], weights={k: float(v) for k, v in weights.items()})


def _surface_grids(store, uuids, volume):
    """Every surface's grid in the volume's voxels, packed: rows, columns, points, valid."""
    from vc_object_store.locations import attached
    rows = np.empty(len(uuids), np.int64)
    columns = np.empty(len(uuids), np.int64)
    points = []
    valid = []
    with attached(store, read_only=True) as (session, attachment):
        for s, uuid in enumerate(uuids):
            grid = session.read_surface_grid(attachment, str(uuid), str(volume), 1.0, None, None, None)
            p = np.asarray(grid['points'], np.float32)
            rows[s], columns[s] = p.shape[0], p.shape[1]
            points.append(p.reshape(-1))
            valid.append(np.asarray(grid['valid'], np.uint8).reshape(-1))
    return rows, columns, np.ascontiguousarray(np.concatenate(points)), np.ascontiguousarray(np.concatenate(valid))


def surface_arcs(section, ids, family, paths, sign_run, surface_node, perpendicular_offset, damp):
    """Arcs from the solve's fibers to the surfaces (nodes ``surface_node`` + index) and between
    overlapping surfaces, with a report; the surface UUIDs in node order."""
    from .fiber_packed_priors import _geometry
    contacts = Path(section['contacts'])
    meta = json.loads(Path(str(contacts) + '.json').read_text())
    stated = meta['statement'].get('sign_run')
    if sign_run is None or str(stated).replace('-', '') != str(sign_run).replace('-', ''):
        raise ValueError(f'surfaces: the contacts were measured with the normals of sign run {stated}, '
                         f'this solve uses {sign_run}')
    surfaces = list(meta['surface_uuids'])
    rows = np.fromfile(contacts).reshape(-1, CONTACT_COLUMNS)
    overlaps = np.fromfile(str(contacts) + '.overlaps').reshape(-1, OVERLAP_COLUMNS)
    position = {str(fiber): index for index, fiber in enumerate(np.asarray(ids).tolist())}
    node = np.array([position.get(str(fiber), -1) for fiber in meta['fibers']], np.int64)
    fiber = node[rows[:, 0].astype(np.int64)]
    use = fiber >= 0
    rows = rows[use]
    fiber = fiber[use]
    grid_rows, grid_columns, points, valid = _surface_grids(meta['surfaces_store'], surfaces, meta['volume'])
    weights = section['weights']
    arcs = _geometry(paths).surface_winding_arcs(
        grid_rows, grid_columns, points, valid,
        np.ascontiguousarray(fiber), np.ascontiguousarray(rows[:, 2].astype(np.int64)),
        np.ascontiguousarray(rows[:, 1]), np.ascontiguousarray(rows[:, 3]), np.ascontiguousarray(rows[:, 4]),
        np.ascontiguousarray(rows[:, 5:8]), np.ascontiguousarray(rows[:, 8].astype(np.int64)),
        np.ascontiguousarray(rows[:, 9]),
        np.ascontiguousarray(overlaps[:, 0].astype(np.int64)), np.ascontiguousarray(overlaps[:, 1].astype(np.int64)),
        np.ascontiguousarray(overlaps[:, 2]), np.ascontiguousarray(overlaps[:, 3]),
        np.ascontiguousarray(overlaps[:, 4]), np.ascontiguousarray(overlaps[:, 5]),
        np.ascontiguousarray(overlaps[:, 6:9]), np.ascontiguousarray(np.asarray(family, np.int64)),
        surface_node=int(surface_node), contact_weight=weights['contact'], overlap_weight=weights['overlap'],
        vertical_offset=float(perpendicular_offset), damp_by_winding_distance=bool(damp))
    report = dict(arcs['counts'], surfaces=len(surfaces), contacts_outside_solve=int((~use).sum()),
                  fibers_with_contact=int(len(np.unique(arcs['pair_fiber']))),
                  surfaces_with_contact=int(len(np.unique(arcs['pair_surface']))))
    return dict(a=np.asarray(arcs['a'], np.int64), b=np.asarray(arcs['b'], np.int64),
                target=np.asarray(arcs['target'], np.int64), weight=np.asarray(arcs['weight'], np.float64)), \
        report, surfaces
