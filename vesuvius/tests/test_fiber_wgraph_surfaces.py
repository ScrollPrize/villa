"""The winding stage's surfaces settings and the sign-run guard of surface contacts."""
import json

import numpy as np
import pytest

from vesuvius.neural_tracing.fiber_trace_3d.fiber_wgraph_surfaces import surface_arcs, surface_settings


def test_surface_settings_defaults_and_rejections():
    assert surface_settings({}) is None
    settings = surface_settings({'surfaces': {'contacts': 'c.bin'}})
    assert settings == dict(contacts='c.bin', weights=dict(contact=1., overlap=1.))
    assert surface_settings({'surfaces': {'contacts': 'c.bin', 'weights': {'overlap': 3}}})['weights']['overlap'] == 3.
    for bad in ({}, {'contacts': ''}, {'contacts': 'c.bin', 'v_offset': .3}, {'contacts': 'c.bin', 'weights': {'sign': 1}},
                {'contacts': 'c.bin', 'weights': {'contact': -1}}):
        with pytest.raises(ValueError):
            surface_settings({'surfaces': bad})


def test_contacts_of_another_sign_run_are_refused(tmp_path):
    contacts = tmp_path / 'contacts.bin'
    np.zeros((0, 12)).tofile(contacts)
    (tmp_path / 'contacts.bin.json').write_text(json.dumps(dict(statement=dict(sign_run='aaaa'), surface_uuids=[], fibers=[])))
    with pytest.raises(ValueError, match='sign run'):
        surface_arcs(dict(contacts=str(contacts), weights=dict(contact=1., overlap=1.)), [], [], None, 'bbbb', 0, .5, False)
