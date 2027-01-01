"""Reader, process and interpolation contracts; no winding-accuracy claims."""
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pytest
from scipy import ndimage
from vc_reader import tifxyz

from lasagna import offset_ct_snap as ocs
from lasagna import snap_offset_surface as cli
from test_offset_ct_snap import world, args, grid, gap_fit, block, ORG
from test_review_contract import SECRETS

# The child processes are started by path, so they must not depend on pytest's working directory.
REPO_ROOT = Path(__file__).resolve().parents[2]
CLI_SCRIPT = str(REPO_ROOT / 'lasagna' / 'snap_offset_surface.py')


def test_real_http_error_body_does_not_echo_credentials(world):
    requests = []
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            body = ('403 access denied: ' + ' '.join(SECRETS)).encode()
            self.send_response(403)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def log_message(self, *unused):
            pass
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, name='test-ct-403')
    thread.start()
    child = None
    try:
        remote = (f'http://user:{SECRETS[1]}@127.0.0.1:{server.server_port}/'
                  f'{SECRETS[3]}?token={SECRETS[0]}#{SECRETS[2]}')
        child = subprocess.Popen([sys.executable, '-B', CLI_SCRIPT,
                                  *args(world, ct=remote)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        stdout, stderr = child.communicate(timeout=20)
        assert child.returncode == 3 and requests
        assert all(s.encode() not in stdout + stderr for s in SECRETS)
        assert b'127.0.0.1' in stderr
        assert not (world['tmp'] / 'out.tifxyz').exists()
    finally:
        if child is not None and child.poll() is None:
            child.terminate(); child.wait(timeout=5)
        server.shutdown(); server.server_close(); thread.join(timeout=5)
        assert not thread.is_alive()


def test_real_http_success_keeps_private_locator_out_of_all_shareable_outputs(world):
    requests = []
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = urlsplit(self.path).path
            requests.append(path)
            prefix = '/'+SECRETS[3]
            if not path.startswith(prefix+'/'):
                self.send_error(404); return
            relative = path[len(prefix)+1:]
            target = Path(world['ct'])/relative
            if '..' in Path(relative).parts or not target.is_file():
                self.send_error(404); return
            body = target.read_bytes()
            self.send_response(200); self.send_header('Content-Length',str(len(body)))
            self.end_headers(); self.wfile.write(body)
        def log_message(self,*unused): pass
    server = ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread = threading.Thread(target=server.serve_forever,name='test-ct-success'); thread.start()
    child = None
    try:
        remote = f'http://user:{SECRETS[1]}@127.0.0.1:{server.server_port}/{SECRETS[3]}?token={SECRETS[0]}#{SECRETS[2]}'
        child = subprocess.Popen([sys.executable,'-B',CLI_SCRIPT,*args(world,ct=remote)],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        stdout,stderr = child.communicate(timeout=20)
        assert child.returncode==0 and requests, stderr.decode()
        out = world['tmp']/'out.tifxyz'
        shared = stdout+stderr+(out/'snap_report.json').read_bytes()+(out/'meta.json').read_bytes()
        assert all(s.encode()not in shared for s in SECRETS)
        assert np.asarray(tifxyz.read(out,mask=True).valid).sum()>0
    finally:
        if child is not None and child.poll() is None:
            child.terminate(); child.wait(timeout=5)
        server.shutdown(); server.server_close(); thread.join(timeout=5)
        assert not thread.is_alive()


def small_output():
    x, y = np.meshgrid(np.arange(3.) + 2, np.arange(3.) + 2, indexing='ij')
    xyz = np.stack([x, y, np.full_like(x, 4)], -1)
    state = np.ones((3, 3), np.int8)
    meta = {'type': 'seg', 'format': 'tifxyz', 'scale': [1., 1.]}
    report = {'accepted': True, 'winding_verified': False, 'delivery_basis': 'air_gap'}
    return xyz, state, meta, report


@pytest.mark.parametrize('phase', ['tiff', 'report'])
@pytest.mark.parametrize('signum', [signal.SIGTERM, signal.SIGKILL])
def test_interrupted_writer_does_not_publish_or_block_retry(tmp_path, phase, signum):
    destination, ready = tmp_path / 'result.tifxyz', tmp_path / 'ready'
    code = '''
import sys,time
from pathlib import Path
from vc_reader import images
from lasagna import snap_offset_surface as cli
from test_publication_and_sampling import small_output
destination,ready,phase=map(str,sys.argv[1:])
def wait():
 Path(ready).write_text('ready')
 time.sleep(60)
if phase=='tiff':
 original=images.write_tiff
 def write(path,*a,**k):
  original(path,*a,**k);wait()
 images.write_tiff=write
else:
 original=cli._write_json
 def write(path,*a,**k):
  original(path,*a,**k)
  if path.name=='snap_report.json':wait()
 cli._write_json=write
cli.write_surface(Path(destination),*small_output())
'''
    env = os.environ.copy()
    python_paths = [str(REPO_ROOT / 'lasagna' / 'tests'), str(REPO_ROOT / 'lasagna'), str(REPO_ROOT)]
    if env.get('PYTHONPATH'):
        python_paths.append(env['PYTHONPATH'])
    env['PYTHONPATH'] = os.pathsep.join(python_paths)
    child = subprocess.Popen([sys.executable, '-B', '-c', code, str(destination), str(ready), phase],
                             env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        deadline = time.monotonic() + 15
        while not ready.exists() and child.poll() is None and time.monotonic() < deadline:
            time.sleep(.02)
        assert ready.exists(), child.communicate(timeout=2)
        assert not destination.exists()
        # The writer is still alive: another producer must not publish over it.
        with pytest.raises(cli.InputError, match='another writer'):
            cli.write_surface(destination, *small_output())
        child.send_signal(signum)
        child.communicate(timeout=10)
        assert child.returncode != 0
        assert not destination.exists()
        cli.write_surface(destination, *small_output())
        assert np.asarray(tifxyz.read(destination, mask=True).valid).sum() == 9
        assert (destination / 'snap_report.json').is_file()
    finally:
        if child.poll() is None:
            child.kill(); child.communicate(timeout=5)


def test_completed_destination_is_immutable_even_if_empty(tmp_path):
    out = tmp_path / 'out'; out.mkdir()
    with pytest.raises(cli.InputError, match='exists'):
        cli.write_surface(out, *small_output())
    assert list(out.iterdir()) == []
    source = tmp_path / 'stage'; source.mkdir(); (source / 'new').write_text('candidate')
    with pytest.raises(cli.InputError, match='exists'):
        cli._rename_noreplace(source, out)
    assert list(out.iterdir()) == [] and (source / 'new').is_file()


def test_completed_result_and_report_are_not_overwritten(tmp_path):
    out = tmp_path / 'out'; cli.write_surface(out, *small_output())
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir()}
    with pytest.raises(cli.InputError, match='exists'):
        cli.write_surface(out, *small_output())
    assert before == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir()}


def test_error_after_atomic_commit_preserves_the_complete_result(tmp_path,monkeypatch):
    out=tmp_path/'out';original=cli._fsync_directory
    def fail_parent(path):
        if path==tmp_path:raise OSError('injected post-commit directory fsync failure')
        return original(path)
    with monkeypatch.context()as m:
        m.setattr(cli,'_fsync_directory',fail_parent)
        with pytest.raises(cli.InputError,match='inspect the destination'):
            cli.write_surface(out,*small_output())
    assert np.asarray(tifxyz.read(out,mask=True).valid).sum()==9
    assert(out/'snap_report.json').is_file()
    with pytest.raises(cli.InputError,match='exists'):
        cli.write_surface(out,*small_output())


def test_all_json_is_written_after_four_tiffs_and_metadata_is_last(tmp_path, monkeypatch):
    original = cli._write_json; seen = []
    def record(path, value):
        assert all((path.parent / n).is_file() for n in ('x.tif','y.tif','z.tif','snap_state.tif'))
        seen.append(path.name)
        return original(path, value)
    monkeypatch.setattr(cli, '_write_json', record)
    cli.write_surface(tmp_path / 'out', *small_output())
    assert seen == ['snap_report.json', 'meta.json']


def test_raw_crop_budget_stops_before_reading(monkeypatch):
    from vc_reader import reader
    class Huge:
        shape = (10000,10000,10000); dtype = np.dtype('uint8'); chunks = (128,128,128)
        def __getitem__(self, item):
            pytest.fail('the crop must not be allocated above the limit')
    monkeypatch.setattr(reader, 'open_zarr', lambda _: Huge())
    with pytest.raises(cli.InputError, match='exceeding'):
        cli.ct_crop('local.zarr', [0,0,0], [2000,2000,2000])


def test_samples_beyond_roi_interpolation_halo_do_not_affect_local_vote_or_mesh():
    a = block(); b = a.copy(); b[:79] = 255; b[271:] = 255
    # One adjacent voxel can contribute to trilinear interpolation at an ROI edge.
    b[:,:79] = 255; b[:,141:] = 255; b[:,:,:79] = 255; b[:,:,141:] = 255
    roi = [[80,80,80], [140,140,270]]
    first = ocs.snap_offset_surface(grid(150),gap_fit(),a,ORG,1,roi_bounds_xyz=roi)
    second = ocs.snap_offset_surface(grid(150),gap_fit(),b,ORG,1,roi_bounds_xyz=roi)
    assert first['accepted'] and second['accepted']
    for key in ('state', 'domain', 'xyz'):
        assert np.array_equal(first[key], second[key])
    assert first['evidence'] == second['evidence']


def test_exact_segment_minimum_against_independent_dense_trilinear_samples():
    rng = np.random.default_rng(921)
    vol = rng.integers(0,256,(7,8,9),dtype=np.uint8)
    a = rng.uniform([0,0,0],[8,7,6],(100,3)); b = rng.uniform([0,0,0],[8,7,6],(100,3))
    minimum = ocs.segment_min_ct(a,b,vol,np.zeros(3))
    t = np.linspace(0,1,10001)
    points = a[:,None,:] + (b-a)[:,None,:] * t[None,:,None]
    # Independent implementation of the eight corner weights, not map_coordinates.
    lower = np.floor(points).astype(int); upper = np.minimum(lower + 1, np.array(vol.shape[::-1])-1)
    f = points-lower; values = np.zeros(points.shape[:2])
    for dx in (0,1):
        for dy in (0,1):
            for dz in (0,1):
                x = upper[...,0] if dx else lower[...,0]
                y = upper[...,1] if dy else lower[...,1]
                z = upper[...,2] if dz else lower[...,2]
                weight = (f[...,0] if dx else 1-f[...,0])*(f[...,1] if dy else 1-f[...,1])*(f[...,2] if dz else 1-f[...,2])
                values += vol[z,y,x]*weight
    dense = values.min(axis=1)
    assert np.all(minimum <= dense + 1e-7)
    # Dense samples can miss a corner minimum by O(step); no overclaim of equality.
    assert np.all(dense - minimum < .15)


def test_segment_boundary_constant_and_invalid_cases():
    vol = np.full((4,4,4),200,np.uint8)
    a = np.array([[0,0,0],[2,2,2],[0,0,0],[np.nan,0,0]])
    b = np.array([[3,3,3],[2,2,2],[4,0,0],[1,1,1]])
    result = ocs.segment_min_ct(a,b,vol,np.zeros(3))
    assert np.allclose(result[:2],200) and np.isneginf(result[2:]).all()


def test_refusal_report_and_saved_state_have_one_denominator(world):
    assert cli.main(args(world, fit='stay')) == 2
    out = world['tmp']/'out.tifxyz'; rep = json.loads((out/'snap_report.json').read_text())
    valid = np.asarray(tifxyz.read(out, mask=True).valid)
    assert not valid.any() and rep['delivered'] == 0
    assert rep['not_delivered'] == rep['vertices_in_domain']
    assert rep['evidence']['final_eligible_vertices'] == rep['vertices_in_domain']
    assert rep['winding_verified'] is False
