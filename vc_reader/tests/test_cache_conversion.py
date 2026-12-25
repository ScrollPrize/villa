from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from vc_reader.reader import cache_conversion as conversion
from vc_reader.reader import open_zarr
from vc_reader.cli import main


class CacheConversionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def array(self, dtype='u1', separator='/', name='array'):
        path = self.root / name
        path.mkdir()
        path.chmod(0o750)
        meta = dict(zarr_format=2, shape=[3, 4, 4], chunks=[2, 4, 4], dtype=np.dtype(dtype).str,
                    compressor=None, filters=None, order='C', fill_value=0,
                    dimension_separator=separator)
        (path / '.zarray').write_text(json.dumps(meta))
        (path / '.zattrs').write_text(json.dumps({'custom': {'retain': True}}))
        chunk = path / ('0/0/0' if separator == '/' else '0.0.0')
        chunk.parent.mkdir(parents=True, exist_ok=True)
        raw = (np.arange(32).reshape(2, 4, 4) * 7).astype(dtype)
        chunk.write_bytes(raw.tobytes())
        marker = path / ('1/0/0.missing' if separator == '/' else '1.0.0.missing')
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.touch()
        return path, meta, raw, chunk, marker

    def assert_original(self, path, meta, raw, chunk):
        self.assertEqual(json.loads((path / '.zarray').read_text()), meta)
        self.assertEqual(chunk.read_bytes(), raw.tobytes())
        self.assertFalse(list(self.root.glob('.array.delta3d-*')))

    def test_roundtrip_byteorders_separators_markers_and_cache_metadata(self):
        for i, (dtype, sep) in enumerate([('u1', '/'), ('<u2', '.'), ('>u2', '/')]):
            with self.subTest(dtype=dtype, separator=sep):
                path, meta, raw, chunk, marker = self.array(dtype, sep, f'array{i}')
                result = conversion.convert_array(path, workers=2, progress=None)
                self.assertEqual(result['before_bytes'], raw.nbytes)
                self.assertEqual(path.stat().st_mode & 0o777, 0o750)
                self.assertEqual(result['after_bytes'], chunk.stat().st_size)
                self.assertEqual(chunk.read_bytes()[:4], b'D3D1')
                self.assertEqual(chunk.read_bytes()[6], 1)
                self.assertEqual(json.loads((path / '.zarray').read_text())['dtype'], meta['dtype'])
                self.assertTrue(marker.exists())
                self.assertEqual(json.loads((path / '.zattrs').read_text()), {'custom': {'retain': True}})
                with open_zarr(str(path), threads=1) as reader:
                    np.testing.assert_array_equal(reader[:2], raw)
                self.assertIsNone(conversion.convert_array(path, progress=None))

    def test_dry_run_and_cli_do_not_fetch_catalog_or_modify_array(self):
        path, meta, raw, chunk, _ = self.array()
        with patch('vc_reader.cli.Catalog.load', side_effect=AssertionError('network')):
            self.assertEqual(main(['compress-cache', str(self.root), '--dry-run']), 0)
        self.assert_original(path, meta, raw, chunk)

    def test_failure_and_interruption_keep_original(self):
        for failure in [RuntimeError('encode failed'), KeyboardInterrupt()]:
            path, meta, raw, chunk, _ = self.array(name='array' + type(failure).__name__)
            with patch.object(conversion, '_convert_chunk', side_effect=failure):
                with self.assertRaises(type(failure)):
                    conversion.convert_array(path, workers=1, progress=None)
            self.assert_original(path, meta, raw, chunk)

    def test_truncated_chunk_is_rejected_before_conversion(self):
        path, meta, raw, chunk, _ = self.array()
        chunk.write_bytes(b'short')
        with self.assertRaisesRegex(ValueError, 'expected 32'):
            conversion.convert_array(path, progress=None)
        self.assertEqual(chunk.read_bytes(), b'short')
        self.assertEqual(json.loads((path / '.zarray').read_text()), meta)

    def test_changed_source_aborts_before_publication(self):
        path, meta, raw, chunk, _ = self.array()
        original = conversion._convert_chunk
        def changed(*args):
            result = original(*args)
            (path / 'new.missing').touch()
            return result
        with patch.object(conversion, '_convert_chunk', side_effect=changed):
            with self.assertRaisesRegex(RuntimeError, 'source array changed'):
                conversion.convert_array(path, workers=1, progress=None)
        self.assert_original(path, meta, raw, chunk)

    def test_failed_exchange_keeps_original(self):
        path, meta, raw, chunk, _ = self.array()
        real_exchange = conversion._exchange
        def exchange(a, b):
            if a == path:
                raise OSError('exchange failed')
            real_exchange(a, b)
        with patch.object(conversion, '_exchange', side_effect=exchange):
            with self.assertRaisesRegex(OSError, 'exchange failed'):
                conversion.convert_array(path, workers=1, progress=None)
        self.assert_original(path, meta, raw, chunk)

    def test_empty_array_report_and_second_run(self):
        path, meta, _, chunk, marker = self.array()
        chunk.unlink()
        report = self.root / 'report.json'
        rows = conversion.compress_cache(self.root, report=report, progress=None)
        self.assertEqual(rows[0]['chunks'], 0)
        self.assertEqual(rows[0]['after_bytes'], 0)
        self.assertTrue(marker.exists())
        self.assertEqual(json.loads(report.read_text())['arrays'], rows)
        self.assertEqual(conversion.compress_cache(self.root, progress=None), [])

    def run_cli(self, args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(args)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_empty_root_is_refused_and_touches_nothing(self):
        path, meta, raw, chunk, _ = self.array()
        cwd = os.getcwd()
        try:
            os.chdir(self.root)
            for root in ['', '   ']:
                with self.subTest(root=repr(root)):
                    with self.assertRaisesRegex(ValueError, 'root must not be empty'):
                        conversion.compress_cache(root, dry_run=True, progress=None)
                    code, _, stderr = self.run_cli(['compress-cache', root, '--dry-run'])
                    self.assertEqual(code, 1)
                    self.assertIn('root must not be empty', stderr)
        finally:
            os.chdir(cwd)
        self.assert_original(path, meta, raw, chunk)

    def test_explicit_current_and_empty_dirs_still_work(self):
        path, meta, raw, chunk, _ = self.array()
        cwd = os.getcwd()
        try:
            os.chdir(self.root)
            code, stdout, _ = self.run_cli(['compress-cache', '.', '--dry-run'])
        finally:
            os.chdir(cwd)
        self.assertEqual(code, 0)
        self.assertIn('Total: 1 arrays', stdout)
        empty = self.root / 'empty'
        empty.mkdir()
        code, stdout, _ = self.run_cli(['compress-cache', str(empty), '--dry-run'])
        self.assertEqual(code, 0)
        self.assertIn('Total: 0 arrays', stdout)
        self.assert_original(path, meta, raw, chunk)

    def test_empty_report_path_is_refused(self):
        self.array()
        with self.assertRaisesRegex(ValueError, 'report path must not be empty'):
            conversion.compress_cache(self.root, dry_run=True, report='', progress=None)
        code, _, stderr = self.run_cli(
            ['compress-cache', str(self.root), '--dry-run', '--report', ''])
        self.assertEqual(code, 1)
        self.assertIn('report path must not be empty', stderr)
        report = self.root / 'report.json'
        code, _, _ = self.run_cli(
            ['compress-cache', str(self.root), '--dry-run', '--report', str(report)])
        self.assertEqual(code, 0)
        self.assertTrue(report.exists())

    def test_inapplicable_cli_arguments_are_refused_before_catalog_load(self):
        cases = [
            (['volumes', 'PHercParis4', '--resolve'], '--resolve requires --resolution'),
            (['volumes', 'PHercParis4', '--rel-tol', '-0.5'], '--rel-tol requires --resolution'),
            (['volumes', 'PHercParis4', '--rel-tol', '0.01'], '--rel-tol requires --resolution'),
            (['labels', 'PHercParis4', '--label-set', ''], '--label-set must not be empty'),
            (['labels', 'PHercParis4', '--label-set', '  '], '--label-set must not be empty'),
        ]
        for args, message in cases:
            with self.subTest(args=args):
                with patch('vc_reader.cli.Catalog.load', side_effect=AssertionError('catalog load')):
                    code, stdout, stderr = self.run_cli(args)
                self.assertEqual(code, 1)
                self.assertEqual(stdout, '')
                self.assertIn(message, stderr)

    def test_budgeted_and_consolidated_stores_are_rejected(self):
        path, _, _, _, _ = self.array()
        for name in ['.vc_reader_cache.sqlite3', '.zmetadata']:
            file = self.root / name
            file.touch()
            with self.assertRaises(ValueError):
                conversion.convert_array(path, progress=None)
            file.unlink()


if __name__ == '__main__':
    unittest.main()
