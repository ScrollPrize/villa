"""A stepped read on axis 0 must give the same planes with and without the channel cache."""
import tempfile
import unittest

import numpy as np

from build_support import load_build
load_build()

from vc_reader.reader import ZarrReader
from vc_reader.reader.writer import ZarrWriter


class ChannelCacheSteppedTests(unittest.TestCase):
    def test_stepped_leading_axis_matches_numpy(self):
        shape = (16, 4, 4, 4)
        data = np.broadcast_to(np.arange(16, dtype=np.uint8).reshape(16, 1, 1, 1), shape).copy()
        selections = [slice(None, None, 2), slice(1, None, 3), slice(2, 11, 4), slice(2, 9)]
        for version in (2, 3):
            for chunk0 in (4, 16):
                with tempfile.TemporaryDirectory() as root:
                    writer = ZarrWriter.create(f'{root}/a', shape=shape, chunks=(chunk0, 4, 4, 4), dtype='u1',
                                               compressor='blosc', cname='zstd', level=1, version=version, separator='/')
                    writer[:] = data
                    for cache in (False, True):
                        with ZarrReader.open(f'{root}/a', threads=1) as reader:
                            if cache:
                                reader.request_channel_cache(list(range(shape[0])))
                            for sel in selections:
                                with self.subTest(version=version, chunk0=chunk0, cache=cache, sel=sel):
                                    np.testing.assert_array_equal(np.asarray(reader[sel]), data[sel])


if __name__ == '__main__':
    unittest.main()
