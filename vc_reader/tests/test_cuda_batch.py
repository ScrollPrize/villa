"""Batch independence and CUDA stage coverage."""
from pathlib import Path
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
from build_support import load_build
load_build()

from vc_reader import transforms as A, cuda


@unittest.skipUnless(torch.cuda.is_available() and A._transforms.cuda_available(), 'CUDA build and device required')
class CudaBatchTests(unittest.TestCase):
    def compare(self, transform, sample, *, targets=None, seeds=(3, 19, 107), params=None):
        pipeline = A.Pipeline(transform if isinstance(transform, list) else [transform],
                              targets=targets, backend='cuda', compact=False)
        source = {key: torch.from_numpy(value.copy()).cuda() for key, value in sample.items()}
        saved = {key: value.clone() for key, value in source.items()}
        result = pipeline.batch(source, seeds=seeds, params=params)
        for b, seed in enumerate(seeds):
            named = None if params is None else {k: values[b] for k, values in params.items()}
            single = pipeline({key: cuda.wrap(value[b]) for key, value in source.items()}, seed=seed, params=named)
            self.assertEqual(result.keys(), single.keys())
            for key, value in single.items():
                torch.testing.assert_close(result[key][b], torch.from_dlpack(value), atol=6e-5, rtol=1e-5)
        # Repartitioning a batch must not couple RNG or statistics across samples.
        tail_params = None if params is None else {k: values[1:] for k, values in params.items()}
        tail = pipeline.batch({key: value[1:] for key, value in source.items()}, seeds=seeds[1:], params=tail_params)
        for key in result:
            torch.testing.assert_close(result[key][1:], tail[key], atol=6e-5, rtol=1e-5)
        for key in source:
            torch.testing.assert_close(source[key], saved[key], atol=0, rtol=0)
        return result

    def test_pointwise_filters_geometry_and_statistics(self):
        from test_dimensions import image_transforms
        rng = np.random.default_rng(42)
        for shape in ((7, 11), (5, 7, 11)):
            image = rng.uniform(.1, .9, (3, 2, *shape)).astype(np.float32)
            reference = rng.uniform(.1, .9, (1, *shape)).astype(np.float32)
            transforms = image_transforms(reference)
            if len(shape) == 3:
                transforms = [t for t in transforms if t._constructor.__name__ != 'CLAHE']
                transforms.append(A.CLAHE(tile_shape=(3, 4, 5), bins=16))
            transforms += [
                A.BrightnessAdd((-.2, .2)), A.BrightnessMultiply((.8, 1.2)),
                A.Contrast(), A.Gamma(), A.Invert(), A.GaussianNoise(.03), A.RicianNoise(.03),
                A.GaussianBlur((.2, 1.2)), A.MedianFilter(3), A.MedianFilter(3, quantize=True),
                A.Sharpen(), A.LocalContrast(), A.LocalGamma(), A.LocalSmoothing(),
                A.BrightnessGradient(), A.BlankRectangle(size=3, value='median'),
                A.ClipOutliers(), A.SliceIllumination(axis='y'),
                A.Smear(axis='y', shift=(1,) if len(shape)==2 else (1, 0)),
                A.Flip(), A.Affine(degrees=7), A.Elastic(magnitude=1), A.LowResolution(.7),
                A.Rotate90(planes=['yx'], turns=[2]), A.CropPad(shape), A.SheetCompression(),
                A.Normalize('minmax'), A.Normalize('zscore'), A.Normalize('zscore', nonzero=False),
                A.Normalize('percentile'),
                A.GridDropout(), A.StripeMasking(), A.ForegroundDropout(), A.ObjectDropout(),
            ]
            for transform in transforms:
                with self.subTest(shape=shape, transform=repr(transform)):
                    self.compare(transform, {'image': image, 'mask': (image[:, :1]>.5).astype(np.int16)})

    def test_variable_parameters_and_skipped_stages(self):
        image = np.random.default_rng(9).random((3, 2, 9, 13), dtype=np.float32)
        self.compare(A.GaussianBlur(A.Param('sigma')), {'image': image}, params={'sigma': [0., .3, 2.]})
        self.compare(A.BrightnessAdd(.1, p=.5, p_channel=.5), {'image': image})
        self.compare(A.GaussianNoise(.1, p=.5, p_channel=.5), {'image': image})
        # Cross the inline-weight, tiled-filter and general-filter boundaries
        # within one batch, including channels and nonuniform axis lengths.
        for dtype in (np.float32, np.float64):
            self.compare(A.GaussianBlur(A.Param('sigma'), full_width=False, truncate=1),
                         {'image': image.astype(dtype)}, params={'sigma': [8., 9., 33.]})

    def test_packed_status_errors_and_recovery(self):
        pipeline = A.Pipeline([A.GaussianBlur(.9)], backend='cuda')
        for count in (2, 16, 65):
            with self.subTest(batch=count), torch.cuda.stream(torch.cuda.Stream()):
                image = torch.ones((count, 1, 7, 9), device='cuda')
                valid = torch.ones_like(image)
                seeds = list(range(count))
                image[-1, 0, -1, -1] = float('nan')
                with self.assertRaisesRegex(ValueError, 'nonfinite'):
                    pipeline.batch({'image': image}, seeds=seeds)
                image.fill_(1)
                valid[count//2, 0, -1, -1] = 2
                with self.assertRaisesRegex(ValueError, 'zero or one'):
                    pipeline.batch({'image': image, 'padding_mask': valid}, seeds=seeds)
                valid.fill_(1)
                image[-1, 0, -1, -1] = torch.finfo(torch.float32).max
                with self.assertRaisesRegex(ValueError, 'values too large'):
                    pipeline.batch({'image': image}, seeds=seeds)
                image.fill_(1)
                result = pipeline.batch({'image': image, 'padding_mask': valid}, seeds=seeds)
                torch.testing.assert_close(result['image'], image)

    def test_reflections_preserve_values(self):
        # Odd extents exercise fixed points; mixed extents combine bit-based
        # and general address mapping. Labels must retain their integer bits.
        for shape in ((1, 9), (16, 32), (7, 16), (5, 7, 9), (3, 8, 16), (8, 1, 16)):
            names = 'zyx'[-len(shape):]
            count = 3*2*int(np.prod(shape))
            image = np.arange(count, dtype=np.float32).reshape(3, 2, *shape)
            image.reshape(-1)[::7] = -0.
            labels = np.arange(count, dtype=np.int64).reshape(image.shape)+(1 << 40)
            valid = np.ones((3, 1, *shape), dtype=np.float32)
            valid.reshape(-1)[::11] = -0.
            source = {key: torch.from_numpy(value).cuda()
                      for key, value in {'image': image, 'mask': labels, 'padding_mask': valid}.items()}
            saved = {key: value.clone() for key, value in source.items()}
            for bits in range(1 << len(shape)):
                selected = ''.join(name for a, name in enumerate(names) if bits & (1 << a))
                dimensions = tuple(2+a for a in range(len(shape)) if bits & (1 << a))
                pipeline = A.Pipeline([A.Flip(axes=selected, p_axis=1 if bits else 0)],
                                      targets={'image': A.Image(valid=None), 'mask': A.Label(),
                                               'padding_mask': A.ValidMask()}, backend='cuda')
                with self.subTest(shape=shape, axes=selected):
                    result = pipeline.batch(source, seeds=[3, 19, 107])
                    for key, value in source.items():
                        expected = torch.flip(value, dimensions)
                        if key == 'padding_mask':
                            expected = (expected >= 1).to(expected.dtype)
                        torch.testing.assert_close(result[key], expected, atol=0, rtol=0)
                        if key != 'mask':
                            torch.testing.assert_close(torch.signbit(result[key]), torch.signbit(expected))
                        torch.testing.assert_close(value, saved[key], atol=0, rtol=0)

    def test_reflections_retain_batch_storage(self):
        # A reflection should keep the preallocated batch output all the way
        # through export instead of requiring a second full-volume copy.
        pipeline = A.Pipeline([A.Flip(p_axis=1)], backend='cuda')
        image = torch.arange(3*2*17*19, device='cuda', dtype=torch.float32).reshape(3, 2, 17, 19)
        pipeline.batch({'image': image}, seeds=[1, 2, 3])
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                               torch.profiler.ProfilerActivity.CUDA]) as profile:
            result = pipeline.batch({'image': image}, seeds=[1, 2, 3])
        copies = [event.name for event in profile.events()
                  if event.device_type == torch.autograd.DeviceType.CUDA and 'copy_bytes_launch' in event.name]
        self.assertEqual(copies, [])
        torch.testing.assert_close(result['image'], torch.flip(image, (-2, -1)), atol=0, rtol=0)

    def test_data_dependent_selection_and_empty_foreground(self):
        image = np.random.default_rng(10).random((3, 1, 11, 13), dtype=np.float32)
        mask = np.zeros_like(image, dtype=np.int16)
        mask[1:, :, 1:3, 2:5] = 1
        mask[2, :, 7:9, 8:11] = 1
        self.compare(A.ForegroundCrop((7, 9)), {'image': image, 'mask': mask})
        channels = np.concatenate([mask, np.zeros_like(mask)], axis=1)
        result = self.compare(A.RemoveComponents(on='mask', p_fill=1), {'mask': channels})
        self.assertTrue(torch.all(result['mask'][0] == 0))
        yy, xx = np.indices((11, 13), dtype=np.float32)
        surface = np.stack([np.zeros_like(xx), yy, xx])
        surface = np.repeat(surface[None], 3, axis=0)
        surface[0] = 0
        self.compare(A.SurfacePerturb(), {'surface': surface}, targets={'surface': A.CoordinateField()})

    def test_derived_targets_and_multichannel_masks(self):
        image = np.random.default_rng(21).random((3, 1, 7, 9, 11), dtype=np.float32)
        mask = (image > .6).astype(np.int16)
        for transform in (A.OneHot([0, 1]), A.Regions([[1]]), A.ReplaceLabel(), A.MaskImage(), A.DistanceTransform(),
                          A.StructureTensor(), A.Morphology(), A.MedialSurface()):
            with self.subTest(transform=repr(transform)):
                self.compare(transform, {'image': image, 'mask': mask})

    def test_one_pointwise_launch_per_batch(self):
        pipeline = A.Pipeline([A.BrightnessAdd(.1)], backend='cuda')
        for count in (4, 16, 65):
            image = torch.zeros((count, 1, 17, 19), device='cuda')
            pipeline.batch({'image': image}, seeds=list(range(count)))
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                   torch.profiler.ProfilerActivity.CUDA]) as profile:
                result = pipeline.batch({'image': image}, seeds=list(range(count)))
            kernels = [e for e in profile.events() if e.device_type == torch.autograd.DeviceType.CUDA
                       and 'pointwise_kernel_launch' in e.name]
            self.assertEqual(len(kernels), 1, [e.name for e in kernels])
            copies = [e.name for e in profile.events() if e.device_type == torch.autograd.DeviceType.CUDA
                      and 'copy_bytes_launch' in e.name]
            self.assertEqual(copies, [])
            torch.testing.assert_close(result['image'], image+.1)

    def test_large_scans_and_signed_order_statistics(self):
        rng = np.random.default_rng(78)
        image = rng.normal(size=(3, 1, 257, 269)).astype(np.float32)
        mask = (image > 1).astype(np.int16)
        self.compare(A.ForegroundCrop((13, 17)), {'image': image, 'mask': mask})
        for transform in (A.Normalize('percentile'), A.Normalize('robust'),
                          A.ClipOutliers(), A.BlankRectangle(size=129, value='median')):
            with self.subTest(transform=repr(transform)):
                self.compare(transform, {'image': image})

    def test_uint8_valued_order_normalization_matches_cpu(self):
        # Integer values in [0, 255] take the histogram path on the CPU and in
        # synchronous CUDA calls, so those return the CPU's bytes.
        rng = np.random.default_rng(91)
        tiny = rng.integers(0, 256, (3, 1, 1, 3)).astype(np.float32)  # percentiles interpolate
        crop = rng.integers(0, 256, (9, 37, 41)).astype(np.float32)
        skewed = np.clip(np.round(rng.normal(90, 25, crop.shape)), 0, 255).astype(np.float32)
        sparse = skewed.copy(); sparse[:, :, 30:] = 0  # zeros below half: MAD > 0
        targets = {'image': A.Image(valid='valid', refill=False), 'valid': A.ValidMask()}
        for image in (tiny, np.stack([crop, skewed, sparse])[:, None]):
            valid = rng.random(image.shape) > .3
            for mode, options in (('robust', {}), ('robust', dict(clip=False)), ('robust', dict(lower=5, upper=95)),
                                  ('percentile', {}), ('percentile', dict(median=True))):
                for dtype in (np.float32, np.float64):
                    x = image.astype(dtype)
                    for masked in (False, True):
                        transform = A.Normalize(mode, masked=masked, **options)
                        sample = {'image': x, 'valid': valid} if masked else {'image': x}
                        kwargs = dict(targets=targets) if masked else {}
                        with self.subTest(shape=x.shape, mode=mode, options=options, dtype=dtype, masked=masked):
                            pipeline = A.Pipeline([transform], backend='cuda', compact=False, **kwargs)
                            gpu = np.stack([pipeline({k: v[b] for k, v in sample.items()}, seed=0)['image'] for b in range(len(x))])
                            cpu = transform.batch({k: torch.from_numpy(v.copy()) for k, v in sample.items()}, **kwargs)
                            self.assertEqual(gpu.tobytes(), cpu['image'].numpy().tobytes())
                    mixed = x.copy(); mixed[1] += dtype(.25)
                    with self.subTest(shape=x.shape, mode=mode, options=options, dtype=dtype, mixed=True):
                        self.compare(A.Normalize(mode, **options), {'image': mixed})

    def test_device_array_batches_match_torch(self):
        # DeviceArray batches run natively (no Torch), through Pipeline.batch and direct .batch.
        rng = np.random.default_rng(5)
        image = rng.random((3, 1, 9, 11), dtype=np.float32)
        mask = (image > .5).astype(np.int16)
        pipeline = A.Pipeline([A.GaussianBlur(A.Param('sigma')), A.GaussianNoise(.03)], backend='cuda')
        sample = {'image': cuda.asarray(image), 'meta': 'kept'}
        result = pipeline.batch(sample, seeds=[3, 19, 107], params={'sigma': [.5, 1., 2.]})
        expected = pipeline.batch({'image': torch.from_numpy(image).cuda()}, seeds=[3, 19, 107],
                                  params={'sigma': [.5, 1., 2.]})
        self.assertIsInstance(result['image'], cuda.DeviceArray)
        self.assertEqual(result['meta'], 'kept')
        np.testing.assert_array_equal(result['image'].numpy(), expected['image'].cpu().numpy())
        np.testing.assert_array_equal(sample['image'].numpy(), image)
        uint8 = pipeline.batch({'image': cuda.asarray((image*255).astype(np.uint8))}, seeds=[1, 2, 3],
                               params={'sigma': [1., 1., 1.]})
        self.assertEqual(uint8['image'].dtype, np.float32)
        morphology = A.Morphology(operation='dilate')
        direct = morphology.batch(cuda.asarray(mask))
        self.assertIsInstance(direct, cuda.DeviceArray)
        np.testing.assert_array_equal(direct.numpy(), morphology.batch(mask))
        with self.assertRaises(ValueError):
            pipeline.batch({'image': cuda.asarray(image)}, seeds=[1, 2], params={'sigma': [1., 1.]})

    def test_failed_parameter_sampling_releases_pending_work(self):
        pipeline = A.Pipeline([A.GaussianBlur(A.Param('sigma'))], backend='cuda')
        image = torch.ones((3, 1, 11, 13), device='cuda')
        with self.assertRaises(ValueError):
            pipeline.batch({'image': image}, seeds=[1, 2, 3], params={'sigma': [.7, 1., -1.]})
        result = pipeline.batch({'image': image}, seeds=[1, 2, 3], params={'sigma': [.7, 1., 2.]})
        torch.testing.assert_close(result['image'], image)

    def test_large_working_sets_and_pipeline_repartitioning(self):
        image = np.random.default_rng(81).normal(size=(3, 1, 128, 128, 128)).astype(np.float32)
        for transform in (A.Normalize('percentile'), A.Normalize('robust'), A.GibbsRinging(),
                          A.Elastic(magnitude=2),
                          [A.Flip(), A.GaussianBlur(A.Param('sigma')), A.GaussianNoise(.03)]):
            with self.subTest(transform=repr(transform)):
                self.compare(transform, {'image': image}, params={'sigma': [0., .9, 1.7]})

    def test_failed_large_batch_after_completed_groups(self):
        pipeline = A.Pipeline([A.GaussianBlur(A.Param('sigma'))], backend='cuda')
        image = torch.ones((5, 1, 128, 128, 128), device='cuda')
        seeds = list(range(5))
        with self.assertRaises(ValueError):
            pipeline.batch({'image': image}, seeds=seeds, params={'sigma': [.7, 1., 2., .9, -1.]})
        result = pipeline.batch({'image': image}, seeds=seeds, params={'sigma': [.7, 1., 2., .9, .3]})
        torch.testing.assert_close(result['image'], image)

    def test_default_pool_keeps_freed_memory(self):
        import ctypes
        pipeline = A.Pipeline([A.Normalize('zscore')], backend='cuda', compact=False)
        pipeline.batch({'image': torch.rand(2, 1, 32, 32, 32, device='cuda')}, seeds=[1, 2])
        torch.cuda.synchronize()
        driver = ctypes.CDLL('libcuda.so.1')
        device, pool = ctypes.c_int(), ctypes.c_void_p()
        threshold, reserved = ctypes.c_uint64(), ctypes.c_uint64()
        self.assertEqual(driver.cuDeviceGet(ctypes.byref(device), torch.cuda.current_device()), 0)
        self.assertEqual(driver.cuDeviceGetDefaultMemPool(ctypes.byref(pool), device), 0)
        self.assertEqual(driver.cuMemPoolGetAttribute(pool, 4, ctypes.byref(threshold)), 0)  # RELEASE_THRESHOLD
        self.assertEqual(driver.cuMemPoolGetAttribute(pool, 5, ctypes.byref(reserved)), 0)  # RESERVED_MEM_CURRENT
        self.assertEqual(threshold.value, 2 ** 64 - 1)
        self.assertGreater(reserved.value, 0)  # still held after synchronizing

    def test_pipeline_groups_on_consumer_stream(self):
        image = np.random.default_rng(82).random((9, 1, 128, 128, 128), dtype=np.float32)
        with torch.cuda.stream(torch.cuda.Stream()):
            self.compare([A.Flip(), A.GaussianBlur(A.Param('sigma')), A.GaussianNoise(.03)],
                         {'image': image}, seeds=list(range(9)),
                         params={'sigma': [0., .9, 1.7]*3})


@unittest.skipUnless(torch.cuda.is_available() and A._transforms.cuda_available(), 'CUDA build and device required')
class TransformPoolTests(unittest.TestCase):
    def test_pool_stats_track_transform_scratch(self):
        from vc_reader import cuda as reader_cuda
        device = torch.cuda.current_device()
        pipeline = A.Pipeline([A.GaussianBlur(sigma=1.0)], targets={'image': A.Image(valid=None)}, backend='cuda', compact=False)
        pipeline.batch({'image': torch.rand((2, 1, 16, 32, 32), device='cuda')}, seeds=[1, 2])
        stats = reader_cuda.pool_stats(device=device)
        self.assertEqual(set(stats), {'reserved', 'reserved_high', 'used', 'used_high'})
        self.assertGreater(stats['used_high'], 0)
        self.assertLessEqual(stats['used'], stats['reserved'])


if __name__ == '__main__':
    unittest.main()
