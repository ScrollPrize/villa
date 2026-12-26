import inspect
import types
import unittest
from pathlib import Path
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

from config import Config
from flow_fields import CartesianFlowField, CylindricalFlowField, sample_field
from checkpoint_io import load_checkpoint_cpu
from tifxyz import Patch
from transforms import SpiralAndTransform
from track_graph import TrackGraph
from tracks import (
    _build_crossing_partner_csr,
    _grouped_same_radius_loss,
    _pack_track_points,
    _sample_prepared_track_points,
    configure_prepared_track_sampling,
    filter_tracks_to_outer_shell,
    iter_track_losses,
    prepare_main_phase_tracks,
    validate_track_sampling_config,
)


class CartesianFlowGradientTests(unittest.TestCase):
    def test_accumulator_reuse_matches_dense_autograd(self):
        torch.manual_seed(4)
        resolution = torch.tensor([12, 12, 12])
        flow = CartesianFlowField(resolution, spatial_scale_factor=6)
        with torch.no_grad():
            flow.flows[0].normal_(std=0.1)
            flow.flows[1].normal_(std=0.1)

        points = torch.rand(37, 3, requires_grad=True)
        reference_points = points.detach().clone().requires_grad_(True)
        reference_lr = flow.flows[0].detach().clone().requires_grad_(True)
        reference_hr = flow.flows[1].detach().clone().requires_grad_(True)

        reference_lr_up = F.interpolate(
            reference_lr,
            size=tuple(reference_hr.shape[2:]),
            mode='trilinear',
        )[0]
        reference_field = reference_lr_up + reference_hr[0]
        reference_output = sample_field(reference_points, reference_field)
        reference_loss = reference_output.square().sum()
        reference_loss.backward()

        output = flow.get_sampler(0)(points)
        loss = output.square().sum()
        loss.backward()
        flow.apply_accumulated_field_grad()

        torch.testing.assert_close(output, reference_output, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(points.grad, reference_points.grad, rtol=2e-4, atol=2e-5)
        torch.testing.assert_close(flow.flows[0].grad, reference_lr.grad, rtol=2e-4, atol=2e-5)
        torch.testing.assert_close(flow.flows[1].grad, reference_hr.grad, rtol=2e-4, atol=2e-5)
        self.assertEqual(
            flow.flows[1].grad.untyped_storage().data_ptr(),
            flow._field_grad_acc.untyped_storage().data_ptr(),
        )

    def test_multiple_streamed_backwards_accumulate_before_field_backward(self):
        torch.manual_seed(9)
        resolution = torch.tensor([12, 12, 12])
        combined = CartesianFlowField(resolution, spatial_scale_factor=6)
        streamed = CartesianFlowField(resolution, spatial_scale_factor=6)
        with torch.no_grad():
            combined.flows[0].normal_(std=0.1)
            combined.flows[1].normal_(std=0.1)
            streamed.load_state_dict(combined.state_dict())
        # In the fitter these coordinates are outputs of earlier trainable
        # transforms, which is what connects the custom sampler to autograd.
        points_a = torch.rand(29, 3, requires_grad=True)
        points_b = torch.rand(41, 3, requires_grad=True)

        combined_sampler = combined.get_sampler(0)
        (combined_sampler(points_a).square().mean()
         + combined_sampler(points_b).abs().mean()).backward()
        combined.apply_accumulated_field_grad()

        streamed_sampler = streamed.get_sampler(0)
        streamed_sampler(points_a).square().mean().backward(retain_graph=True)
        streamed_sampler(points_b).abs().mean().backward(retain_graph=True)
        streamed.apply_accumulated_field_grad()

        torch.testing.assert_close(streamed.flows[0].grad, combined.flows[0].grad)
        torch.testing.assert_close(streamed.flows[1].grad, combined.flows[1].grad)


class CylindricalFlowGradientTests(unittest.TestCase):
    def test_streamed_backwards_and_pending_field_grad_match_dense_autograd(self):
        torch.manual_seed(11)
        flow = CylindricalFlowField(torch.tensor([12, 12, 12]), spatial_scale_factor=6)
        with torch.no_grad():
            flow.flows[0].normal_(std=0.1)
            flow.flows[1].normal_(std=0.1)

        points_a = torch.rand(29, 3, requires_grad=True)
        points_b = torch.rand(41, 3, requires_grad=True)
        reference_a = points_a.detach().clone().requires_grad_(True)
        reference_b = points_b.detach().clone().requires_grad_(True)
        reference_lr = flow.flows[0].detach().clone().requires_grad_(True)
        reference_hr = flow.flows[1].detach().clone().requires_grad_(True)

        n0_lr = int(flow._lr_num_phi[0])
        n0_hr = int(flow._hr_num_phi[0])
        reference_lr_field = torch.cat(
            [torch.zeros_like(reference_lr[0][:, :, :n0_lr]), reference_lr[0][:, :, n0_lr:]],
            dim=2)
        reference_hr_field = torch.cat(
            [torch.zeros_like(reference_hr[0][:, :, :n0_hr]), reference_hr[0][:, :, n0_hr:]],
            dim=2)

        def reference_sample(pts):
            return (
                CylindricalFlowField._sample_lattice(reference_lr_field, flow._lr_num_phi, flow._lr_offsets, pts)
                + CylindricalFlowField._sample_lattice(reference_hr_field, flow._hr_num_phi, flow._hr_offsets, pts)
            )

        reference_out_a = reference_sample(reference_a)
        reference_out_b = reference_sample(reference_b)
        (reference_out_a.square().mean() + reference_out_b.abs().mean()).backward()

        sampler = flow.get_sampler(0)
        out_a = sampler(points_a)
        out_b = sampler(points_b)
        # Two independent backwards through the one cached sampler, WITHOUT
        # retain_graph: the shared pinned+scaled field graphs are cut at
        # detached leaves, so neither backward touches the other's graph.
        out_a.square().mean().backward()
        out_b.abs().mean().backward()
        flow.apply_accumulated_field_grad()

        torch.testing.assert_close(out_a, reference_out_a)
        torch.testing.assert_close(out_b, reference_out_b)
        torch.testing.assert_close(points_a.grad, reference_a.grad)
        torch.testing.assert_close(points_b.grad, reference_b.grad)
        torch.testing.assert_close(flow.flows[0].grad, reference_lr.grad)
        torch.testing.assert_close(flow.flows[1].grad, reference_hr.grad)
        self.assertIsNone(flow._pending_field_graphs)


def _make_small_spiral_model(seed, flow_field_type, device='cpu'):
    cfg = Config().as_dict()
    cfg['model_flow_field_type'] = flow_field_type
    cfg['model_gap_expander_num_windings'] = 10
    cfg['model_gap_expander_capacity_windings'] = 10
    z_span = 16 * 12  # 12 flow lattice voxels per axis at the default resolution
    flow_min = torch.tensor([0, -96, -96], dtype=torch.int64, device=device)
    flow_max = torch.tensor([z_span, 96, 96], dtype=torch.int64, device=device)
    zs = torch.arange(0, z_span + 1, dtype=torch.float32, device=device)
    umbilicus_zyx = torch.stack(
        [zs, torch.full_like(zs, 3.), torch.full_like(zs, -2.)], dim=-1)
    torch.manual_seed(seed)
    model = SpiralAndTransform(
        flow_integration_steps=3,
        flow_integration_solver='rk4',
        flow_min_corner_zyx=flow_min,
        flow_max_corner_zyx=flow_max,
        umbilicus_zyx=umbilicus_zyx,
        config=cfg,
        spiral_outward_sense='CW',
    ).to(device)
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.numel() > 1:
                parameter.normal_(std=0.01)
    return model


def _sample_scroll_points(num_points, seed):
    generator = torch.Generator().manual_seed(seed)
    z = torch.rand(num_points, generator=generator) * 150 + 20
    theta = torch.rand(num_points, generator=generator) * 2 * torch.pi
    radius = torch.rand(num_points, generator=generator) * 60 + 20
    y = 3. + torch.sin(theta) * radius
    x = -2. + torch.cos(theta) * radius
    return torch.stack([z, y, x], dim=-1)


class SharedTransformLeafTests(unittest.TestCase):
    def _loss_families(self, transform, dr_per_winding, points_a, points_b):
        spiral_a = transform(points_a)
        family_a = (spiral_a[..., 1:].norm(dim=-1) / dr_per_winding).mean()
        spiral_b = transform(points_b)
        family_b = spiral_b.square().mean() * 1.e-4 + dr_per_winding * 0.01
        return family_a, family_b

    def _check_streamed_leaf_backwards_match_combined(self, flow_field_type):
        reference = _make_small_spiral_model(23, flow_field_type)
        streamed = _make_small_spiral_model(23, flow_field_type)
        streamed.load_state_dict(reference.state_dict())
        points_a = _sample_scroll_points(31, 5)
        points_b = _sample_scroll_points(17, 6)

        transform = reference.get_slice_to_spiral_transform()
        family_a, family_b = self._loss_families(
            transform, reference.get_dr_per_winding(), points_a, points_b)
        (family_a + family_b).backward()
        reference.flow_field.apply_accumulated_field_grad()

        shared_outputs = streamed.get_shared_transform_tensors()
        shared_leaves = tuple(
            output.detach().requires_grad_(True) for output in shared_outputs)
        leaf_transform = streamed.get_slice_to_spiral_transform(shared=shared_leaves)
        leaf_a, leaf_b = self._loss_families(
            leaf_transform, shared_leaves[0], points_a, points_b)
        torch.testing.assert_close(leaf_a, family_a)
        torch.testing.assert_close(leaf_b, family_b)
        # One backward per family, WITHOUT retain_graph: every path shared
        # between families ends at a detached leaf.
        leaf_a.backward()
        leaf_b.backward()
        streamed.flow_field.apply_accumulated_field_grad()
        pending = [
            (output, leaf.grad) for output, leaf in zip(shared_outputs, shared_leaves)
            if output.requires_grad and leaf.grad is not None
        ]
        self.assertTrue(pending)
        torch.autograd.backward(
            [output for output, _ in pending], [grad for _, grad in pending])

        reference_grads = {name: p.grad for name, p in reference.named_parameters()}
        for name, parameter in streamed.named_parameters():
            reference_grad = reference_grads[name]
            if parameter.grad is None and reference_grad is None:
                continue
            torch.testing.assert_close(
                parameter.grad, reference_grad, rtol=1e-4, atol=1e-6,
                msg=lambda base, name=name: f'{name}: {base}')

    def test_cartesian_streamed_leaf_backwards_match_combined(self):
        self._check_streamed_leaf_backwards_match_combined('cartesian')

    def test_cylindrical_streamed_leaf_backwards_match_combined(self):
        self._check_streamed_leaf_backwards_match_combined('cylindrical')

    def test_bspline_streamed_leaf_backwards_match_combined(self):
        self._check_streamed_leaf_backwards_match_combined('bspline')

    def test_bspline_cylindrical_streamed_leaf_backwards_match_combined(self):
        self._check_streamed_leaf_backwards_match_combined('bspline_cylindrical')


class DevicePatchAtlasTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # fit_spiral is import-heavy (wandb, zarr, ...); load it once for the
        # class rather than at test-module import.
        from fit_spiral import PatchAtlas, largest_patch_quad_component
        cls.PatchAtlas = PatchAtlas
        cls.largest_patch_quad_component = staticmethod(
            largest_patch_quad_component)

    @staticmethod
    def _fake_patch(height, width, seed):
        generator = torch.Generator().manual_seed(seed)
        return types.SimpleNamespace(
            zyxs=torch.rand(height, width, 3, generator=generator) * 100.,
            _sampling_valid_quad_mask_np=np.ones((height - 1, width - 1), dtype=bool),
            _sampling_2d_path=None,
        )

    @staticmethod
    def _manual_bilinear(grid, i, j):
        i0, j0 = int(np.floor(i)), int(np.floor(j))
        di, dj = i - i0, j - j0
        top = grid[i0, j0] * (1 - dj) + grid[i0, j0 + 1] * dj
        bottom = grid[i0 + 1, j0] * (1 - dj) + grid[i0 + 1, j0 + 1] * dj
        return top * (1 - di) + bottom * di

    def test_cpu_fallback_lookup_matches_manual_bilinear(self):
        patches = {'a': self._fake_patch(5, 7, 0), 'b': self._fake_patch(9, 4, 1)}
        atlas = self.PatchAtlas(patches, device='cpu')
        self.assertIsNone(atlas.zyxs_flat)
        self.assertEqual(atlas.offsets.device.type, 'cpu')

        idx = torch.tensor([0, 1, 1, 0])
        ijs = torch.tensor([[0.25, 0.75], [3.5, 1.25], [7.0, 2.0], [3.25, 5.5]])
        out = atlas.lookup(idx, ijs)
        expected = torch.stack([
            self._manual_bilinear(patches[key].zyxs, float(ij[0]), float(ij[1]))
            for key, ij in zip(['a', 'b', 'b', 'a'], ijs)
        ])
        torch.testing.assert_close(out, expected)
        self.assertIsNone(atlas.zyxs_flat)
        atlas.materialize()
        self.assertEqual(atlas.zyxs_flat.device.type, 'cpu')
        torch.testing.assert_close(atlas.lookup(idx, ijs), expected)

    def test_empty_atlas_reports_zero_topology_memory(self):
        atlas = self.PatchAtlas({}, device='cpu')
        self.assertIsNone(atlas.sampling_atlas)
        self.assertEqual(atlas.topology_memory_stats(), {
            'num_valid_cells': 0,
            'persistent_bytes': 0,
        })

    def test_empty_atlas_supports_session_initialization_consumers(self):
        atlas = self.PatchAtlas({}, device='cpu').materialize()
        self.assertEqual(tuple(atlas.zyxs_flat.shape), (0, 3))

        crossing_map = types.SimpleNamespace(
            register_nodes=lambda count, get_centres: 17)
        self.assertEqual(atlas.register_theta_topology(crossing_map), 17)
        self.assertEqual(atlas._theta_node_ranges, [])

    def test_replacement_reorders_shared_geometry_and_removes_patches(self):
        a, b, c = [self._fake_patch(5, width, seed)
                   for width, seed in [(7, 71), (4, 72), (6, 73)]]
        original = self.PatchAtlas({'a': a, 'b': b}, device='cpu').materialize()
        original = original.replaced({'a': a, 'b': b, 'c': c})
        replacement = self._fake_patch(6, 8, 74)
        candidate = original.replaced({'c': c, 'a': a, 'new': replacement})
        self.assertEqual(original.id_to_idx, {'a': 0, 'b': 1, 'c': 2})
        self.assertIs(candidate._geometry_chunks[0]['zyxs_flat'],
                      original._geometry_chunks[1]['zyxs_flat'])
        self.assertIs(candidate._geometry_chunks[1]['zyxs_flat'],
                      original._geometry_chunks[0]['zyxs_flat'])
        for atlas, patches in [(candidate, [c, a, replacement]),
                               (candidate.replaced({'a': a, 'c': c}), [a, c])]:
            indices = torch.arange(len(patches))
            ijs = torch.tensor([[1.5, 2.25]] * len(patches))
            expected = torch.stack([self._manual_bilinear(p.zyxs, 1.5, 2.25)
                                    for p in patches])
            torch.testing.assert_close(atlas.lookup(indices, ijs), expected)
            vertex_ids = atlas.offsets[:-1] + atlas.widths + 2
            torch.testing.assert_close(atlas.vertex_zyxs(vertex_ids),
                                       torch.stack([p.zyxs[1, 2] for p in patches]))
        empty = candidate.replaced({})
        empty = empty.replaced({'b': b})
        torch.testing.assert_close(
            empty.lookup(torch.tensor([0]), torch.tensor([[1.5, 2.25]]))[0],
            self._manual_bilinear(b.zyxs, 1.5, 2.25))

    def test_replacement_single_remapped_chunk_is_not_packed(self):
        a, b = self._fake_patch(5, 7, 81), self._fake_patch(6, 8, 82)
        original = self.PatchAtlas({'a': a, 'b': b}, device='cpu').materialize()
        candidate = original.replaced({'b': b, 'a': a})
        self.assertEqual(len(candidate._geometry_chunks), 1)
        torch.testing.assert_close(candidate.vertex_zyxs(torch.tensor([0, 48])),
                                   torch.stack([b.zyxs[0, 0], a.zyxs[0, 0]]))
        expected = torch.stack([self._manual_bilinear(p.zyxs, 1.5, 2.25)
                                for p in [b, a]])
        torch.testing.assert_close(
            candidate.lookup(torch.tensor([0, 1]), torch.tensor([[1.5, 2.25]] * 2)),
            expected)

    @unittest.skipUnless(torch.cuda.is_available(), 'needs CUDA')
    def test_host_geometry_replacement_and_lookup_gradients(self):
        a, b, c = [self._fake_patch(5 + i, 6 + i, i) for i in range(3)]
        pair = {'a': a, 'b': b}
        host = self.PatchAtlas(pair, 'cpu', host_geometry=True).materialize('cuda')
        gpu = self.PatchAtlas(pair, 'cuda', host_geometry=False).materialize()
        self.assertTrue(host.host_geometry)
        self.assertTrue(gpu.zyxs_flat.is_cuda)
        for patches in (pair, {'b': b, 'a': a}, {'a': a, 'c': c, 'b': b}, {'c': c}):
            old_host, old_gpu = host, gpu
            host, gpu = host.replaced(patches), gpu.replaced(patches)
            for atlas, old in ((host, old_host), (gpu, old_gpu)):
                self.assertEqual(atlas.host_geometry, old.host_geometry)
                for key in set(old.id_to_idx) & set(patches):
                    def storage(owner):
                        return next(chunk['zyxs_flat'] for chunk in owner._geometry_chunks
                                    if chunk['patch_start'] <= owner.id_to_idx[key] < chunk['patch_end'])
                    self.assertIs(storage(atlas), storage(old))
            self.assertTrue(all(x['zyxs_flat'].device.type == 'cpu'
                                for x in host._geometry_chunks))
            ids = torch.arange(host._num_vertices).reshape(-1, 1)
            flat = torch.cat([p.zyxs.reshape(-1, 3) for p in patches.values()])
            self.assertTrue(torch.equal(host.vertex_zyxs(ids.cuda()).cpu(), flat[:, None]))
            rows = torch.arange(len(patches))[:, None].expand(-1, 4)
            ij = torch.tensor([[[0., 0.], [1.375, 2.125], [h - 1., w - 1.], [-.2, w + .1]]
                               for h, w, _ in (p.zyxs.shape for p in patches.values())])
            for on_gpu in (False, True):
                coords = (ij.cuda() if on_gpu else ij).requires_grad_()
                actual = host.lookup(rows.cuda() if on_gpu else rows, coords)
                ref = gpu.lookup(rows, coords)
                self.assertTrue(torch.equal(actual, ref))
                grad = lambda y: torch.autograd.grad(y.sum(), coords)[0]
                self.assertTrue(torch.equal(grad(actual), grad(ref)))

    @unittest.skipUnless(torch.cuda.is_available(), 'needs CUDA')
    def test_host_geometry_large_transfer_and_concurrent_streams(self):
        from concurrent.futures import ThreadPoolExecutor
        from satisfaction_metrics import MAX_STAGED_VERTICES
        patches = {'a': self._fake_patch(7, 11, 8)}
        atlas = self.PatchAtlas(patches, 'cuda', host_geometry=True).materialize()
        ids = torch.arange(MAX_STAGED_VERTICES + 13) % 77
        self.assertTrue(torch.equal(atlas.vertex_zyxs(ids).cpu(), atlas.zyxs_flat[ids]))

        def consume(seed):
            with torch.cuda.stream(torch.cuda.Stream()):
                batches = [(torch.arange(65537) + seed + i) % 77 for i in range(6)]
                with torch.inference_mode():
                    result = [atlas.vertex_zyxs(v) for v in batches[:2]]
                result.extend(atlas.vertex_zyxs(v) for v in batches[2:])
                for batch, actual in zip(batches, result):
                    self.assertTrue(torch.equal(atlas.zyxs_flat[batch], actual.cpu()))

        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(consume, [1, 29]))

    def test_largest_patch_component_uses_eight_connectivity(self):
        mask = np.zeros((8, 10), dtype=bool)
        mask[0:3, 0:3] = True
        mask[3, 3] = True  # diagonal connection keeps this in the large component
        mask[4:7, 4:7] = True
        mask[1:3, 8:10] = True  # detached four-cell island is discarded
        expected = mask.copy()
        expected[1:3, 8:10] = False
        actual = self.largest_patch_quad_component(mask)
        np.testing.assert_array_equal(actual, expected)
        self.assertFalse(np.shares_memory(actual, mask))

    def test_patch_atlas_registers_potential_for_every_valid_quad(self):
        from theta_crossing_map import ThetaCrossingMap

        patch = self._fake_patch(6, 8, 13)
        # A connected ragged mask exercises the DFS tree rather than relying on
        # a rectangular row walk. Geometry uses a smooth theta ramp so every
        # non-tree edge agrees with the cached lift.
        mask = np.ones((5, 7), dtype=bool)
        mask[0, 5:] = False
        mask[1, 6] = False
        patch._sampling_valid_quad_mask_np = mask
        theta = torch.linspace(5.5, 7.2, patch.zyxs.shape[1])
        radius = torch.full_like(theta, 30.0)
        patch.zyxs[..., 0] = torch.arange(
            patch.zyxs.shape[0], dtype=torch.float32)[:, None]
        patch.zyxs[..., 1] = torch.sin(theta)[None, :] * radius
        patch.zyxs[..., 2] = torch.cos(theta)[None, :] * radius

        atlas = self.PatchAtlas({'p': patch}, device='cpu')
        crossing_map = ThetaCrossingMap('cpu', chunk_size=4)
        atlas.register_theta_topology(crossing_map)
        crossing_map.force_refresh(lambda value: value)

        node_ids = atlas.theta_node_ids(
            np.zeros(int(mask.sum()), dtype=np.int64), np.argwhere(mask))
        potentials = crossing_map.winding_potentials(node_ids)
        self.assertEqual(potentials.numel(), int(mask.sum()))
        self.assertTrue(bool((potentials != crossing_map._unset_potential).all()))
        self.assertEqual(crossing_map.potential_consistency()['inconsistent_edges'], 0)

    def test_patch_atlas_attributes_global_theta_nodes_to_patch_ids(self):
        from theta_crossing_map import ThetaCrossingMap

        patches = {
            'first': self._fake_patch(3, 3, 41),
            'second': self._fake_patch(4, 3, 42),
        }
        atlas = self.PatchAtlas(patches, device='cpu')
        crossing_map = ThetaCrossingMap('cpu')
        atlas.register_theta_topology(crossing_map)

        # The atlases own 4 and 6 consecutive quad-centre nodes respectively.
        self.assertEqual(atlas.patch_ids_for_theta_nodes([1]), ['first'])
        self.assertEqual(atlas.patch_ids_for_theta_nodes(torch.tensor([8, 2])),
                         ['first', 'second'])
        self.assertEqual(atlas.patch_ids_for_theta_nodes([10, 999]), [])

    def test_fit_context_gate_excludes_patch_and_writes_its_uuid(self):
        from fit_spiral import FitContext, _UnattachedPclStripList

        # Construct a 2x2 quad-centre field whose theta values make the
        # diagonal/local-edge graph non-liftable.  Vertex values are recovered
        # recursively so bilinear lookup at each centre is exact.
        centre_theta = torch.tensor([[0.1, 2.0], [4.0, 6.0]])
        centre_yx = torch.stack([
            torch.sin(centre_theta) * 30.0,
            torch.cos(centre_theta) * 30.0,
        ], dim=-1)
        zyxs = torch.zeros((3, 3, 3), dtype=torch.float32)
        zyxs[..., 0] = 10.0
        for i in range(2):
            for j in range(2):
                zyxs[i + 1, j + 1, 1:] = (
                    4.0 * centre_yx[i, j]
                    - zyxs[i, j, 1:]
                    - zyxs[i + 1, j, 1:]
                    - zyxs[i, j + 1, 1:])
        patch = types.SimpleNamespace(
            zyxs=zyxs,
            _sampling_valid_quad_mask_np=np.ones((2, 2), dtype=bool),
            _sampling_2d_path=None,
            _sampling_area=4.0,
            area=4.0,
        )

        with tempfile.TemporaryDirectory() as out_path:
            context = FitContext.__new__(FitContext)
            context.device = torch.device('cpu')
            context.config = {
                'theta_crossing_map_update_interval': 100,
                'patch_sampling_area_exponent': 1.0,
            }
            context.slice_to_spiral_transform = lambda value: value
            context.dist = types.SimpleNamespace(is_main_process=True)
            context.out_path = out_path
            context.non_liftable_patch_ids = set()
            context.verified_patches = {'bad-patch-uuid': patch}
            context.verified_patches_list = [patch]
            context.patch_sampling_probabilities = np.ones(1)
            context.num_verified_patches = 1
            context.patch_atlas = self.PatchAtlas(
                context.verified_patches, device='cpu').materialize()
            context.cross_patch_pcls = []
            context.unattached_pcl_strips = _UnattachedPclStripList()
            context.unattached_component_edges = []
            context.interactive_driver = None

            warnings = context._build_theta_crossing_map()

            self.assertEqual(len(warnings), 1)
            self.assertEqual(context.verified_patches, {})
            self.assertEqual(context.verified_patches_list, [])
            self.assertEqual(context.num_verified_patches, 0)
            self.assertEqual(
                context.theta_crossing_map.potential_consistency()[
                    'inconsistent_edges'],
                0)
            report = Path(out_path, 'non_liftable_patches.txt').read_text()
            self.assertEqual(report, 'bad-patch-uuid\n')

    @unittest.skipUnless(torch.cuda.is_available(), 'needs CUDA')
    def test_sample_patch_batch_carries_pregathered_points(self):
        import losses as losses_module
        patches = {f'p{n}': self._fake_patch(8, 8, 10 + n) for n in range(3)}
        atlas = self.PatchAtlas(patches, device='cuda').materialize()
        cfg = {}
        from theta_crossing_map import ThetaCrossingMap
        crossing_map = ThetaCrossingMap('cuda')
        atlas.register_theta_topology(crossing_map)
        crossing_map.force_refresh(lambda value: value)
        np.random.seed(0)
        probabilities = np.full(3, 1 / 3, dtype=np.float64)
        ijs_gpu, idx_gpu, zyxs_gpu, _, sample_mask = losses_module._sample_patch_batch(
            'test_patches', list(patches.values()), probabilities,
            num_to_sample=4, point_cap=6, cfg=cfg,
            patch_atlas=atlas, crossing_map=crossing_map)
        self.assertEqual(tuple(zyxs_gpu.shape), (4, 6, 3))
        self.assertTrue(bool(sample_mask.all()))
        self.assertTrue(zyxs_gpu.is_cuda)
        idx_cpu = idx_gpu.cpu()
        expected = atlas.lookup(
            idx_gpu[:, None].expand(4, 6), ijs_gpu)
        torch.testing.assert_close(zyxs_gpu, expected)

    @unittest.skipUnless(torch.cuda.is_available(), 'needs CUDA')
    def test_prefetched_batch_carries_pregathered_points(self):
        import os
        import losses as losses_module
        import prefetch as prefetch_module
        patches = {f'p{n}': self._fake_patch(8, 8, 20 + n) for n in range(3)}
        atlas = self.PatchAtlas(patches, device='cuda').materialize()
        cfg = {}
        from theta_crossing_map import ThetaCrossingMap
        crossing_map = ThetaCrossingMap('cuda')
        atlas.register_theta_topology(crossing_map)
        crossing_map.force_refresh(lambda value: value)
        os.environ['FIT_SPIRAL_PREFETCH'] = '1'
        try:
            probabilities = np.full(3, 1 / 3, dtype=np.float64)
            # First call runs inline and schedules the next batch; the second
            # pops the prefetched triple assembled on the worker thread.
            for _ in range(2):
                ijs_gpu, idx_gpu, zyxs_gpu, _, sample_mask = losses_module._sample_patch_batch(
                    'test_prefetch_patches', list(patches.values()), probabilities,
                    num_to_sample=4, point_cap=6, cfg=cfg,
                    patch_atlas=atlas, crossing_map=crossing_map)
                self.assertEqual(tuple(zyxs_gpu.shape), (4, 6, 3))
                self.assertTrue(bool(sample_mask.all()))
                expected = atlas.lookup(
                    idx_gpu[:, None].expand(4, 6), ijs_gpu)
                torch.testing.assert_close(zyxs_gpu, expected)
        finally:
            os.environ.pop('FIT_SPIRAL_PREFETCH', None)
            prefetch_module.get_prefetcher().drop(
                ('test_prefetch_patches', id(crossing_map), 4, 6))


class LiveShellConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from fit_spiral import FitContext
        cls.FitContext = FitContext

    def test_enabling_shell_weights_without_shell_keeps_resources_disabled(self):
        context = self.FitContext.__new__(self.FitContext)
        context.config = {
            'loss_weight_shell_outer': 0.0,
        }
        context.shell_patch = None
        context.shell_map = None
        context.shell_outer_winding_idx = 4
        context.winding_model_mode = False
        context.device = torch.device('cpu')
        context.tracks = None
        context.prepared_main_tracks = None

        def unexpected_polar_map():
            self.fail('a disabled outer-shell source must not build a polar map')

        context._make_shell_polar_map = unexpected_polar_map
        context.apply_config({
            'loss_weight_shell_outer': 1.0,
        }, current_iteration=0)

        self.assertIsNone(context.shell_map)


class NonFiniteGradCheckTests(unittest.TestCase):
    def test_aminmax_detects_every_nonfinite_class(self):
        # The training loop relies on aminmax propagating NaN and surfacing
        # +/-inf so the non-finite-gradient telemetry needs no gradient-sized
        # boolean temporaries.
        for bad in (float('nan'), float('inf'), float('-inf')):
            grad = torch.zeros(1024)
            grad[381] = bad
            grad_min, grad_max = torch.aminmax(grad)
            self.assertFalse(bool(torch.isfinite(grad_min) & torch.isfinite(grad_max)))
        grad_min, grad_max = torch.aminmax(torch.randn(1024))
        self.assertTrue(bool(torch.isfinite(grad_min) & torch.isfinite(grad_max)))

    @staticmethod
    def _sanitize(named_params):
        import fit_spiral
        context = types.SimpleNamespace(
            dist_grad_named=named_params,
            nonfinite_grad_steps=torch.zeros((), dtype=torch.int64),
            nonfinite_grad_by_param={name: torch.zeros((), dtype=torch.int64)
                                     for name, _ in named_params},
        )
        fit_spiral.FitContext._sanitize_nonfinite_grads_(context)
        return context

    def test_sanitizer_counts_and_zeroes_only_nonfinite_cells(self):
        bad = torch.nn.Parameter(torch.ones(1, 3, 5, 5, 5))
        good = torch.nn.Parameter(torch.ones(4))
        bad.grad = torch.ones_like(bad)
        bad.grad[0, 0, 2, 2, 2] = float('nan')
        bad.grad[0, 1, 0, 0, 0] = float('inf')
        good.grad = torch.full_like(good, 2.0)
        context = self._sanitize([('bad', bad), ('good', good)])

        self.assertEqual(int(context.nonfinite_grad_steps), 1)
        self.assertEqual(int(context.nonfinite_grad_by_param['bad']), 1)
        self.assertEqual(int(context.nonfinite_grad_by_param['good']), 0)
        self.assertEqual(bad.grad[0, 0, 2, 2, 2].item(), 0.0)
        self.assertEqual(bad.grad[0, 1, 0, 0, 0].item(), 0.0)
        # Exactly the two nonfinite cells were touched.
        self.assertEqual(int((bad.grad == 0).sum()), 2)
        self.assertTrue(torch.equal(good.grad, torch.full_like(good, 2.0)))

    def test_sanitizer_runs_before_clipping_and_smoothing(self):
        # Clipping would clamp an infinity to a finite bound and hide it from
        # the nonfinite counters; smoothing would spread one NaN over every
        # cell within its kernel and the later sanitizer would then discard
        # all of them. Sanitizing first keeps both to the single bad cell.
        import fit_spiral
        import flow_grad_smoothing
        from lazy_moment_adamw import robust_clip_

        step_source = inspect.getsource(fit_spiral.FitContext.step)
        self.assertLess(step_source.index('self._sanitize_nonfinite_grads_()'),
                        step_source.index('self._clip_flow_grads()'))
        self.assertLess(step_source.index('self._clip_flow_grads()'),
                        step_source.index('smooth_flow_grad_('))

        torch.manual_seed(0)
        param = torch.nn.Parameter(torch.zeros(1, 3, 7, 7, 7))
        param.grad = torch.rand_like(param) + 0.5
        param.grad[0, 0, 3, 3, 3] = float('nan')
        param.grad[0, 2, 1, 1, 1] = float('inf')
        reference = param.grad.clone()
        reference[0, 0, 3, 3, 3] = 0.0
        reference[0, 2, 1, 1, 1] = 0.0

        context = self._sanitize([('flow', param)])
        self.assertEqual(int(context.nonfinite_grad_by_param['flow']), 1)
        self.assertTrue(torch.equal(param.grad, reference))

        thresholds, fractions = robust_clip_(param.grad, 100.0)
        # Nothing finite exceeds 100x the median, and the (zeroed) infinity is
        # no longer counted as a clipped cell.
        self.assertEqual(float(fractions[0]), 0.0)
        self.assertTrue(torch.equal(param.grad, reference))

        flow_grad_smoothing.smooth_cartesian_(param.grad, 1.0)
        self.assertTrue(torch.isfinite(param.grad).all())
        # Smoothing a finite field leaves its neighbours non-zero rather than
        # discarding them, as the old ordering did.
        self.assertGreater(int((param.grad != 0).sum()), param.grad.numel() - 2)


class CpuTrackStorageTests(unittest.TestCase):
    @staticmethod
    def _line_track(length, *, z=10, y=10, axis=2):
        points = np.zeros((int(length) + 1, 3), dtype=np.float32)
        points[:, 0] = z
        points[:, 1] = y
        points[:, axis] = np.arange(int(length) + 1, dtype=np.float32)
        return points

    def test_only_sampled_track_batch_moves_to_training_device(self):
        tracks = [
            np.arange(18, dtype=np.float32).reshape(6, 3),
            np.arange(30, 48, dtype=np.float32).reshape(6, 3),
        ]
        prepared = prepare_main_phase_tracks(
            tracks,
            anchor_scroll_zyxs=None,
            exclusion_radius=0.0,
            device='cpu',
        )

        self.assertIn('flat_zyx_cpu', prepared)
        self.assertNotIn('flat_zyx', prepared)
        self.assertEqual(prepared['flat_zyx_cpu'].device.type, 'cpu')
        sample = _sample_prepared_track_points(prepared, 2, 4)
        self.assertEqual(sample['sampled_scroll'].shape, (4, 3))
        self.assertEqual(sample['sampled_scroll'].device.type, 'cpu')

    def test_tracks_entirely_outside_outer_shell_are_removed(self):
        class RadiusFiveShell:
            @staticmethod
            def lookup(points):
                radius = torch.linalg.norm(points[:, 1:], dim=-1)
                target = torch.full_like(radius, 5.0)
                confidence = torch.ones_like(radius)
                valid = torch.ones_like(radius, dtype=torch.bool)
                return target, radius, confidence, valid

        inside = np.array([[10, 1, 1], [10, 2, 2]], dtype=np.float32)
        crossing = np.array([[10, 6, 0], [10, 4, 0]], dtype=np.float32)
        outside = np.array([[10, 6, 0], [10, 7, 0]], dtype=np.float32)

        tracks, families = filter_tracks_to_outer_shell(
            [inside, crossing, outside], RadiusFiveShell(),
            ['horizontal', 'vertical', 'vertical'], max_points_per_chunk=2)

        self.assertEqual(len(tracks), 2)
        np.testing.assert_array_equal(tracks[0], inside)
        np.testing.assert_array_equal(tracks[1], crossing)
        self.assertEqual(families, ['horizontal', 'vertical'])

    def test_zero_exclusion_fast_path_drops_short_tracks_without_reordering(self):
        tracks = [
            np.array([[1, 2, 3]], dtype=np.float32),
            np.arange(18, dtype=np.float32).reshape(6, 3),
            np.arange(30, 48, dtype=np.float32).reshape(6, 3),
        ]
        prepared = prepare_main_phase_tracks(
            tracks,
            anchor_scroll_zyxs=None,
            exclusion_radius=0.0,
            device='cpu',
        )
        np.testing.assert_array_equal(
            prepared['flat_zyx_cpu'].numpy(),
            np.concatenate(tracks[1:], axis=0),
        )
        np.testing.assert_array_equal(prepared['offsets'].numpy(), [0, 6, 12])
        np.testing.assert_array_equal(prepared['lengths'].numpy(), [6, 6])

    def test_disabled_sampling_policies_preserve_seeded_legacy_draw(self):
        tracks = [
            self._line_track(5, y=10),
            self._line_track(7, y=20),
            self._line_track(9, y=30),
        ]
        legacy = prepare_main_phase_tracks(tracks, None, 0.0, 'cpu')
        configured = prepare_main_phase_tracks(
            tracks, None, 0.0, 'cpu',
            sampling_config={
                'track_length_bin_weights': None,
                'track_max_tortuosity': None,
                'track_max_track_crossing_per_step': 0,
            },
        )

        torch.manual_seed(123)
        legacy_sample = _sample_prepared_track_points(legacy, 3, 4)
        torch.manual_seed(123)
        configured_sample = _sample_prepared_track_points(configured, 3, 4)
        for key in (
                'track_idx', 'sampled_scroll', 'row_id', 'row_starts',
                'row_lengths', 'group_id', 'target_flat_idx',
                'target_source_idx'):
            torch.testing.assert_close(configured_sample[key], legacy_sample[key])

    def test_short_tracks_preserve_endpoints_without_forcing_target_count(self):
        short = self._line_track(2, y=10)
        long_a = self._line_track(8, y=20)
        long_b = self._line_track(10, y=30)
        prepared = prepare_main_phase_tracks(
            [short, long_a, long_b], None, 0.0, 'cpu')
        prepared['sampling_probabilities'] = torch.tensor([1., 0., 0.])

        torch.manual_seed(7)
        sample = _sample_prepared_track_points(prepared, 1, 4)

        self.assertEqual(sample['track_idx'].tolist(), [0])
        self.assertEqual(sample['row_lengths'].tolist(), [2])
        torch.testing.assert_close(
            sample['sampled_scroll'][0], torch.from_numpy(short[0]))
        torch.testing.assert_close(
            sample['sampled_scroll'][-1], torch.from_numpy(short[-1]))

    def test_complete_track_sample_stays_between_20_and_60_voxel_spacing(self):
        track = self._line_track(125, y=10)
        prepared = prepare_main_phase_tracks([track], None, 0.0, 'cpu')

        sample = _sample_prepared_track_points(
            prepared, 1, 24,
            min_sample_spacing=20.0, max_sample_spacing=60.0)
        points = sample['sampled_scroll']
        spacing = torch.linalg.norm(torch.diff(points, dim=0), dim=-1)

        torch.testing.assert_close(points[0], torch.from_numpy(track[0]))
        torch.testing.assert_close(points[-1], torch.from_numpy(track[-1]))
        self.assertLess(len(points), 24)
        self.assertGreaterEqual(float(spacing.min()), 20.0)
        self.assertLessEqual(float(spacing.max()), 60.0)

    def test_resampled_cache_key_tracks_both_spacing_bounds(self):
        track = self._line_track(125, y=10)
        prepared = prepare_main_phase_tracks([track], None, 0.0, 'cpu')

        _sample_prepared_track_points(
            prepared, 1, 4,
            min_sample_spacing=20.0, max_sample_spacing=60.0)
        self.assertEqual(list(prepared['resampled_cache']), [(20.0, 60.0)])

        _sample_prepared_track_points(
            prepared, 1, 4,
            min_sample_spacing=10.0, max_sample_spacing=40.0)
        self.assertEqual(list(prepared['resampled_cache']), [(10.0, 40.0)])

    def test_length_bin_weights_are_distributed_within_tertiles(self):
        tracks = [self._line_track(length, y=length * 2) for length in range(1, 10)]
        prepared = prepare_main_phase_tracks(
            tracks, None, 0.0, 'cpu',
            sampling_config={
                'track_length_bin_weights': [0.15, 0.25, 0.60],
                'track_max_tortuosity': None,
                'track_max_track_crossing_per_step': 0,
            },
        )

        probabilities = prepared['sampling_probabilities'].numpy()
        np.testing.assert_allclose([
            probabilities[:3].sum(),
            probabilities[3:6].sum(),
            probabilities[6:].sum(),
        ], [0.15, 0.25, 0.60], rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(probabilities[:3], np.full(3, 0.05))

    def test_length_bin_weights_can_change_on_prepared_tracks(self):
        tracks = [self._line_track(length, y=length * 2) for length in range(1, 10)]
        prepared = prepare_main_phase_tracks(tracks, None, 0.0, 'cpu')

        configure_prepared_track_sampling(prepared, {
            'track_length_bin_weights': [0.6, 0.3, 0.1],
        })

        probabilities = prepared['sampling_probabilities'].numpy()
        np.testing.assert_allclose([
            probabilities[:3].sum(),
            probabilities[3:6].sum(),
            probabilities[6:].sum(),
        ], [0.6, 0.3, 0.1], rtol=1e-6, atol=1e-7)

        configure_prepared_track_sampling(prepared, {
            'track_length_bin_weights': None,
        })
        self.assertNotIn('sampling_probabilities', prepared)

    def test_tortuosity_filter_is_opt_in_and_uses_arclength_over_chord(self):
        straight = np.array([
            [10, 10, 0], [10, 10, 5], [10, 10, 10],
        ], dtype=np.float32)
        tortuous = np.array([
            [10, 10, 0], [10, 13, 0], [10, 13, 4], [10, 10, 4],
        ], dtype=np.float32)

        unfiltered = prepare_main_phase_tracks(
            [straight, tortuous], None, 0.0, 'cpu',
            sampling_config={'track_max_tortuosity': None},
        )
        filtered = prepare_main_phase_tracks(
            [straight, tortuous], None, 0.0, 'cpu',
            sampling_config={'track_max_tortuosity': 2.0},
        )

        self.assertEqual(unfiltered['lengths'].numel(), 2)
        self.assertEqual(filtered['lengths'].numel(), 1)
        np.testing.assert_array_equal(filtered['flat_zyx_cpu'].numpy(), straight)

    @staticmethod
    def _crossings(tracks, families):
        """The crossing graph a fit builds from the store's crossing links,
        here found by Spiral's own exact-crossing builder."""
        csr = _build_crossing_partner_csr(tracks, families)
        return {'track_families': families, 'track_source_ids': csr['source_ids'],
                'track_graph': TrackGraph(csr)}

    def test_crossing_partners_are_sampled_from_all_exact_partners(self):
        primary = self._line_track(20, z=10, y=10, axis=2)

        def vertical_at(x):
            track = np.zeros((21, 3), dtype=np.float32)
            track[:, 0] = 10
            track[:, 1] = np.arange(21, dtype=np.float32)
            track[:, 2] = x
            return track

        tracks = [
            primary,
            vertical_at(4),
            vertical_at(10),
            vertical_at(16),
            primary.copy(),  # Opposite provenance, but parallel: reject it.
        ]
        prepared = prepare_main_phase_tracks(
            tracks, None, 0.0, 'cpu',
            sampling_config={
                'track_length_bin_weights': None,
                'track_max_tortuosity': None,
                'track_crossing_precompute_max': 2,
                'track_max_track_crossing_per_step': 2,
            },
            **self._crossings(
                tracks, ['horizontal', 'vertical', 'vertical', 'vertical', 'vertical']),
        )

        self.assertIn('crossing_index', prepared)
        self.assertEqual(
            int(prepared['crossing_index_stats']['directed_crossings']), 6)

        configure_prepared_track_sampling(prepared, {
            'track_max_track_crossing_per_step': 1,
        })

        # Force primary track zero so the first draw uses the Run-scoped limit.
        prepared['sampling_probabilities'] = torch.tensor([1., 0., 0., 0., 0.])
        torch.manual_seed(123)
        first = _sample_prepared_track_points(prepared, 1, 4)
        torch.manual_seed(123)
        repeated = _sample_prepared_track_points(prepared, 1, 4)
        np.testing.assert_array_equal(
            first['track_idx'].numpy(), repeated['track_idx'].numpy())
        self.assertEqual(first['track_idx'][0], 0)
        self.assertIn(int(first['track_idx'][1]), {1, 2, 3})
        sample = first
        self.assertEqual(sample['row_lengths'].shape, (2,))
        self.assertEqual(sample['group_id'].tolist(), [0, 0])
        self.assertEqual(sample['group_width'], 2)

        configure_prepared_track_sampling(prepared, {
            'track_max_track_crossing_per_step': 2,
        })
        sample = _sample_prepared_track_points(prepared, 1, 4)
        self.assertEqual(sample['track_idx'][0], 0)
        self.assertEqual(len(set(sample['track_idx'][1:].tolist())), 2)
        self.assertTrue(set(sample['track_idx'][1:].tolist()) <= {1, 2, 3})
        self.assertEqual(sample['group_width'], 3)
        for primary_flat, partner_flat in zip(
                sample['primary_cross_flat'], sample['partner_cross_flat']):
            torch.testing.assert_close(
                sample['sampled_scroll'][primary_flat],
                sample['sampled_scroll'][partner_flat],
            )

        configure_prepared_track_sampling(prepared, {
            'track_max_track_crossing_per_step': 1,
        })
        observed = set()
        for seed in range(32):
            torch.manual_seed(seed)
            draw = _sample_prepared_track_points(prepared, 1, 4)
            observed.add(int(draw['track_idx'][1]))
        self.assertEqual(observed, {1, 2, 3})

    def test_crossing_index_uses_first_local_index_for_repeated_voxel(self):
        horizontal = np.array([
            [10, 10, 0],
            [10, 10, 1],
            [10, 10, 2],
            [10, 10, 1],
            [10, 10, 2],
            [10, 10, 3],
        ], dtype=np.float32)
        vertical = np.array([
            [10, 8, 2],
            [10, 9, 2],
            [10, 10, 2],
            [10, 11, 2],
            [10, 12, 2],
        ], dtype=np.float32)
        same_family = vertical.copy()
        tracks = [horizontal, vertical, same_family]
        prepared = prepare_main_phase_tracks(
            tracks, None, 0.0, 'cpu',
            sampling_config={
                'track_crossing_precompute_max': 1,
                'track_max_track_crossing_per_step': 1,
            },
            **self._crossings(tracks, ['horizontal', 'vertical', 'vertical']),
        )

        self.assertEqual(
            int(prepared['crossing_index_stats']['directed_crossings']), 4)
        prepared['sampling_probabilities'] = torch.tensor([1., 0., 0.])
        sample = _sample_prepared_track_points(prepared, 1, 4)
        self.assertEqual(sample['track_idx'][0], 0)
        self.assertIn(int(sample['track_idx'][1]), {1, 2})
        torch.testing.assert_close(
            sample['sampled_scroll'][sample['primary_cross_flat'][0]],
            sample['sampled_scroll'][sample['partner_cross_flat'][0]],
        )

    def test_track_point_packing_is_chunk_independent(self):
        points = np.array([
            [0, 0, 0],
            [1, 2, 3],
            [(1 << 20) - 1, (1 << 20) - 2, (1 << 20) - 3],
        ], dtype=np.float32)
        expected = (
            points[:, 0].astype(np.uint64) << np.uint64(40)
            | points[:, 1].astype(np.uint64) << np.uint64(20)
            | points[:, 2].astype(np.uint64)
        )
        np.testing.assert_array_equal(
            _pack_track_points(points, chunk_size=1), expected)
        np.testing.assert_array_equal(
            _pack_track_points(points, chunk_size=len(points)), expected)

    def test_crossing_group_uses_one_radius_target_for_both_tracks(self):
        shifted = torch.tensor([0., 0., 10., 10.])
        target_values = shifted.reshape(2, 2)
        row_id = torch.tensor([0, 0, 1, 1])
        group_id = torch.tensor([0, 0])
        row_slot = torch.tensor([0, 1])
        cfg = {
            'track_radius_target': 'mean',
            'track_radius_loss_margin': 0.0,
            'track_radius_within_norm_p': 1.0,
        }

        loss, targets, _ = _grouped_same_radius_loss(
            shifted, target_values, row_id, group_id, row_slot,
            1, 2, torch.tensor(10.0), cfg)

        torch.testing.assert_close(targets, torch.tensor([5.0]))
        torch.testing.assert_close(loss, torch.tensor(5.0))

    def test_sampling_policy_defaults_to_20_and_60_voxel_spacing(self):
        policy = validate_track_sampling_config({})
        self.assertEqual(policy['min_sample_spacing'], 20.0)
        self.assertEqual(policy['max_sample_spacing'], 60.0)

    def test_sampling_policy_validation_rejects_malformed_values(self):
        with self.assertRaisesRegex(ValueError, 'short, medium, long'):
            validate_track_sampling_config({'track_length_bin_weights': [1, 2]})
        with self.assertRaisesRegex(ValueError, '>= 1'):
            validate_track_sampling_config({'track_max_tortuosity': 0.9})
        with self.assertRaisesRegex(ValueError, 'non-negative integer'):
            validate_track_sampling_config({'track_max_track_crossing_per_step': 1.5})
        with self.assertRaisesRegex(ValueError, 'non-negative integer'):
            validate_track_sampling_config({
                'track_crossing_precompute_max': -1,
            })
        with self.assertRaisesRegex(ValueError, 'finite number > 0'):
            validate_track_sampling_config({'track_max_sample_spacing': 0})
        with self.assertRaisesRegex(ValueError, 'finite number > 0'):
            validate_track_sampling_config({'track_min_sample_spacing': 0})
        with self.assertRaisesRegex(ValueError, 'must be <='):
            validate_track_sampling_config({
                'track_min_sample_spacing': 61,
                'track_max_sample_spacing': 60,
            })

    def test_staged_track_backward_matches_combined_backward(self):
        class Translation:
            def __init__(self, parameter, sign=1.0):
                self.parameter = parameter
                self.sign = sign

            def __call__(self, points):
                return points + self.parameter * self.sign

            @property
            def inv(self):
                return Translation(self.parameter, -self.sign)

        tracks = [
            np.array([[1, 5, 8], [2, 6, 9], [3, 7, 10], [4, 8, 11]], dtype=np.float32),
            np.array([[5, 9, 12], [6, 10, 13], [7, 11, 14], [8, 12, 15]], dtype=np.float32),
        ]
        prepared = prepare_main_phase_tracks(tracks, None, 0.0, 'cpu')
        config = {
            'sample_count_tracks_per_step': 2,
            'sample_count_track_points_per_step': 4,
            'track_radius_loss_margin': 0.025,
            'track_radius_target': 'mean',
            'track_radius_within_norm_p': 3.0,
            'track_dt_loss_margin': 0.025,
            'track_dt_within_track_norm_p': 3.0,
            'track_dt_norm_p': 0.5,
        }
        dr = torch.tensor(10.0)

        combined_parameter = torch.tensor(0.2, requires_grad=True)
        torch.manual_seed(12)
        combined_parts = list(iter_track_losses(
            Translation(combined_parameter), dr, prepared, config, compute_dt=True,
        ))
        sum(value for _, value in combined_parts).backward()

        staged_parameter = torch.tensor(0.2, requires_grad=True)
        torch.manual_seed(12)
        staged_parts = []
        for name, value in iter_track_losses(
            Translation(staged_parameter), dr, prepared, config, compute_dt=True,
        ):
            staged_parts.append((name, value.detach()))
            value.backward()

        self.assertEqual([name for name, _ in staged_parts], ['track_radius', 'track_dt'])
        torch.testing.assert_close(
            torch.stack([value for _, value in staged_parts]),
            torch.stack([value.detach() for _, value in combined_parts]),
        )
        torch.testing.assert_close(staged_parameter.grad, combined_parameter.grad)


class LazyPatchCacheTests(unittest.TestCase):
    def test_large_derived_tensors_are_lazy_and_releasable(self):
        zyxs = torch.zeros([5, 6, 3], dtype=torch.float32)
        patch = Patch(zyxs, torch.ones(3), None, None)
        self.assertIsNone(patch._valid_vertex_indices)
        self.assertIsNone(patch._valid_quad_indices)
        self.assertIsNone(patch._valid_zyxs)
        self.assertEqual(patch.valid_zyxs.shape, (30, 3))
        patch.release_derived_caches()
        self.assertIsNone(patch._valid_zyxs)


class CheckpointLoadingTests(unittest.TestCase):
    def test_modern_checkpoint_loads_on_cpu(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'checkpoint.pt'
            torch.save({'tensor': torch.arange(8), 'cfg': {'value': 3}}, path)
            loaded = load_checkpoint_cpu(path)
            torch.testing.assert_close(loaded['tensor'], torch.arange(8))
            self.assertEqual(loaded['cfg']['value'], 3)


if __name__ == '__main__':
    unittest.main()
