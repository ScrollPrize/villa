"""Tests for releasing persistent flow-field gradient accumulators.

Verifies that ``release_grad_buffers()`` on every flow-field implementation
(Cartesian upsampled and direct-LR, Cylindrical, B-Spline, and
B-Spline-Cylindrical), ``SpiralAndTransform.release_flow_grad_buffers()``, and
``FitContext.run()``:

- Clear persistent accumulator tensors, pending flags, and parameter ``.grad``
  references cleanly and idempotently.
- Re-allocate cleanly on subsequent training steps with numerical parity
  against continuous (unreleased) training.
- Invalidate ``graph_rk4`` forward/backward CUDA graph caches and drop
  ``_graph_low_buf`` under ``FIT_SPIRAL_GRAPH_RK4=1`` so graph entries do not
  pin released storage or double-allocate on subsequent steps.
- Actually release GPU memory when the cached training transform is rebound.
- Run only after the training loop in ``FitContext.run()`` (never inside
  ``_save_model`` or ``_maybe_save_headless_checkpoint``).
"""

import ast
import gc
import inspect
import sys
import textwrap
import types
import weakref
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import flow_triton
from config import Config
from flow_fields import (
    BSplineCylindricalFlowField,
    BSplineFlowField,
    CartesianFlowField,
    CylindricalFlowField,
)
from transforms import SpiralAndTransform


N_STEPS = 3
H = 1.0 / N_STEPS

cuda_only = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason='requires CUDA',
)
cuda_triton = pytest.mark.skipif(
    not torch.cuda.is_available() or not flow_triton._HAS_TRITON,
    reason='requires CUDA and Triton',
)


def _make_field(kind, device='cpu', seed=7, num_stages=2, resolution=(12, 16, 16),
                spatial_scale_factor=4, direct_lr=False):
    torch.manual_seed(seed)
    if kind == 'cartesian':
        field = CartesianFlowField(
            torch.tensor(resolution),
            spatial_scale_factor=spatial_scale_factor,
            num_stages=num_stages,
            direct_lr=direct_lr,
        )
    else:
        cls = {
            'cylindrical': CylindricalFlowField,
            'bspline': BSplineFlowField,
            'bspline_cylindrical': BSplineCylindricalFlowField,
        }[kind]
        field = cls(
            resolution,
            spatial_scale_factor=spatial_scale_factor,
            num_stages=num_stages,
        )
    field = field.to(device)
    with torch.no_grad():
        field.flows[0].uniform_(-0.03, 0.03)
        field.flows[1].uniform_(-0.012, 0.012)
    return field


def _make_points(n, device='cpu', seed=17):
    gen = torch.Generator(device=device).manual_seed(seed)
    return (0.15 + 0.7 * torch.rand(n, 3, generator=gen, device=device)).requires_grad_(True)


def _run_step(field, points, upstream, reverse=False):
    h = -H if reverse else H
    out = field.get_integrator()(points, h, N_STEPS, reverse=reverse)
    out.backward(upstream)
    field.apply_accumulated_field_grad()
    return out.detach()


def _assert_all_cleared(field):
    for flow in field.flows:
        assert flow.grad is None
    if isinstance(field, CartesianFlowField):
        assert field._field_grad_acc is None
        assert field._lr_grad_acc is None
        assert field._pending_lr_upsampled is None
        assert field._pending_direct is False
        assert getattr(field, '_graph_low_buf', None) is None
    else:
        assert field._pending_field_graphs is None
        assert field._lr_grad_acc is None
        assert field._hr_grad_acc is None
        assert field._pending_fused is False
        if isinstance(field, CylindricalFlowField):
            assert field._lr_scatter_acc is None
            assert field._hr_scatter_acc is None


def _make_small_spiral_model(flow_field_type='cartesian', device='cpu', seed=19):
    cfg = Config().as_dict()
    cfg['model_flow_field_type'] = flow_field_type
    cfg['model_gap_expander_num_windings'] = 10
    cfg['model_gap_expander_capacity_windings'] = 10
    z_span = 16 * 12
    flow_min = torch.tensor([0, -96, -96], dtype=torch.int64, device=device)
    flow_max = torch.tensor([z_span, 96, 96], dtype=torch.int64, device=device)
    zs = torch.arange(0, z_span + 1, dtype=torch.float32, device=device)
    umbilicus = torch.stack(
        [zs, torch.full_like(zs, 3.0), torch.full_like(zs, -2.0)], dim=-1,
    )
    torch.manual_seed(seed)
    model = SpiralAndTransform(
        flow_integration_steps=3,
        flow_integration_solver='rk4',
        flow_min_corner_zyx=flow_min,
        flow_max_corner_zyx=flow_max,
        umbilicus_zyx=umbilicus,
        config=cfg,
        spiral_outward_sense='CW',
    ).to(device)
    with torch.no_grad():
        for param in model.parameters():
            if param.numel() > 1:
                param.normal_(std=0.01)
    return model


# ---------------------------------------------------------------------------
# (a) Release & idempotency across all four flow-field classes (CPU & CUDA)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    'kind', ['cartesian', 'cylindrical', 'bspline', 'bspline_cylindrical'],
)
def test_release_grad_buffers_cpu_all_flow_fields(monkeypatch, kind):
    monkeypatch.delenv('FIT_SPIRAL_DIRECT_LR', raising=False)
    field = _make_field(kind, device='cpu', seed=11)
    pts = _make_points(43, device='cpu', seed=101)
    upstream = torch.randn(pts.shape, generator=torch.Generator().manual_seed(3))

    _run_step(field, pts, upstream)
    assert all(f.grad is not None for f in field.flows)
    if kind == 'cartesian':
        assert field._field_grad_acc is not None

    field.release_grad_buffers()
    _assert_all_cleared(field)

    # Idempotent second call and no-op apply_accumulated_field_grad after release.
    field.release_grad_buffers()
    field.apply_accumulated_field_grad()
    _assert_all_cleared(field)


@pytest.mark.parametrize(
    'kind', ['cartesian', 'cylindrical', 'bspline', 'bspline_cylindrical'],
)
def test_release_clears_unflushed_pending_state_cpu(monkeypatch, kind):
    monkeypatch.delenv('FIT_SPIRAL_DIRECT_LR', raising=False)
    field = _make_field(kind, device='cpu', seed=13)
    pts = _make_points(29, device='cpu', seed=103)

    # Forward only (no apply_accumulated_field_grad) arms pending records.
    out = field.get_integrator()(pts, H, N_STEPS)
    if kind == 'cartesian':
        assert field._pending_lr_upsampled is not None
    else:
        assert field._pending_field_graphs is not None

    del out
    field.release_grad_buffers()
    _assert_all_cleared(field)

    # A fresh step must succeed without tripping pending-record assertions.
    pts2 = _make_points(29, device='cpu', seed=104)
    upstream = torch.randn(pts2.shape, generator=torch.Generator().manual_seed(5))
    _run_step(field, pts2, upstream)
    assert all(f.grad is not None for f in field.flows)


@cuda_triton
@pytest.mark.parametrize(
    'kind, direct_lr',
    [
        ('cartesian', False),
        ('cartesian', True),
        ('cylindrical', False),
        ('bspline', False),
        ('bspline_cylindrical', False),
    ],
)
def test_release_grad_buffers_cuda_all_flow_fields(monkeypatch, kind, direct_lr):
    monkeypatch.setenv('FIT_SPIRAL_TRITON', '1')
    monkeypatch.setenv('FIT_SPIRAL_DIRECT_LR', '1' if direct_lr else '0')
    field = _make_field(kind, device='cuda', seed=17, direct_lr=direct_lr)
    pts = _make_points(67, device='cuda', seed=201)
    upstream = torch.randn(
        pts.shape,
        generator=torch.Generator(device='cuda').manual_seed(7),
        device='cuda',
    )

    _run_step(field, pts, upstream)
    assert all(f.grad is not None for f in field.flows)
    if kind == 'cartesian':
        assert field._field_grad_acc is not None
        if direct_lr:
            assert field._lr_grad_acc is not None
    else:
        assert field._lr_grad_acc is not None
        assert field._hr_grad_acc is not None
        if kind == 'bspline_cylindrical':
            assert field._lr_scatter_acc is not None
            assert field._hr_scatter_acc is not None

    field.release_grad_buffers()
    _assert_all_cleared(field)

    # Idempotent second call and safe apply_accumulated_field_grad no-op.
    field.release_grad_buffers()
    field.apply_accumulated_field_grad()
    _assert_all_cleared(field)


# ---------------------------------------------------------------------------
# (b) Re-allocation & numerical parity after release (CPU & CUDA)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    'kind', ['cartesian', 'cylindrical', 'bspline', 'bspline_cylindrical'],
)
def test_reallocation_and_parity_after_release_cpu(monkeypatch, kind):
    monkeypatch.delenv('FIT_SPIRAL_DIRECT_LR', raising=False)
    continuous = _make_field(kind, device='cpu', seed=23)
    released = _make_field(kind, device='cpu', seed=23)
    released.load_state_dict(continuous.state_dict())

    gen_u = torch.Generator().manual_seed(31)
    pts1 = _make_points(37, device='cpu', seed=301)
    u1 = torch.randn(pts1.shape, generator=gen_u)
    _run_step(continuous, pts1.detach().clone().requires_grad_(True), u1)
    _run_step(released, pts1.detach().clone().requires_grad_(True), u1)

    for flow in continuous.flows:
        flow.grad = None
    released.release_grad_buffers()
    _assert_all_cleared(released)

    pts2_c = _make_points(41, device='cpu', seed=302)
    pts2_r = pts2_c.detach().clone().requires_grad_(True)
    u2 = torch.randn(pts2_c.shape, generator=gen_u)
    out_c = _run_step(continuous, pts2_c, u2, reverse=True)
    out_r = _run_step(released, pts2_r, u2, reverse=True)

    torch.testing.assert_close(out_r, out_c, rtol=0.0, atol=0.0)
    torch.testing.assert_close(pts2_r.grad, pts2_c.grad, rtol=0.0, atol=0.0)
    for level in range(2):
        torch.testing.assert_close(
            released.flows[level].grad, continuous.flows[level].grad,
            rtol=1e-6, atol=1e-7,
        )


@cuda_triton
@pytest.mark.parametrize(
    'kind, direct_lr',
    [
        ('cartesian', False),
        ('cartesian', True),
        ('cylindrical', False),
        ('bspline', False),
        ('bspline_cylindrical', False),
    ],
)
def test_reallocation_and_parity_after_release_cuda(monkeypatch, kind, direct_lr):
    monkeypatch.setenv('FIT_SPIRAL_TRITON', '1')
    monkeypatch.setenv('FIT_SPIRAL_DIRECT_LR', '1' if direct_lr else '0')
    continuous = _make_field(kind, device='cuda', seed=29, direct_lr=direct_lr)
    released = _make_field(kind, device='cuda', seed=29, direct_lr=direct_lr)
    released.load_state_dict(continuous.state_dict())

    gen_u = torch.Generator(device='cuda').manual_seed(37)
    pts1 = _make_points(73, device='cuda', seed=401)
    u1 = torch.randn(pts1.shape, generator=gen_u, device='cuda')
    _run_step(continuous, pts1.detach().clone().requires_grad_(True), u1)
    _run_step(released, pts1.detach().clone().requires_grad_(True), u1)

    for flow in continuous.flows:
        flow.grad = None
    released.release_grad_buffers()
    _assert_all_cleared(released)

    pts2_c = _make_points(79, device='cuda', seed=402)
    pts2_r = pts2_c.detach().clone().requires_grad_(True)
    u2 = torch.randn(pts2_c.shape, generator=gen_u, device='cuda')
    out_c = _run_step(continuous, pts2_c, u2, reverse=True)
    out_r = _run_step(released, pts2_r, u2, reverse=True)

    torch.testing.assert_close(out_r, out_c, rtol=0.0, atol=0.0)
    torch.testing.assert_close(pts2_r.grad, pts2_c.grad, rtol=1e-6, atol=1e-6)
    for level in range(2):
        # Atomic-add ordering in fused CUDA kernels can differ at fp32 ULP level.
        torch.testing.assert_close(
            released.flows[level].grad, continuous.flows[level].grad,
            rtol=1e-5, atol=1e-6,
        )


# ---------------------------------------------------------------------------
# (c) CUDA graph-mode (FIT_SPIRAL_GRAPH_RK4=1) safety test
# ---------------------------------------------------------------------------


@cuda_only
def test_graph_rk4_release_clears_caches_and_reclaims_vram(monkeypatch):
    import graph_rk4

    monkeypatch.setenv('FIT_SPIRAL_GRAPH_RK4', '1')
    monkeypatch.setenv('FIT_SPIRAL_DIRECT_LR', '0')
    monkeypatch.setattr(flow_triton, 'rk4_triton_available', lambda *a, **k: False)

    graph_rk4.clear()
    gc.collect()
    torch.cuda.empty_cache()

    try:
        # [2, 3, 48, 96, 96] float32 -> ~10.125 MiB each for _field_grad_acc
        # and _graph_low_buf (~20.25 MiB combined).
        field = _make_field(
            'cartesian',
            device='cuda',
            seed=41,
            num_stages=2,
            resolution=(48, 96, 96),
            spatial_scale_factor=4,
            direct_lr=False,
        )
        reference = _make_field(
            'cartesian',
            device='cuda',
            seed=41,
            num_stages=2,
            resolution=(48, 96, 96),
            spatial_scale_factor=4,
            direct_lr=False,
        )
        reference.load_state_dict(field.state_dict())

        pts1 = _make_points(128, device='cuda', seed=501)
        u1 = torch.randn(
            pts1.shape,
            generator=torch.Generator(device='cuda').manual_seed(51),
            device='cuda',
        )
        out1 = field.get_integrator()(pts1, H, N_STEPS)
        out1.backward(u1)
        field.apply_accumulated_field_grad()
        del out1, pts1, u1

        assert field._field_grad_acc is not None
        assert getattr(field, '_graph_low_buf', None) is not None
        fwd_entries_before = len(graph_rk4._FWD)
        bwd_entries_before = len(graph_rk4._BWD)
        assert fwd_entries_before == 2
        assert bwd_entries_before == 2

        acc_bytes = field._field_grad_acc.nbytes
        low_buf_bytes = field._graph_low_buf.nbytes
        acc_ref = weakref.ref(field._field_grad_acc)
        low_ref = weakref.ref(field._graph_low_buf)

        # Even if FIT_SPIRAL_GRAPH_RK4 is toggled off before release, loaded
        # graph_rk4 caches must still be cleared.
        monkeypatch.setenv('FIT_SPIRAL_GRAPH_RK4', '0')
        torch.cuda.synchronize()
        alloc_before = torch.cuda.memory_allocated()

        field.release_grad_buffers()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        alloc_after = torch.cuda.memory_allocated()

        assert len(graph_rk4._FWD) == 0
        assert len(graph_rk4._BWD) == 0
        _assert_all_cleared(field)
        assert acc_ref() is None
        assert low_ref() is None
        assert (alloc_before - alloc_after) >= (acc_bytes + low_buf_bytes)

        # Re-enable graph mode and run a second step: must re-capture cleanly
        # with no stale entries, no double allocation, and matching gradients.
        monkeypatch.setenv('FIT_SPIRAL_GRAPH_RK4', '1')
        pts2_g = _make_points(128, device='cuda', seed=502)
        pts2_r = pts2_g.detach().clone().requires_grad_(True)
        u2 = torch.randn(
            pts2_g.shape,
            generator=torch.Generator(device='cuda').manual_seed(52),
            device='cuda',
        )
        out2_g = field.get_integrator()(pts2_g, H, N_STEPS)
        out2_g.backward(u2)
        field.apply_accumulated_field_grad()

        monkeypatch.setenv('FIT_SPIRAL_GRAPH_RK4', '0')
        out2_r = reference.get_integrator()(pts2_r, H, N_STEPS)
        out2_r.backward(u2)
        reference.apply_accumulated_field_grad()

        assert len(graph_rk4._FWD) == fwd_entries_before
        assert len(graph_rk4._BWD) == bwd_entries_before
        torch.testing.assert_close(out2_g.detach(), out2_r.detach(), rtol=0.0, atol=0.0)
        torch.testing.assert_close(pts2_g.grad, pts2_r.grad, rtol=0.0, atol=0.0)
        for level in range(2):
            torch.testing.assert_close(
                field.flows[level].grad, reference.flows[level].grad,
                rtol=1e-5, atol=1e-6,
            )

        # Verify no double-allocation after recapture relative to first step.
        del out2_g, out2_r, pts2_g, pts2_r, u2, reference
        gc.collect()
        torch.cuda.synchronize()
        alloc_recaptured = torch.cuda.memory_allocated()
        assert alloc_recaptured <= alloc_before + (2 << 20)
    finally:
        graph_rk4.clear()
        gc.collect()
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# (d) Direct CUDA VRAM release verification on sizable lattices
# ---------------------------------------------------------------------------


@cuda_triton
@pytest.mark.parametrize('direct_lr', [False, True])
def test_cuda_vram_decreases_after_release_cartesian(monkeypatch, direct_lr):
    monkeypatch.setenv('FIT_SPIRAL_TRITON', '1')
    monkeypatch.setenv('FIT_SPIRAL_DIRECT_LR', '1' if direct_lr else '0')
    gc.collect()
    torch.cuda.empty_cache()

    # [2, 3, 64, 128, 128] float32 -> 24.0 MiB HR accumulator (+ LR in direct_lr).
    field = _make_field(
        'cartesian',
        device='cuda',
        seed=53,
        num_stages=2,
        resolution=(64, 128, 128),
        spatial_scale_factor=6,
        direct_lr=direct_lr,
    )
    pts = _make_points(256, device='cuda', seed=601)
    upstream = torch.randn(
        pts.shape,
        generator=torch.Generator(device='cuda').manual_seed(61),
        device='cuda',
    )
    _run_step(field, pts, upstream)
    del pts, upstream

    # Mirror optimizer.zero_grad(set_to_none=True): parameter .grad is cleared,
    # yet the persistent accumulator stays allocated until release_grad_buffers().
    for flow in field.flows:
        flow.grad = None
    gc.collect()
    torch.cuda.synchronize()

    expected_bytes = field._field_grad_acc.nbytes
    if direct_lr:
        expected_bytes += field._lr_grad_acc.nbytes
    assert expected_bytes >= 24 * (1 << 20)

    alloc_before = torch.cuda.memory_allocated()
    field.release_grad_buffers()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    alloc_after = torch.cuda.memory_allocated()

    assert (alloc_before - alloc_after) >= expected_bytes


@cuda_triton
def test_cuda_vram_decreases_after_release_bspline_cylindrical(monkeypatch):
    monkeypatch.setenv('FIT_SPIRAL_TRITON', '1')
    gc.collect()
    torch.cuda.empty_cache()

    field = _make_field(
        'bspline_cylindrical',
        device='cuda',
        seed=59,
        num_stages=2,
        resolution=(48, 128, 128),
        spatial_scale_factor=4,
    )
    pts = _make_points(256, device='cuda', seed=602)
    upstream = torch.randn(
        pts.shape,
        generator=torch.Generator(device='cuda').manual_seed(62),
        device='cuda',
    )
    _run_step(field, pts, upstream)
    del pts, upstream

    for flow in field.flows:
        flow.grad = None
    gc.collect()
    torch.cuda.synchronize()

    expected_bytes = (
        field._lr_grad_acc.nbytes
        + field._hr_grad_acc.nbytes
        + field._lr_scatter_acc.nbytes
        + field._hr_scatter_acc.nbytes
    )
    assert expected_bytes > 0

    alloc_before = torch.cuda.memory_allocated()
    field.release_grad_buffers()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    alloc_after = torch.cuda.memory_allocated()

    assert (alloc_before - alloc_after) >= expected_bytes


# ---------------------------------------------------------------------------
# (e) SpiralAndTransform delegation, rebind requirement, & FitContext lifecycle
# ---------------------------------------------------------------------------


def test_spiral_and_transform_delegates_and_rebind_drops_closure_pin():
    model = _make_small_spiral_model('cartesian', device='cpu', seed=67)
    transform = model.get_slice_to_spiral_transform()
    pts = torch.tensor([[80.0, 20.0, 20.0]], requires_grad=True)
    y = transform(pts)
    y.square().sum().backward()
    model.flow_field.apply_accumulated_field_grad()
    acc_ref = weakref.ref(model.flow_field._field_grad_acc)
    del y, pts

    # Rebind first (as FitContext.run does) so the old cached integrator
    # closure does not keep _field_grad_acc alive.
    with torch.no_grad():
        transform = model.get_slice_to_spiral_transform()
    model.release_flow_grad_buffers()
    gc.collect()

    assert acc_ref() is None
    _assert_all_cleared(model.flow_field)
    assert transform is not None

    # Guard against custom flow_field modules lacking release_grad_buffers.
    model.flow_field = torch.nn.Identity()
    model.release_flow_grad_buffers()


def test_fit_context_autosave_does_not_release_and_run_releases_before_final_save(monkeypatch):
    import fit_spiral

    # 1. Static AST check: _save_model and _maybe_save_headless_checkpoint
    #    must never invoke release_flow_grad_buffers.
    for method_name in ('_save_model', '_maybe_save_headless_checkpoint'):
        src = textwrap.dedent(inspect.getsource(getattr(fit_spiral.FitContext, method_name)))
        tree = ast.parse(src)
        called_attrs = {
            node.func.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        }
        assert 'release_flow_grad_buffers' not in called_attrs

    # 2. Runtime check on _maybe_save_headless_checkpoint: mid-training
    #    autosave saves without touching flow gradient buffers.
    events = []
    autosave_ctx = types.SimpleNamespace(
        num_training_steps=fit_spiral._HEADLESS_AUTOSAVE_INTERVAL * 2,
        dist=types.SimpleNamespace(is_main_process=True),
        spiral_and_transform=types.SimpleNamespace(
            release_flow_grad_buffers=lambda: events.append('release'),
        ),
        _save_model=lambda suffix, it: events.append(('save', suffix, it)),
    )
    fit_spiral.FitContext._maybe_save_headless_checkpoint(
        autosave_ctx, fit_spiral._HEADLESS_AUTOSAVE_INTERVAL,
    )
    assert events == [('save', 'fitted', fit_spiral._HEADLESS_AUTOSAVE_INTERVAL)]

    # 3. Runtime check on FitContext.run() for both main and non-main ranks:
    #    verifies exact order: training steps -> _bind_transform -> release ->
    #    (empty_cache on CUDA) -> _save_model('fitted', ...) -> export.
    monkeypatch.setattr(
        fit_spiral,
        'save_overlay_and_print_satisfaction',
        lambda suffix, **kw: run_events.append(('export', suffix)),
    )
    for is_main in (True, False):
        run_events = []
        ctx = types.SimpleNamespace(
            progress=None,
            dist=types.SimpleNamespace(is_main_process=is_main),
            device=torch.device('cpu'),
            start_iteration=0,
            num_training_steps=2,
            config={'output_save_png_visualizations': False},
            check_cuda_ready=lambda: None,
            load_host_inputs=lambda: None,
            prepare_output=lambda: None,
            build_device_state=lambda: None,
            step=lambda it: (run_events.append(('step', it)) or (0.0, {}, {}, {})),
            log_step_metrics=lambda *a: None,
            _maybe_save_headless_checkpoint=lambda it: run_events.append(('maybe_autosave', it)),
            _bind_transform_to_current_parameters=lambda: run_events.append('bind_transform'),
            spiral_and_transform=types.SimpleNamespace(
                release_flow_grad_buffers=lambda: run_events.append('release_grad_buffers'),
            ),
            _save_model=lambda suffix, steps: run_events.append(('save_model', suffix, steps)),
            slice_to_spiral_transform=None,
            dr_per_winding=None,
            verified_patches_list=[],
            verified_patches={},
            patch_atlas=None,
            unattached_pcl_strips=[],
            tracks=[],
            out_path='/unused',
            z_begin=0,
            z_end=1,
            flow_field_radius=1,
            flow_min_corner_spiral_zyx=None,
            flow_max_corner_spiral_zyx=None,
            umbilicus=None,
            render_volume_scale=1,
            voxel_size_um=1.0,
            z_direction_is_top_to_bottom=True,
            run_tag=None,
        )
        fit_spiral.FitContext.run(ctx)

        expected = [
            ('step', 0),
            ('maybe_autosave', 1),
            ('step', 1),
            ('maybe_autosave', 2),
            'bind_transform',
            'release_grad_buffers',
        ]
        if is_main:
            expected.extend([
                ('save_model', 'fitted', 2),
                ('export', 'fitted'),
            ])
        assert run_events == expected
