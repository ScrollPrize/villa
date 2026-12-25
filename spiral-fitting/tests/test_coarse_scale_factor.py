"""Validation, rebuild safety, and sampler compatibility for model_flow_coarse_scale_factor."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

SPIRAL_DIR = Path(__file__).resolve().parents[1]
if str(SPIRAL_DIR) not in sys.path:
    sys.path.insert(0, str(SPIRAL_DIR))

from checkpoint_migrations import tolerate_config
from config import (
    CHECKPOINT_MODEL_SHAPE_KEYS,
    MODEL_STAGE_KEYS,
    NEW_FIT_KEYS,
    Config,
    validate_flow_coarse_scale_factor,
    validate_flow_lattice_config,
)
import flow_fields
import flow_triton
from flow_fields import (
    BSplineCylindricalFlowField,
    BSplineFlowField,
    CartesianFlowField,
    CylindricalFlowField,
)
from spiral_runtime import merge_session_config
from fit_session import SpiralRunConfig


def test_catalog_and_config_enforce_positive_integer_coarse_factor():
    catalog = Config.catalog()
    fields = catalog["schema"]["fields"]
    spec = fields["model_flow_coarse_scale_factor"]
    assert catalog["defaults"]["model_flow_coarse_scale_factor"] == 6
    assert spec["type"] == "integer"
    assert spec["minimum"] == 1
    assert spec["runtime_impact"] == "new_fit"
    assert spec["rebuild_stage"] == "model"
    assert "model_flow_coarse_scale_factor" in CHECKPOINT_MODEL_SHAPE_KEYS
    assert "model_flow_coarse_scale_factor" in MODEL_STAGE_KEYS
    assert "model_flow_coarse_scale_factor" in NEW_FIT_KEYS

    # Help strings reflect the configurable ratio and checkpoint shape match.
    assert "model_flow_coarse_scale_factor" in fields["model_flow_voxel_resolution"]["description"]
    assert "model_flow_coarse_scale_factor" in fields["optimizer_flow_grad_smoothing_sigma_voxels"]["description"]
    assert "cannot be loaded" in spec["description"]

    for good in (1, 6, 8, 12):
        assert Config({"model_flow_coarse_scale_factor": good}).model_flow_coarse_scale_factor == good
        assert validate_flow_coarse_scale_factor(good) == good

    for bad in (0, -1, -6, 8.5, 6.0, True, False, "6", None):
        with pytest.raises(ValueError):
            Config({"model_flow_coarse_scale_factor": bad})
        with pytest.raises(ValueError):
            validate_flow_coarse_scale_factor(bad)


def test_checkpoint_tolerance_defaults_legacy_and_rejects_invalid_coarse_factor():
    defaults = Config().as_dict()
    legacy = {k: v for k, v in defaults.items() if k != "model_flow_coarse_scale_factor"}
    migrated, notes = tolerate_config(legacy, defaults=defaults)
    assert migrated["model_flow_coarse_scale_factor"] == 6
    assert any("model_flow_coarse_scale_factor=6" in n for n in notes)

    for bad in (0, -2, 8.5, True):
        with pytest.raises(ValueError):
            tolerate_config({**defaults, "model_flow_coarse_scale_factor": bad}, defaults=defaults)


def test_flow_lattice_validation_short_windows_and_legacy_cpu_checkpoint():
    base = Config().as_dict()

    # Documented 100-slice window, 160-voxel margins, fine spacing 20 -> hr_z = 21.
    short_100 = {
        **base,
        "model_flow_field_type": "cartesian",
        "model_flow_bounds_z_margin": 160,
        "model_flow_voxel_resolution": 20,
    }
    # Factor 32 -> lr_z = 0: always refused.
    with pytest.raises(ValueError, match="zero-sized axis"):
        validate_flow_lattice_config(
            {**short_100, "model_flow_coarse_scale_factor": 32},
            z_begin=0,
            z_end=100,
        )
    # Factor 12 -> lr_z = 1: accepted when upsampled path is available, refused under FIT_SPIRAL_DIRECT_LR=1.
    validate_flow_lattice_config(
        {**short_100, "model_flow_coarse_scale_factor": 12},
        z_begin=0,
        z_end=100,
        require_direct_lr=False,
    )
    with pytest.raises(ValueError, match="FIT_SPIRAL_DIRECT_LR=1"):
        validate_flow_lattice_config(
            {**short_100, "model_flow_coarse_scale_factor": 12},
            z_begin=0,
            z_end=100,
            require_direct_lr=True,
        )

    # Working main checkpoint geometry: 64-slice CPU fit, 64-voxel margins, fine 20, factor 6 -> hr_z=9, lr_z=1.
    legacy_64 = {
        **base,
        "model_flow_field_type": "cartesian",
        "model_flow_bounds_z_margin": 64,
        "model_flow_voxel_resolution": 20,
        "model_flow_coarse_scale_factor": 6,
    }
    validate_flow_lattice_config(legacy_64, z_begin=0, z_end=64, require_direct_lr=False)

    # A one-cell fine axis has no second tap for the eager backward pass.
    with pytest.raises(ValueError, match="fine lattice"):
        validate_flow_lattice_config(
            {**base, "model_flow_bounds_z_margin": 0, "model_flow_voxel_resolution": 64,
             "model_flow_coarse_scale_factor": 1},
            z_begin=0,
            z_end=100,
        )


def test_merge_session_config_rejects_invalid_coarse_factor_before_build():
    for bad in (0, -3, 8.5, True):
        run = SpiralRunConfig(z_begin=0, z_end=100, config={"model_flow_coarse_scale_factor": bad})
        with pytest.raises(ValueError):
            merge_session_config("", run, warn=lambda _: None)

    zero_coarse = SpiralRunConfig(
        z_begin=0,
        z_end=100,
        config={
            "model_flow_field_type": "cartesian",
            "model_flow_bounds_z_margin": 160,
            "model_flow_voxel_resolution": 20,
            "model_flow_coarse_scale_factor": 32,
        },
    )
    with pytest.raises(ValueError, match="zero-sized axis"):
        merge_session_config("", zero_coarse, warn=lambda _: None)


def test_flow_field_constructors_and_cpu_single_cell_coarse_forward_backward():
    for cls in (CartesianFlowField, CylindricalFlowField, BSplineFlowField, BSplineCylindricalFlowField):
        with pytest.raises(ValueError):
            cls((24, 32, 32), spatial_scale_factor=0)
        with pytest.raises(ValueError):
            cls((24, 32, 32), spatial_scale_factor=8.5)
        with pytest.raises(ValueError):
            cls((24, 32, 32), spatial_scale_factor=True)

    # Zero coarse z cell on CartesianFlowField is refused before sampling/integration.
    zero_field = CartesianFlowField((21, 32, 32), spatial_scale_factor=32)
    with pytest.raises(ValueError, match="zero-sized axis"):
        zero_field.get_integrator()
    with pytest.raises(ValueError, match="zero-sized axis"):
        zero_field.get_sampler()

    # Single-cell coarse z axis works finitely forward & backward on CPU (64-slice main & 100-slice factor=12).
    for fine_shape, factor in (((9, 16, 16), 6), ((21, 16, 16), 12)):
        field = CartesianFlowField(fine_shape, spatial_scale_factor=factor, direct_lr=True)
        assert field.flows[0].shape[2] == 1
        with torch.no_grad():
            torch.manual_seed(0)
            field.flows[0].normal_(0.0, 0.05)
            field.flows[1].normal_(0.0, 0.05)
        pts = torch.rand(64, 3, requires_grad=True)
        integrate = field.get_integrator()
        out = integrate(pts, 1.0 / 3, 3, reverse=False)
        loss = (out ** 2).sum()
        loss.backward()
        field.apply_accumulated_field_grad()
        assert torch.isfinite(out).all()
        assert torch.isfinite(pts.grad).all()
        assert field.flows[0].grad is not None and torch.isfinite(field.flows[0].grad).all()
        assert field.flows[1].grad is not None and torch.isfinite(field.flows[1].grad).all()
        # Gradient smoothing also works on the 1-cell coarse axis.
        field.smooth_grad_(sigma_hr_cells=2.0)
        assert torch.isfinite(field.flows[0].grad).all()


def test_direct_triton_guard_rejects_one_cell_axis():
    lo = torch.zeros(1, 3, 1, 4, 4)
    hi = torch.zeros(1, 3, 9, 16, 16)
    pts = torch.rand(8, 3)
    assert not flow_triton.rk4_direct_shape_supported(lo, hi)
    with pytest.raises(ValueError, match="at least 2 cells"):
        flow_triton.rk4_direct_integrate(pts, lo, hi, 1.0, 1.0, None, None, 0.5, 2)
    with pytest.raises(ValueError, match="at least 2 cells"):
        flow_triton.rk4_integrate(pts, lo, lo, 1.0, None, 0.5, 2)


def test_cartesian_one_cell_coarse_cuda_falls_back_cleanly(monkeypatch):
    if not torch.cuda.is_available() or not flow_triton._HAS_TRITON:
        pytest.skip("CUDA + Triton required")

    monkeypatch.delenv("FIT_SPIRAL_DIRECT_LR", raising=False)
    for fine_shape, factor in (((9, 16, 16), 6), ((21, 16, 16), 12)):
        field_auto = CartesianFlowField(fine_shape, spatial_scale_factor=factor, direct_lr=True).cuda()
        field_up = CartesianFlowField(fine_shape, spatial_scale_factor=factor, direct_lr=False).cuda()
        with torch.no_grad():
            torch.manual_seed(7)
            field_auto.flows[0].normal_(0.0, 0.05)
            field_auto.flows[1].normal_(0.0, 0.05)
            field_up.flows[0].copy_(field_auto.flows[0])
            field_up.flows[1].copy_(field_auto.flows[1])

        pts_auto = torch.rand(128, 3, device="cuda", requires_grad=True)
        pts_up = pts_auto.detach().clone().requires_grad_(True)

        out_auto = field_auto.get_integrator()(pts_auto, 1.0 / 3, 3, reverse=False)
        out_up = field_up.get_integrator()(pts_up, 1.0 / 3, 3, reverse=False)
        (out_auto ** 2).sum().backward()
        (out_up ** 2).sum().backward()
        field_auto.apply_accumulated_field_grad()
        field_up.apply_accumulated_field_grad()

        assert torch.isfinite(out_auto).all()
        assert torch.allclose(out_auto, out_up, atol=1e-6, rtol=1e-5)
        assert torch.allclose(pts_auto.grad, pts_up.grad, atol=1e-5, rtol=1e-4)
        assert torch.allclose(field_auto.flows[0].grad, field_up.flows[0].grad, atol=1e-5, rtol=1e-4)
        assert torch.allclose(field_auto.flows[1].grad, field_up.flows[1].grad, atol=1e-5, rtol=1e-4)

        # Explicit FIT_SPIRAL_DIRECT_LR=1 refuses the 1-cell coarse axis loudly.
        monkeypatch.setenv("FIT_SPIRAL_DIRECT_LR", "1")
        with pytest.raises(RuntimeError, match="FIT_SPIRAL_DIRECT_LR=1"):
            field_auto.get_integrator()
        monkeypatch.delenv("FIT_SPIRAL_DIRECT_LR", raising=False)


def test_headless_cli_refuses_fractional_zero_and_zero_cell_coarse_factor(tmp_path):
    from test_input_manifest import write_manifest

    manifest = write_manifest(tmp_path / "inputs")
    resume = {"FIT_SPIRAL_RESUME_PATH": str(tmp_path / "run.ckpt")}
    for overrides, extra_env in (
        ({"model_flow_coarse_scale_factor": 8.5}, {}),
        ({"model_flow_coarse_scale_factor": 8.5}, resume),
        ({"model_flow_coarse_scale_factor": 0}, {}),
        ({
            "z_begin": 0,
            "z_end": 100,
            "model_flow_field_type": "cartesian",
            "model_flow_bounds_z_margin": 160,
            "model_flow_voxel_resolution": 20,
            "model_flow_coarse_scale_factor": 32,
        }, {}),
    ):
        result = subprocess.run(
            [
                sys.executable,
                str(SPIRAL_DIR / "fit_spiral.py"),
                "--inputs",
                str(manifest),
                "--object-store",
                str(tmp_path / "absent.vcobj"),
                "--cache",
                str(tmp_path / "cache"),
            ],
            capture_output=True,
            text=True,
            cwd=tmp_path,
            timeout=120,
            env={
                **os.environ,
                "WANDB_MODE": "disabled",
                "FIT_SPIRAL_CONFIG_OVERRIDES": json.dumps(overrides),
                **extra_env,
            },
        )
        assert result.returncode != 0
        assert "Invalid spiral configuration" in result.stderr
        assert "model_flow_coarse_scale_factor" in result.stderr


def test_service_model_rebuild_refuses_invalid_coarse_factor_without_dropping_live_model(
    store_path, tmp_path, cpu, device_stubs
):
    pytest.importorskip("vc_object_store")
    import dataclasses
    import spiral_service
    from cpu_service import request, service_state, settle
    from service_project import with_project

    binding = spiral_service.bind_object_store(store_path, "svc")
    state = service_state(binding, tmp_path)
    try:
        state.initialize(with_project(request()))
        initial = settle(state)
        assert initial["state"] == "Idle", initial.get("error")
        live_session = state.session
        live_context = live_session._context
        initial_revision = state.session_revision

        for bad_overrides in (
            {"model_flow_coarse_scale_factor": 0},
            {"model_flow_coarse_scale_factor": 8.5},
            {"model_flow_coarse_scale_factor": True},
            {
                "model_flow_field_type": "cartesian",
                "model_flow_bounds_z_margin": 64,
                "model_flow_voxel_resolution": 20,
                "model_flow_coarse_scale_factor": 32,
            },
        ):
            with pytest.raises(spiral_service.ApiError) as exc_info:
                state.rebuild(with_project(request(**bad_overrides)))
            assert exc_info.value.status == 400
            status = state.status()
            assert status["state"] == "Idle"
            assert state.session is live_session
            assert state.session._context is live_context
            assert state.session_revision == initial_revision

        # Direct runtime model-rebuild refusal also keeps the resident session Idle
        # and rolls back before rebuild_model_state() can release the live model.
        bad_run = dataclasses.replace(
            live_session.run_config,
            config={**live_session.run_config.config, "model_flow_coarse_scale_factor": 0},
        )
        with pytest.raises(RuntimeError, match="model_flow_coarse_scale_factor"):
            live_session.rebuild_model(live_session.paths, bad_run)
        assert live_session.status()["state"] == "Idle"
        assert live_session._context is live_context

        # A valid model-stage rebuild still succeeds in place on the same session.
        response = state.rebuild(with_project(request(model_flow_coarse_scale_factor=8)))
        assert (response["stage"], response["inputs"]) == ("model", "keep")
        rebuilt = settle(state)
        assert rebuilt["state"] == "Idle", rebuilt.get("error")
        assert state.session is live_session
        assert state.session._context is live_context
        assert live_context.config["model_flow_coarse_scale_factor"] == 8
    finally:
        state.close()


def test_service_validates_checkpoint_lattice_on_its_model_domain(
    store_path, tmp_path, cpu, device_stubs
):
    pytest.importorskip("vc_object_store")
    import spiral_service
    from cpu_service import request, service_state, settle
    from service_project import with_project

    geometry = dict(model_flow_bounds_z_margin=32, model_flow_voxel_resolution=20)
    state = service_state(spiral_service.bind_object_store(store_path, "svc"), tmp_path)
    try:
        state.initialize(with_project(request(**geometry)))
        assert settle(state)["state"] == "Idle"
        # Saved from the window [0, 32) of a model over [0, 64): six fine z
        # cells on the model domain, four on the window.
        cfg = {**Config().as_dict(), **request(**geometry)["run"]["config"],
               "z_begin": 0, "z_end": 32}
        checkpoint = tmp_path / "output" / "narrow.ckpt"
        torch.save({"cfg": cfg, "z_begin": 0, "z_end": 64}, checkpoint)
        resume = with_project(request(**geometry))
        resume["run"].update(z_begin=0, z_end=32)
        resume["paths"] = {"checkpoint": str(checkpoint)}
        state._prepare_session_request(resume)
    finally:
        state.close()


def test_legacy_main_64_slice_single_cell_coarse_checkpoint_loads_cleanly():
    from checkpoint_migrations import tolerate_checkpoint_config
    from transforms import SpiralAndTransform

    defaults = Config().as_dict()
    legacy_cfg = {
        **defaults,
        "z_begin": 0,
        "z_end": 64,
        "model_flow_field_type": "cartesian",
        "model_flow_bounds_z_margin": 64,
        "model_flow_bounds_radius": 320,
        "model_flow_voxel_resolution": 20,
        "model_num_flow_stages": 1,
    }
    legacy_cfg.pop("model_flow_coarse_scale_factor")
    checkpoint = {"cfg": legacy_cfg, "z_begin": 0, "z_end": 64}
    migrated, notes = tolerate_checkpoint_config(checkpoint)
    assert migrated["cfg"]["model_flow_coarse_scale_factor"] == 6
    assert any("model_flow_coarse_scale_factor=6" in n for n in notes)

    validate_flow_lattice_config(
        migrated["cfg"], z_begin=0, z_end=64, require_direct_lr=False
    )
    umbilicus = torch.stack(
        [torch.arange(64, dtype=torch.float32), torch.zeros(64), torch.zeros(64)], dim=-1
    )
    min_c = torch.tensor([-64, -320, -320], dtype=torch.int64)
    max_c = torch.tensor([128, 320, 320], dtype=torch.int64)
    model = SpiralAndTransform(
        flow_integration_steps=2,
        flow_integration_solver="rk4",
        umbilicus_zyx=umbilicus,
        flow_min_corner_zyx=min_c,
        flow_max_corner_zyx=max_c,
        config=migrated["cfg"],
        spiral_outward_sense="CW",
    )
    assert tuple(model.flow_field.flows[0].shape[2:]) == (1, 5, 5)
    assert tuple(model.flow_field.flows[1].shape[2:]) == (9, 32, 32)
    pts = torch.rand(32, 3, requires_grad=True)
    out = model.flow_field.get_integrator()(pts, 0.5, 2, reverse=False)
    (out ** 2).sum().backward()
    model.flow_field.apply_accumulated_field_grad()
    assert torch.isfinite(out).all()
    assert torch.isfinite(pts.grad).all()
    assert torch.isfinite(model.flow_field.flows[0].grad).all()
