"""refine_spiral_checkpoint moves a fit whose windings are off by a smooth, known distance onto
patches of the true sheets, and changes nothing else in the checkpoint."""
import itertools
import json

import numpy as np
import pytest
import torch

import refine_spiral_checkpoint as rsc
from tifxyz import Patch, load_tifxyz, save_tifxyz
from transforms import SpiralAndTransform

DR = 30.0
CENTRE = 300.0
Z_BEGIN, Z_END = 0, 120
CONFIG = {
    "model_num_flow_integration_steps": 2,
    "model_flow_integration_solver": "rk4",
    "model_num_flow_stages": 1,
    "model_flow_bounds_z_margin": 40,
    "model_flow_bounds_radius": 288,
    "model_flow_voxel_resolution": 16,
    "model_flow_field_type": "cartesian",
    "model_gap_expander_logit_resolution": 16,
    "model_gap_expander_num_windings": 9,
    "model_gap_expander_lr_scale": 0.3,
    "model_linear_z_resolution": 40,
    "model_initial_dr_per_winding": DR,
    "output_first_winding": 2,
    "output_step_size": 10,
    "shell_outer_winding_idx": 6,
}


def sheet_offset(angle):
    """How far, in windings, the true sheets lie outside the windings of the fit."""
    return 0.35 * np.sin(angle)


def write_patches(root, turns, extra_offset=0.0):
    """Patches of 30 degrees and 30 slices on the true sheets, starting at ``turns``."""
    for first_turn, first_z in itertools.product(turns, (5.0, 45.0, 85.0)):
        turn, z = np.meshgrid(np.linspace(first_turn, first_turn + 1 / 12, 13),
                              np.linspace(first_z, first_z + 30.0, 7))
        angle = 2 * np.pi * turn
        radius = (turn + sheet_offset(angle) + extra_offset) * DR
        zyxs = np.stack([z, CENTRE + np.sin(angle) * radius, CENTRE + np.cos(angle) * radius], -1)
        save_tifxyz(zyxs, str(root), f"{first_turn:.3f}_{first_z:.0f}", 5, 9.6, "test")


@pytest.fixture()
def fit(tmp_path):
    margin, radius = CONFIG["model_flow_bounds_z_margin"], CONFIG["model_flow_bounds_radius"]
    z = torch.arange(Z_BEGIN, Z_END, dtype=torch.float32)
    model = SpiralAndTransform(
        CONFIG["model_num_flow_integration_steps"], CONFIG["model_flow_integration_solver"],
        torch.tensor([Z_BEGIN - margin, -radius, -radius]),
        torch.tensor([Z_END + margin, radius, radius]),
        torch.stack([z, torch.full_like(z, CENTRE), torch.full_like(z, CENTRE)], -1), CONFIG)
    torch.save({"spiral_and_transform": model.state_dict(), "cfg": CONFIG, "z_begin": Z_BEGIN,
                "z_end": Z_END, "spiral_outward_sense": "CW", "model_state_sha256": "old",
                "z_direction_is_top_to_bottom": True}, tmp_path / "checkpoint_fitted.ckpt")
    (tmp_path / "umbilicus.json").write_text(json.dumps({"control_points": [
        {"z": z, "y": CENTRE, "x": CENTRE} for z in (Z_BEGIN, Z_END)]}))
    write_patches(tmp_path / "patches", np.arange(2, 7, 1 / 6))
    write_patches(tmp_path / "patches", (3.2, 5.2), extra_offset=0.5)  # wrong: between two sheets
    write_patches(tmp_path / "held_out", np.arange(2 + 1 / 12, 7, 1 / 6))
    crumb = np.where(np.eye(4)[..., None] > 0, 60.0, -1.0) * np.ones(3)  # no whole grid cell
    save_tifxyz(crumb, str(tmp_path / "patches"), "crumb", 5, 9.6, "test")
    return tmp_path


def test_moves_the_windings_onto_the_sheets(fit):
    out = fit / "refined"
    assert rsc.main([str(fit / "checkpoint_fitted.ckpt"), str(fit / "patches"), str(out),
                     "--held-out", str(fit / "held_out")]) == 0

    report = json.loads((out / "report.json").read_text())
    assert report["patches"]["count"] == len(list((fit / "patches").iterdir())) - 1  # the crumb
    assert report["held_out"]["satisfied_area_before"] < 0.6
    assert report["held_out"]["satisfied_area_after"] > 0.95

    # The exported windings now lie near the true sheets. Only a quarter of the offset is left,
    # which the script holds back, and a little more beside the wrong patches.
    points = load_tifxyz(str(out / "windings" / "spiral-checkpoint.tifxyz")).valid_zyxs.numpy()
    y, x = (points[:, 1:] - CENTRE).T
    angle = np.arctan2(y, x) % (2 * np.pi)
    winding = np.hypot(y, x) / DR - angle / (2 * np.pi) - sheet_offset(angle)
    off = np.abs(winding - np.rint(winding))
    assert np.median(off) < 0.1 and off.max() < 0.3

    old, new = (torch.load(path, weights_only=False) for path in (
        fit / "checkpoint_fitted.ckpt", out / "checkpoint_refined.ckpt"))
    changed = {key for key, value in new["spiral_and_transform"].items()
               if not torch.equal(value, old["spiral_and_transform"][key])}
    assert changed == {"gap_expander_params.logits"}
    assert len(new["model_state_sha256"]) == 64


def test_writes_nothing_if_windings_would_close(fit, monkeypatch):
    monkeypatch.setattr(rsc, "MAX_CLOSED_GAPS", -1.0)
    with pytest.raises(RuntimeError, match="do not belong together"):
        rsc.main([str(fit / "checkpoint_fitted.ckpt"), str(fit / "patches"),
                  str(fit / "refined")])
    assert not (fit / "refined").exists()


def test_long_patches_are_cut_into_tiles():
    zyxs = torch.stack(torch.meshgrid(
        torch.arange(10.0), torch.arange(250.0), indexing="ij"), -1)
    zyxs = torch.cat([zyxs, torch.zeros(10, 250, 1)], -1)
    patch = Patch(zyxs, torch.tensor([0.1, 0.1]), None, None)
    points, tile_ids = rsc._sample_tiles([patch], 0, 10)
    assert np.bincount(tile_ids).tolist() == [rsc.POINTS_PER_TILE] * 3
    assert points[tile_ids == 1][:, 1].min() > points[tile_ids == 0][:, 1].max()
