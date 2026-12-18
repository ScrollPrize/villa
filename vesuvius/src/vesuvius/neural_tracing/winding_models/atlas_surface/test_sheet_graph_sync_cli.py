"""The sheet_graph_sync command line reads the phase tiles that infer_volume leaves behind."""
from __future__ import annotations

import json
import sys

from vesuvius.neural_tracing.winding_models.atlas_surface import infer_volume as IV
from vesuvius.neural_tracing.winding_models.atlas_surface import sheet_graph_sync as SGS


def test_cli_finds_tiles_kept_by_infer_volume_keep_scratch(tmp_path, monkeypatch):
    """infer_volume --keep-scratch keeps tiles in scratch/phase_tiles; --infer-dir must find them."""
    infer_dir = tmp_path / "run"
    tiles = infer_dir / "scratch" / "phase_tiles"
    tiles.mkdir(parents=True)
    (tiles / "t0000000.bin").write_bytes(b"\0")
    (infer_dir / "summary.json").write_text(
        json.dumps({"vol_shape": [64, 64, 64], "tile_side": 32, "tile_overlap": 8,
                    "tile_stride": 24, "volume": "unused.zarr", "volume_scale": 0})
    )
    (infer_dir / "phase_sync.json").write_text(json.dumps({}))

    monkeypatch.setattr(IV, "_probe_coarse_foreground_mask", lambda *a, **k: None)
    monkeypatch.setattr(IV, "build_tile_specs", lambda *a, **k: [])
    seen = {}

    def fake_reconstruct(specs, sync, phase_tile_dir, q_path, phase_path, **kw):
        # same check the real function makes before it reads any tile
        if not any(phase_tile_dir.glob("t*.bin")):
            raise RuntimeError(f"No active phase tiles found in {phase_tile_dir}")
        seen["dir"] = phase_tile_dir
        return {}

    monkeypatch.setattr(SGS, "reconstruct_sheet_graph_phase_zarr", fake_reconstruct)
    monkeypatch.setattr(sys, "argv", ["sheet_graph_sync", "--infer-dir", str(infer_dir)])
    SGS.main()
    assert seen["dir"] == tiles
    assert (infer_dir / "sheet_graph_sync_stats.json").exists()

    # phase_tiles_saved/, when present, still wins
    saved = infer_dir / "phase_tiles_saved"
    saved.mkdir()
    (saved / "t0000000.bin").write_bytes(b"\0")
    SGS.main()
    assert seen["dir"] == saved
