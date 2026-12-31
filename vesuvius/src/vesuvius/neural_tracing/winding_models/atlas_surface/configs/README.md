# Atlas Surface v14 Training & Inference

Run from the Vesuvius Python environment with the matching DINOvol source on
`PYTHONPATH`. Update `out`, `index_path`, `cache_dir`, and manifest paths for
your training host.

## Active Configs

- **`atlas_joint_192_v14_phasor.json`** — Full `192³` decoder + `PooledPhasorHead (16³)` on human-certified windows.
- **`atlas_joint_192_v14_pseudo.json`** — Full `192³` v14 model with densified human windows + balanced pseudo-sheet cubes (`pseudo_prob=0.20`).
- **`atlas_joint_192_v14_slim.json`** — Slim high-throughput v14 architecture: `plane_axial_g3_369_pkv2` ViT attention + `decoder_96_only=true` (3D pixel-shuffle `band`, `Q @ 96³`, `PooledPhasorHead @ 96³`) + `freeze_down_projection=true`.

## Training (DDP)

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export NUMPY_MADVISE_HUGEPAGE=0
export PYTHONPATH="$PWD/src:$DINOVOL_ROOT"
d=src/vesuvius/neural_tracing/winding_models/atlas_surface

python -u -m torch.distributed.run --nproc_per_node=3 --master_port=29595 \
  -m vesuvius.neural_tracing.winding_models.atlas_surface.train \
  --config "$d/configs/atlas_joint_192_v14_slim.json"
```

Pass `--resume /path/to/run/last.pt` to resume an interrupted run.

## Full-Volume Tiled Inference

```bash
python -u -m vesuvius.neural_tracing.winding_models.atlas_surface.infer_volume \
  --ckpt /path/to/ckpt.pt \
  --volume /path/to/volume.zarr \
  --out /path/to/output_dir \
  --gpus 0,1,2
```

By default `infer_volume` writes:
- `fields.zarr/band` (`uint8` @ native resolution)
- `fields.zarr/Q` (`5 × int8` @ half resolution)
- `fields.zarr/phase` (`float32` @ half resolution, globally Z₂ + offset synchronized)
- `tifxyz/` per-tile extracted sheet surfaces

`--scan-scales 0.85,0.75` reads every tile again with the scan resized to each factor and keeps the middle value of the
phase per voxel. The window stays at 192 voxels and sees 226 and 256 voxels of the scan. Each scale costs one more
pass over the volume, `band` and `Q` do not change. Where two sheets lie less than about 12 voxels apart the smaller
scales can merge them, so try it on one box first when a scroll is wound tightly. It also writes `fields.zarr/spread`
(`uint8` @ half resolution): how far the readings lie apart at a voxel, 255 is one sheet or more. Where it is high the
phase is wrong more often.

## Legacy Inference Models

Inference-only support for published Hugging Face checkpoints
(`scrollprize/winding_surface_model` and `scrollprize/winding_model_9um`) lives
under `vesuvius.neural_tracing.winding_models.legacy` (see `../legacy/README.md`).
