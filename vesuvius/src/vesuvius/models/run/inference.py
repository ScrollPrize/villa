import torch
import numpy as np
import os
import errno
try:
    import fcntl  # POSIX-only; used to serialize model-cache downloads
except ImportError:  # pragma: no cover - Windows has no fcntl
    fcntl = None
    import msvcrt
import hashlib
import multiprocessing
import subprocess
import threading
import psutil
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
# fork causes issues on windows , force to spawn
multiprocessing.set_start_method('spawn', force=True)
from tqdm.auto import tqdm
from torch.utils.data import DataLoader
from vesuvius.utils.models.load_nnunet_model import load_model_for_inference
from vesuvius.models.utilities.compilation import has_triton
from vesuvius.models.utilities.get_accelerator import get_accelerator
from vesuvius.models.utilities.mps_conv3d import speed_up_3d_convs_on_mps
from vesuvius.data.vc_dataset import VCDataset
from vc_reader.reader import ObjectStore, ZarrWriter, open_zarr
from pathlib import Path
from vesuvius.models.build.build_network_from_config import (
    NetworkFromConfig,
    skip_pretrained_backbone_loading,
)
from vesuvius.models.run.external_models.load_resnet import try_load_external_resnet34_model
from vesuvius.models.run.tta import infer_with_tta
from vesuvius.models.run.patch_writer import BoundedPatchWriter
from vesuvius.models.run.blending import InMemoryBlender, part_z_range, patches_in_z_range
from vesuvius.utils.k8s import get_tqdm_kwargs
from vesuvius.utils.cli import HyphenUnderscoreParser


def _tuple_if_sequence(value):
    if isinstance(value, (list, tuple)):
        return tuple(value)
    return value


def _normalize_train_py_model_config(checkpoint_data):
    """Return a modern model_config for current and legacy train.py checkpoints."""
    model_config = checkpoint_data.get('model_config')
    if model_config:
        return dict(model_config)

    legacy_config = checkpoint_data.get('config')
    if not isinstance(legacy_config, dict):
        return {}

    model_config = dict(legacy_config.get('model_config') or {})

    if 'patch_size' in legacy_config:
        patch_size = _tuple_if_sequence(legacy_config['patch_size'])
        model_config.setdefault('patch_size', patch_size)
        model_config.setdefault('train_patch_size', patch_size)

    if 'batch_size' in legacy_config:
        model_config.setdefault('batch_size', legacy_config['batch_size'])
        model_config.setdefault('train_batch_size', legacy_config['batch_size'])

    if 'in_channels' in legacy_config:
        model_config.setdefault('in_channels', legacy_config['in_channels'])

    targets = legacy_config.get('targets')
    if targets:
        model_config.setdefault('targets', targets)

    model_name = (
        legacy_config.get('wandb_run_name')
        or legacy_config.get('model_name')
        or legacy_config.get('out_dir')
    )
    if model_name:
        model_config.setdefault('model_name', str(model_name))

    if 'enable_deep_supervision' in legacy_config:
        model_config.setdefault('enable_deep_supervision', legacy_config['enable_deep_supervision'])
    else:
        model_config.setdefault('enable_deep_supervision', False)

    if 'autoconfigure' in legacy_config:
        model_config.setdefault('autoconfigure', bool(legacy_config['autoconfigure']))

    if 'freeze_encoder' in legacy_config:
        model_config.setdefault('freeze_encoder', bool(legacy_config['freeze_encoder']))

    return model_config


def _legacy_checkpoint_uses_ema_for_inference(checkpoint_data):
    legacy_config = checkpoint_data.get('config')
    if not isinstance(legacy_config, dict):
        return False
    ema_config = legacy_config.get('ema')
    if not isinstance(ema_config, dict):
        return False
    return bool(ema_config.get('validate', False)) and isinstance(checkpoint_data.get('ema_model'), dict)


def _select_train_py_state_dict(checkpoint_data):
    if _legacy_checkpoint_uses_ema_for_inference(checkpoint_data):
        return checkpoint_data['ema_model'], 'ema_model'
    return checkpoint_data.get('model', checkpoint_data), 'model'


_LEGACY_NORMALIZATION_STRING_ALIASES = {
    'mad': 'robust_mad',
    'min_max': 'minmax',
    'percentile_min_max': 'percentile_minmax',
    'clipped_minmax': 'percentile_minmax',
    'clipped_min_max': 'percentile_minmax',
    'robust_percentile': 'robust_percentile_span',
    'percentile_span': 'robust_percentile_span',
    'identity': 'none',
}


from collections.abc import Mapping

_INK_CHECKPOINT_MODES = frozenset({'flat', 'full_3d', 'full_3d_single_wrap'})


def _resolve_inferer_amp_dtype(requested: str | None, checkpoint_data=None) -> tuple[bool, torch.dtype | None]:
    mode = 'auto' if requested is None else str(requested).strip().lower()
    if mode in ('none', 'no', 'off', 'false', 'fp32', 'float32'):
        return False, None
    if mode in ('default', 'fp16', 'float16', 'half'):
        return True, torch.float16
    if mode in ('bf16', 'bfloat16'):
        return True, torch.bfloat16
    if mode != 'auto':
        raise ValueError(
            f"Invalid amp_dtype {requested!r}. Must be one of: auto, default, fp16, bf16, none."
        )
    if isinstance(checkpoint_data, dict):
        cfg = checkpoint_data.get('config')
        if isinstance(cfg, dict) and cfg.get('mixed_precision') is not None:
            mp = str(cfg['mixed_precision']).strip().lower()
            if mp in ('bf16', 'bfloat16'):
                return True, torch.bfloat16
            if mp in ('fp16', 'float16', 'half'):
                return True, torch.float16
            if mp in ('no', 'none', 'off', 'false', 'disabled'):
                return False, None
    return True, torch.float16


def _checkpoint_normalization_scheme(checkpoint_data):
    if 'normalization_scheme' in checkpoint_data:
        return checkpoint_data['normalization_scheme']
    legacy_config = checkpoint_data.get('config')
    if not isinstance(legacy_config, dict):
        return None
    if 'image_normalization' in legacy_config and legacy_config['image_normalization'] is not None:
        image_normalization = legacy_config['image_normalization']
        if isinstance(image_normalization, str):
            norm_str = image_normalization.strip().lower()
            return _LEGACY_NORMALIZATION_STRING_ALIASES.get(norm_str, norm_str)
        if isinstance(image_normalization, Mapping):
            raw_mode = str(image_normalization.get('mode', 'robust_mad')).strip().lower()
            mode = _LEGACY_NORMALIZATION_STRING_ALIASES.get(raw_mode, raw_mode)
            if mode == 'robust':
                mode = 'robust_mad'
            lower = float(image_normalization.get('percentile_lower', 1.0))
            upper = float(image_normalization.get('percentile_upper', 99.0))
            if mode in ('none', 'minmax'):
                return mode
            if (
                mode in ('robust_mad', 'percentile_minmax', 'robust_percentile_span')
                and lower == 1.0
                and upper == 99.0
            ):
                return mode
            return dict(image_normalization)
        return image_normalization
    if (
        str(legacy_config.get('mode', '')).strip().lower() in _INK_CHECKPOINT_MODES
        and 'model_type' in legacy_config
        and 'targets' in legacy_config
    ):
        return 'robust_mad'
    return None


_NNUNET_NORMALIZATION_MAP = {
    'CTNormalization': 'ct',
    'ZScoreNormalization': 'instance_zscore',
    'NoNormalization': 'none',
    'RescaleTo01Normalization': 'instance_minmax',
}


def _nnunet_normalization_from_model_info(model_info):
    """Return the normalization declared by an nnU-Net model's plans.

    ``load_model_for_inference`` already returns the nnU-Net configuration and
    plans managers.  Keep their native metadata authoritative rather than
    silently falling back to the CLI's per-patch z-score default.

    VCDataset currently accepts one normalization contract for the entire
    input, so reject multi-channel plans instead of applying one channel's
    fingerprint to another.
    """
    configuration_manager = model_info.get('configuration_manager')
    plans_manager = model_info.get('plans_manager')
    if configuration_manager is None or plans_manager is None:
        return None, None

    schemes = getattr(configuration_manager, 'normalization_schemes', None)
    if schemes is None:
        return None, None
    if isinstance(schemes, str):
        schemes = [schemes]
    else:
        schemes = list(schemes)
    if len(schemes) != 1:
        raise ValueError(
            'vesuvius.predict cannot reproduce nnU-Net normalization for '
            f'{len(schemes)} input channels; expected exactly one scheme')

    native_scheme = schemes[0]
    if not isinstance(native_scheme, str):
        native_scheme = getattr(native_scheme, '__name__', str(native_scheme))
    native_scheme = native_scheme.rsplit('.', 1)[-1]
    try:
        scheme = _NNUNET_NORMALIZATION_MAP[native_scheme]
    except KeyError as exc:
        raise ValueError(
            'Unsupported nnU-Net normalization scheme in plans.json: '
            f'{native_scheme!r}') from exc

    use_mask = getattr(configuration_manager, 'use_mask_for_norm', None)
    if isinstance(use_mask, (list, tuple)):
        use_mask = use_mask[0] if use_mask else None
    if scheme == 'instance_zscore' and bool(use_mask):
        raise ValueError(
            'nnU-Net plans require masked Z-score normalization, which '
            'vesuvius.predict cannot reproduce without the preprocessing mask')

    intensity_properties = None
    if scheme == 'ct':
        per_channel = getattr(
            plans_manager, 'foreground_intensity_properties_per_channel', None)
        if not isinstance(per_channel, dict):
            raise ValueError(
                'nnU-Net CTNormalization requires '
                'foreground_intensity_properties_per_channel in plans.json')
        intensity_properties = per_channel.get('0', per_channel.get(0))
        required = {
            'mean', 'std', 'percentile_00_5', 'percentile_99_5',
        }
        if not isinstance(intensity_properties, dict):
            raise ValueError(
                'nnU-Net CTNormalization requires intensity properties for '
                'input channel 0')
        missing = sorted(required.difference(intensity_properties))
        if missing:
            raise ValueError(
                'nnU-Net CTNormalization channel-0 intensity properties are '
                f'missing: {", ".join(missing)}')
        intensity_properties = dict(intensity_properties)

    return scheme, intensity_properties


def _select_evenly_spaced_middle_indices(candidate_indices, limit):
    """Select a deterministic, small representative subset of patch indices."""
    candidates = list(candidate_indices)
    if limit >= len(candidates):
        return candidates
    if limit == 1:
        return [candidates[len(candidates) // 2]]

    positions = np.linspace(0, len(candidates) - 1, num=limit)
    selected_offsets = []
    seen = set()
    for pos in positions:
        offset = int(round(float(pos)))
        offset = min(max(offset, 0), len(candidates) - 1)
        if offset not in seen:
            selected_offsets.append(offset)
            seen.add(offset)

    offset = 0
    while len(selected_offsets) < limit and offset < len(candidates):
        if offset not in seen:
            selected_offsets.append(offset)
            seen.add(offset)
        offset += 1

    selected_offsets.sort()
    return [candidates[offset] for offset in selected_offsets]


class _InferenceDeepSupervisionWrapper(torch.nn.Module):
    """Collapse multi-scale train-time outputs to highest-resolution inference outputs."""

    def __init__(self, network: torch.nn.Module):
        super().__init__()
        self.network = network
        self.final_config = getattr(network, "final_config", None)

    def _collapse(self, output):
        if isinstance(output, dict):
            return {key: self._collapse(value) for key, value in output.items()}
        if isinstance(output, (list, tuple)):
            if not output:
                return output
            return self._collapse(output[0])
        return output

    def forward(self, *args, **kwargs):
        return self._collapse(self.network(*args, **kwargs))


DEFAULT_MODEL_CACHE_DIR = os.environ.get('VESUVIUS_MODEL_CACHE_DIR', '/tmp/vesuvius-models')


def _lock_file_exclusive(fh):
    """Take an exclusive advisory lock on an open file, on POSIX or Windows.

    Released when the handle closes, matching the previous fcntl.flock usage.
    """
    if fcntl is not None:
        fcntl.flock(fh, fcntl.LOCK_EX)
    else:
        # msvcrt locks a byte range; one byte suffices for a lockfile. LK_LOCK
        # retries for ~10 s and then raises, so loop to mirror LOCK_EX's
        # blocking. Only contention is worth retrying: anything else (a bad
        # descriptor, a full disk) would spin here forever, so re-raise it.
        while True:
            try:
                msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
                return
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EDEADLK):
                    raise


def _resolve_model_path(model_path: str, cache_dir: str, verbose: bool = False) -> str:
    """Resolve a model_path, downloading from S3 to a local cache if needed.

    For s3:// URLs, runs `aws s3 sync` into `<cache_dir>/<sha256(url)>/` and
    returns the local directory path. A `.done` sentinel marks successful
    completion so re-runs reuse the cache. Concurrent downloads of the same
    model are serialized with an exclusive lock on a per-model lockfile.

    For non-S3 paths, returns the input unchanged.
    """
    if not isinstance(model_path, str) or not model_path.startswith('s3://'):
        return model_path

    os.makedirs(cache_dir, exist_ok=True)
    key = hashlib.sha256(model_path.encode('utf-8')).hexdigest()[:16]
    target = os.path.join(cache_dir, key)
    done = target + '.done'
    lock_path = target + '.lock'

    if os.path.exists(done):
        if verbose:
            print(f"Model cache hit: {model_path} -> {target}")
        return target

    with open(lock_path, 'w') as lock_fh:
        _lock_file_exclusive(lock_fh)
        # Re-check after acquiring the lock in case another process completed.
        if os.path.exists(done):
            if verbose:
                print(f"Model cache hit after lock: {model_path} -> {target}")
            return target

        print(f"Downloading model from {model_path} to {target}")
        os.makedirs(target, exist_ok=True)
        result = subprocess.run(
            ['aws', 's3', 'sync', model_path.rstrip('/') + '/', target],
            check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"aws s3 sync failed for {model_path} (exit {result.returncode})"
            )
        # Sentinel written only after a successful sync so partial downloads
        # never appear cached.
        open(done, 'w').close()
        print(f"Model cached at {target}")

    return target


class Inferer():
    # Off unless __init__ is given in_memory_blend (class-level so partially built instances work too).
    in_memory_blend = None
    blender = None

    def __init__(self,
                 model_path: str = None,
                 input_dir: str = None,
                 output_dir: str = None,
                 tta_type: str = 'mirroring', # 'mirroring' or 'rotation'
                 # tta_combinations: int = 3,
                 # tta_rotation_weights: [list, tuple] = (1, 1, 1),
                 do_tta: bool = True,
                 num_parts: int = 1,
                 part_id: int = 0,
                 overlap: float = 0.5,
                 batch_size: int = 1,
                 patch_size: [list, tuple] = None,
                 save_softmax: bool = False,
                 normalization_scheme: str = 'instance_zscore',
                 device: str = None,
                 num_dataloader_workers: int = 4,
                 writer_workers: int = None,
                 verbose: bool = False,
                 skip_empty_patches: bool = True,  # Skip empty/homogeneous patches
                 compressor_name: str = 'zstd',
                 compression_level: int = 1,
                 hf_token: str = None,
                 model_type: str = 'auto',
                 input_anon: bool = False,
                 model_cache_dir: str = DEFAULT_MODEL_CACHE_DIR,
                 max_patches: int = None,
                 bbox: [list, tuple] = None,
                 chunk_cache_mb: int = 0,
                 in_memory_blend: dict = None,
                 amp_dtype: str = 'auto',
                 ):
        print(f"Initializing Inferer with output_dir: '{output_dir}'")
        if output_dir and not output_dir.strip():
            raise ValueError("output_dir cannot be an empty string")

        self.model_path = model_path
        self.input = input_dir
        self.do_tta = do_tta
        self.tta_type = tta_type
        # self.tta_combinations = tta_combinations
        # self.tta_rotation_weights = tta_rotation_weights
        self.num_parts = num_parts
        self.part_id = part_id
        if not 0.0 <= overlap < 1.0:
            raise ValueError(f"overlap must be in [0, 1), got {overlap}")
        self.overlap = overlap
        self.batch_size = batch_size
        self.patch_size = tuple(patch_size) if patch_size is not None else None  # Can be None, will derive from model
        self.save_softmax = save_softmax
        self.verbose = verbose
        self.normalization_scheme = normalization_scheme
        # cuda, then mps, then cpu unless a device is given.
        self.device = torch.device(device) if device else get_accelerator()
        self.num_dataloader_workers = num_dataloader_workers
        self.writer_workers = writer_workers
        self.skip_empty_patches = skip_empty_patches
        self.compressor_name = compressor_name
        self.compression_level = compression_level
        self.hf_token = hf_token
        self.model_type = model_type
        self.input_anon = input_anon
        self.model_cache_dir = model_cache_dir
        self.max_patches = max_patches
        self.bbox = tuple(bbox) if bbox is not None else None
        self.chunk_cache_mb = chunk_cache_mb
        self.amp_dtype = 'auto' if amp_dtype is None else str(amp_dtype).strip().lower()
        self._autocast_enabled, self._autocast_dtype = _resolve_inferer_amp_dtype(self.amp_dtype, None)
        # When set, patches are blended in RAM and written straight to
        # in_memory_blend['output_path'] instead of to logits_part_*.zarr (see InMemoryBlender).
        self.in_memory_blend = dict(in_memory_blend) if in_memory_blend else None
        self.blender = None
        self.model_patch_size = None
        self.num_classes = None

        valid_model_types = {'auto', 'nnunet', 'train_py', 'resnet'}
        if self.model_type not in valid_model_types:
            raise ValueError(
                f"Invalid model_type '{self.model_type}'. Must be one of {sorted(valid_model_types)}."
            )
        
        # Store normalization info from model checkpoint
        self.model_normalization_scheme = None
        self.model_intensity_properties = None
        
        # Multi-task model info
        self.is_multi_task = False
        self.target_info = None  # Will store target names and channel counts

        # --- Validation ---
        if not self.input or self.model_path is None:
            raise ValueError("Input directory and model path must be provided.")
        if self.num_parts > 1:
            if self.part_id < 0 or self.part_id >= self.num_parts:
                raise ValueError(f"Invalid part_id {self.part_id} for num_parts {self.num_parts}.")
        if self.overlap < 0 or self.overlap > 1:
            raise ValueError(f"Invalid overlap value {self.overlap}. Must be between 0 and 1.")
        if self.tta_type not in ['mirroring', 'rotation']:
             raise ValueError(f"Invalid tta_type '{self.tta_type}'. Must be 'mirroring' or 'rotation'.")
        if self.max_patches is not None and self.max_patches < 1:
            raise ValueError(f"max_patches must be >= 1 when provided, got {self.max_patches}.")
        if self.chunk_cache_mb < 0:
            raise ValueError(f"chunk_cache_mb must be >= 0, got {self.chunk_cache_mb}.")
        if self.in_memory_blend is not None:
            if not self.in_memory_blend.get('output_path'):
                raise ValueError("in_memory_blend needs an 'output_path'.")
            run_id = self.in_memory_blend.get('run_id')
            if self.num_parts > 1 and (not run_id or not run_id.strip()):
                raise ValueError("Split in-memory blending requires --blend_run_id shared by all parts; "
                                 "use a fresh ID for each run.")
            wait_timeout = self.in_memory_blend.get('wait_timeout', 300)
            if not np.isfinite(wait_timeout) or wait_timeout <= 0:
                raise ValueError("blend_wait_timeout must be finite and positive.")
        # Defer patch size validation until after model loading if not explicitly provided

        # --- Output Setup ---
        self._temp_dir_obj = None
        if output_dir:
            self.output_dir = output_dir
            
            # S3 has no directories to make
            if not self.output_dir.startswith('s3://'):
                os.makedirs(self.output_dir, exist_ok=True)
        else:
            raise ValueError("Output directory must be provided.")

        # --- Placeholders ---
        self.model = None
        self.dataset = None
        self.dataloader = None
        self.output_store = None
        self.num_classes = None
        self.num_total_patches = None
        self.current_patch_write_index = 0


    def _load_model(self):
        # Download+cache S3 model paths to a local directory before loading.
        # hf:// URLs are handled by load_model_for_inference via huggingface_hub.
        self.model_path = _resolve_model_path(
            self.model_path, self.model_cache_dir, verbose=self.verbose
        )

        # check if model_path is a Hugging Face model path (starts with "hf://")
        if isinstance(self.model_path, str) and self.model_path.startswith("hf://"):
            hf_model_path = self.model_path.replace("hf://", "")
            if self.verbose:
                print(f"Loading model from Hugging Face repo: {hf_model_path}")
            model_info = load_model_for_inference(
                model_folder=None,
                hf_model_path=hf_model_path,
                hf_token=self.hf_token if hasattr(self, 'hf_token') else None,
                device_str=str(self.device),
                verbose=self.verbose
            )
            
            # Check if this is a train.py model from HuggingFace
            if isinstance(model_info, dict) and model_info.get('is_train_py', False):
                checkpoint_path = Path(model_info['checkpoint_path'])
                if self.verbose:
                    print(f"Loading train.py checkpoint from HuggingFace: {checkpoint_path}")
                model_info = self._load_train_py_model(checkpoint_path)
        else:
            model_path = Path(self.model_path)
            is_train_py_checkpoint = model_path.is_file() and model_path.suffix == '.pth'

            model_info = None
            if self.model_type == 'resnet':
                model_info = try_load_external_resnet34_model(
                    model_path=model_path,
                    device=self.device,
                    patch_size=self.patch_size,
                    verbose=self.verbose,
                )
                if model_info is not None:
                    self.model_normalization_scheme = model_info.get('normalization_scheme', 'none')
                else:
                    raise ValueError(
                        "model_type='resnet' but no compatible external model could be loaded from "
                        f"path: {self.model_path}"
                    )
            elif self.model_type == 'train_py':
                if not is_train_py_checkpoint:
                    raise ValueError(
                        f"model_type='train_py' requires a .pth checkpoint file, got: {self.model_path}"
                    )
                if self.verbose:
                    print(f"Loading train.py checkpoint from: {self.model_path}")
                model_info = self._load_train_py_model(model_path)
            elif self.model_type == 'nnunet':
                if self.verbose:
                    print(f"Loading nnUNet model from local path: {self.model_path}")
                model_info = load_model_for_inference(
                    model_folder=self.model_path,
                    device_str=str(self.device),
                    verbose=self.verbose
                )
            elif is_train_py_checkpoint:
                # Auto mode: prefer train.py for plain .pth checkpoints
                if self.verbose:
                    print(f"Loading train.py checkpoint from: {self.model_path}")
                try:
                    model_info = self._load_train_py_model(model_path)
                except ValueError as e:
                    if "No model configuration found in checkpoint" not in str(e):
                        raise
                    raise ValueError(
                        f"{e}. If this is an external ResNet checkpoint (ink_model.py + .pth), "
                        "rerun with --model_type resnet."
                    ) from e
            else:
                # Auto mode: fallback to nnUNet loader
                if self.verbose:
                    print(f"Loading nnUNet model from local path: {self.model_path}")
                model_info = load_model_for_inference(
                    model_folder=self.model_path,
                    device_str=str(self.device),
                    verbose=self.verbose
                )
        
        # Prefer normalization metadata returned directly by train.py/external
        # loaders. For nnU-Net, derive it from the plans managers that the
        # loader already returns.
        model_scheme = model_info.get('normalization_scheme')
        model_intensity_properties = model_info.get('intensity_properties')
        if model_scheme is None:
            model_scheme, nnunet_intensity_properties = \
                _nnunet_normalization_from_model_info(model_info)
            if model_intensity_properties is None:
                model_intensity_properties = nnunet_intensity_properties
        if model_scheme is not None:
            self.model_normalization_scheme = model_scheme
            if model_scheme != self.normalization_scheme:
                print(
                    'Using model-declared normalization '
                    f'{model_scheme!r} instead of CLI/default '
                    f'{self.normalization_scheme!r}.')
        if model_intensity_properties is not None:
            self.model_intensity_properties = model_intensity_properties

        # model loader returns a dict, network is the actual model
        model = model_info['network']
        model.eval()
        
        # patch size and number of classes from model_info
        self.model_patch_size = tuple(model_info.get('patch_size', (192, 192, 192)))
        self.num_classes = model_info.get('num_seg_heads', None)
        
        # Check if this is a multi-task model from targets info
        if 'targets' in model_info and model_info['targets']:
            self.is_multi_task = True
            self.target_info = {}
            self.num_classes = 0
            for target_name, target_config in model_info['targets'].items():
                target_channels = target_config.get('out_channels', 1)
                self.target_info[target_name] = {
                    'out_channels': target_channels,
                    'start_channel': self.num_classes,
                    'end_channel': self.num_classes + target_channels
                }
                self.num_classes += target_channels
            if self.verbose:
                print(f"Detected multi-task model with targets: {list(model_info['targets'].keys())}")
                print(f"Total output channels: {self.num_classes}")
        
        # use models patch size if one wasn't specified
        if self.patch_size is None:
            self.patch_size = self.model_patch_size
            if self.verbose:
                print(f"Using model's patch size: {self.patch_size}")
        else:
            if self.verbose and self.patch_size != self.model_patch_size:
                print(f"Warning: Using user-provided patch size {self.patch_size} instead of model's default: {self.model_patch_size}")
        
        # Validate patch size for rotation TTA if needed
        if self.patch_size is not None and self.tta_type == 'rotation':
            if len(self.patch_size) != 3:
                raise ValueError(f"Rotation TTA requires 3D patch size, got {self.patch_size}.")
        
        # Confirm num_classes if it couldn't be determined from model_info
        if self.num_classes is None:
            if self.verbose:
                print("Number of classes not found in model_info, performing dummy inference...")
            
            # Determine input channels from model_info if possible
            input_channels = model_info.get('num_input_channels', 1)
            dummy_input_shape = (1, input_channels, *self.patch_size)
            dummy_input = torch.randn(dummy_input_shape, device=self.device)
            
            try:
                with torch.no_grad():
                    dummy_output = model(dummy_input)
                    if isinstance(dummy_output, dict):
                        # Multi-task model returning dict
                        self.is_multi_task = True
                        self.target_info = {}
                        self.num_classes = 0
                        for target_name, target_output in dummy_output.items():
                            target_channels = target_output.shape[1]
                            self.target_info[target_name] = {
                                'out_channels': target_channels,
                                'start_channel': self.num_classes,
                                'end_channel': self.num_classes + target_channels
                            }
                            self.num_classes += target_channels
                        if self.verbose:
                            print(f"Inferred multi-task model with total output channels: {self.num_classes}")
                            print(f"Target channel mapping: {self.target_info}")
                    else:
                        # Single task model
                        self.num_classes = dummy_output.shape[1]  # N, C, D, H, W
                        if self.verbose:
                            print(f"Inferred number of output classes via dummy inference: {self.num_classes}")
            except Exception as e:
                raise RuntimeError(f"Warning: Could not automatically determine number of classes via dummy inference: {e}. \nEnsure your model is loaded correctly and check the expected input shape")
            
        swapped = speed_up_3d_convs_on_mps(model, self.device)
        if self.verbose and swapped:
            print(f"MPS: running {swapped} 3D convolutions through 2D kernels")
        return model
    
    def _load_train_py_model(self, checkpoint_path):
        """Load a model checkpoint from train.py format."""
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        # Load checkpoint
        checkpoint_data = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        
        # Extract model configuration
        model_config = _normalize_train_py_model_config(checkpoint_data)
        if not model_config:
            raise ValueError("No model configuration found in checkpoint")
        
        # Extract normalization info if present
        if isinstance(checkpoint_data, dict):
            self._autocast_enabled, self._autocast_dtype = _resolve_inferer_amp_dtype(
                getattr(self, 'amp_dtype', 'auto'), checkpoint_data
            )
        checkpoint_normalization = _checkpoint_normalization_scheme(checkpoint_data)
        if checkpoint_normalization:
            self.model_normalization_scheme = checkpoint_normalization
            if self.verbose:
                print(f"Found normalization scheme in checkpoint: {self.model_normalization_scheme}")
        
        if 'intensity_properties' in checkpoint_data:
            self.model_intensity_properties = checkpoint_data['intensity_properties']
            if self.verbose:
                print("Found intensity properties in checkpoint:")
                for key, value in self.model_intensity_properties.items():
                    print(f"  {key}: {value:.4f}")
        
        # Create minimal config manager for NetworkFromConfig
        class MinimalConfigManager:
            def __init__(self, model_config):
                self.model_config = model_config
                self.targets = model_config.get('targets', {})
                self.train_patch_size = model_config.get('train_patch_size', model_config.get('patch_size', (128, 128, 128)))
                self.train_batch_size = model_config.get('train_batch_size', model_config.get('batch_size', 2))
                self.in_channels = model_config.get('in_channels', 1)
                self.autoconfigure = model_config.get('autoconfigure', False)
                self.enable_deep_supervision = bool(model_config.get('enable_deep_supervision', False))
                self.model_name = model_config.get('model_name', 'Model')
                
                # Set spacing based on patch size dimensions
                self.spacing = [1] * len(self.train_patch_size)
        
        mgr = MinimalConfigManager(model_config)
        
        # Build model using NetworkFromConfig (skip SSL weight download since full state_dict is loaded next)
        with skip_pretrained_backbone_loading():
            model = NetworkFromConfig(mgr)
        model = model.to(self.device)
        
        # Load weights
        model_state_dict, state_dict_source = _select_train_py_state_dict(checkpoint_data)
        if self.verbose:
            print(f"Loading weights from checkpoint key: {state_dict_source}")

        # Strip wrapper prefixes (DDP 'module.' and torch.compile '_orig_mod.')
        # This ensures checkpoint compatibility regardless of how it was saved
        def strip_wrapper_prefixes(sd):
            prefixes = ('module.', '_orig_mod.')
            def strip_key(k: str) -> str:
                changed = True
                while changed:
                    changed = False
                    for p in prefixes:
                        if k.startswith(p):
                            k = k[len(p):]
                            changed = True
                return k
            return {strip_key(k): v for k, v in sd.items()}

        model_state_dict = strip_wrapper_prefixes(model_state_dict)

        # Load state dict BEFORE compiling (compiled models wrap keys with _orig_mod.)
        model.load_state_dict(model_state_dict, strict=True)
        if self.verbose:
            print("Model weights loaded successfully")

        if getattr(mgr, "enable_deep_supervision", False):
            model = _InferenceDeepSupervisionWrapper(model)
            if self.verbose:
                print("Wrapped deep-supervision model for plain inference outputs")

        # Compile model for CUDA inference (provides 10-30% speedup via kernel fusion)
        # Note: 'reduce-overhead' mode uses CUDA graphs which can cause tensor reuse issues
        # when outputs are accessed after subsequent runs. Using 'default' mode instead.
        if self.device.type == 'cuda' and has_triton():
            try:
                if self.verbose:
                    print("Compiling model with torch.compile for inference optimization")
                model = torch.compile(model, mode='default')
            except Exception as e:
                if self.verbose:
                    print(f"torch.compile failed, using eager mode: {e}")

        # Handle multi-target models
        if len(mgr.targets) > 1:
            if self.verbose:
                print(f"Multi-target model detected with targets: {list(mgr.targets.keys())}")
            
            # Set multi-task flag
            self.is_multi_task = True
            
            # Calculate total output channels and store target info
            self.target_info = {}
            num_classes = 0
            for target_name, target_config in mgr.targets.items():
                target_channels = target_config.get('out_channels', 1)
                self.target_info[target_name] = {
                    'out_channels': target_channels,
                    'start_channel': num_classes,
                    'end_channel': num_classes + target_channels
                }
                num_classes += target_channels
            
            if self.verbose:
                print(f"Total output channels across all targets: {num_classes}")
                print(f"Target channel mapping: {self.target_info}")
        else:
            # Single target model
            target_name = list(mgr.targets.keys())[0] if mgr.targets else 'output'
            num_classes = mgr.targets.get(target_name, {}).get('out_channels', 1)
        
        # Create model_info dict compatible with the rest of the code
        model_info = {
            'network': model,
            'patch_size': mgr.train_patch_size,
            'num_input_channels': mgr.in_channels,
            'num_seg_heads': num_classes,
            'model_config': model_config,
            'targets': mgr.targets
        }
        
        return model_info

    def _limit_dataset_patches(self):
        if self.max_patches is None:
            return

        positions = getattr(self.dataset, 'all_positions', None)
        if not positions or len(positions) <= self.max_patches:
            return

        candidate_indices = range(len(positions))
        non_empty_mask = getattr(self.dataset, 'non_empty_mask', None)
        if non_empty_mask is not None and len(non_empty_mask) == len(positions):
            non_empty_indices = np.flatnonzero(non_empty_mask)
            if len(non_empty_indices) > 0:
                candidate_indices = non_empty_indices.tolist()

        selected_indices = _select_evenly_spaced_middle_indices(
            candidate_indices,
            min(self.max_patches, len(candidate_indices)),
        )

        self.dataset.all_positions = [positions[index] for index in selected_indices]
        if non_empty_mask is not None and len(non_empty_mask) == len(positions):
            self.dataset.non_empty_mask = np.asarray(non_empty_mask)[selected_indices]

        if self.verbose:
            print(
                f"Limited part {self.part_id}/{self.num_parts} from {len(positions)} "
                f"to {len(self.dataset.all_positions)} patch positions "
                f"(max_patches={self.max_patches})"
            )

    def _select_blend_part_patches(self):
        """In a split in-memory blend, keep the patches that overlap this part's output slab.

        A patch that starts in the part below but reaches into this slab still contributes to its
        chunks, so the selection is by Z overlap rather than by start coordinate (the staged split).
        """
        self._blend_z_range = None
        if self.in_memory_blend is None or self.num_parts <= 1:
            return
        positions = getattr(self.dataset, 'all_positions', None) or []
        volume_shape = self._original_volume_shape()
        if volume_shape is None:
            raise RuntimeError("In-memory blending needs the input volume shape, which the dataset does not expose.")
        chunk_size = self.in_memory_blend.get('chunk_size')
        z_chunk = int(chunk_size[0]) if chunk_size else int(self.patch_size[0])
        self._blend_z_range = part_z_range(positions, self.patch_size, volume_shape, z_chunk,
                                           self.num_parts, self.part_id)
        keep = patches_in_z_range(positions, self.patch_size[0], self._blend_z_range)
        self.dataset.all_positions = [positions[i] for i in keep]
        non_empty_mask = getattr(self.dataset, 'non_empty_mask', None)
        if non_empty_mask is not None and len(non_empty_mask) == len(positions):
            self.dataset.non_empty_mask = np.asarray(non_empty_mask)[keep]
        if self.verbose:
            print(f"In-memory blend part {self.part_id}/{self.num_parts}: output Z slab "
                  f"[{self._blend_z_range[0]}, {self._blend_z_range[1]}), {len(keep)} of {len(positions)} "
                  f"patches overlap it")

    def _create_dataset_and_loader(self):
        # The dataset takes a stride as a fraction of the patch size, the complement of the
        # overlap: overlap 0.25 is a stride of 0.75. A subclass may set step_size directly.
        
        # Use normalization from model checkpoint if available, otherwise use command line arg
        normalization_scheme = self.model_normalization_scheme or self.normalization_scheme
        
        # Handle train.py model normalization scheme mapping
        if self.model_normalization_scheme and normalization_scheme == 'zscore':
            # This is a train.py model with 'zscore' normalization
            if self.model_intensity_properties and 'mean' in self.model_intensity_properties and 'std' in self.model_intensity_properties:
                # We have intensity properties, use global_zscore
                normalization_scheme = 'global_zscore'
                if self.verbose:
                    print("Mapped 'zscore' to 'global_zscore' (intensity properties available)")
            else:
                # No intensity properties, use instance_zscore
                normalization_scheme = 'instance_zscore'
                if self.verbose:
                    print("Mapped 'zscore' to 'instance_zscore' (no intensity properties)")
        
        # Extract global normalization parameters if using global_zscore
        global_mean = None
        global_std = None
        if normalization_scheme == 'global_zscore' and self.model_intensity_properties:
            global_mean = self.model_intensity_properties.get('mean')
            global_std = self.model_intensity_properties.get('std')
            if self.verbose:
                print(f"Using global normalization from checkpoint: mean={global_mean:.4f}, std={global_std:.4f}")
        
        self.dataset = VCDataset(
            input_path=self.input,
            patch_size=self.patch_size,
            step_size=(getattr(self, 'step_size', None) or 1.0 - self.overlap),
            # In-memory blending splits by output slab, not by patch start (see _select_blend_part_patches).
            num_parts=1 if self.in_memory_blend is not None else self.num_parts,
            part_id=0 if self.in_memory_blend is not None else self.part_id,
            normalization_scheme=normalization_scheme,
            global_mean=global_mean,
            global_std=global_std,
            intensity_props=self.model_intensity_properties,
            verbose=self.verbose,
            mode='infer',
            skip_empty_patches=self.skip_empty_patches,
            anon=self.input_anon,
            bbox=self.bbox,
            cache=self.chunk_cache_mb > 0,
            cache_size_mb=self.chunk_cache_mb,
            io_threads=1 if self.num_dataloader_workers > 0 else None,
            # The float16 default suits the CUDA autocast path. Autocast only
            # runs on CUDA here, so on CPU and MPS half patches would meet
            # float32 weights and raise "Input type (c10::Half) and bias type
            # (float) should be the same". Ask for the dtype the model can
            # actually consume.
            return_as_type=(
                "np.float16"
                if (
                    self.device.type == "cuda"
                    and getattr(self, "_autocast_enabled", True)
                    and getattr(self, "_autocast_dtype", torch.float16) == torch.float16
                )
                else "np.float32"
            ),
        )

        expected_attr_name = 'all_positions'
        if not hasattr(self.dataset, expected_attr_name) or getattr(self.dataset, expected_attr_name) is None:
            raise AttributeError(f"The VCDataset instance must calculate and provide an "
                                 f"'{expected_attr_name}' attribute (list of coordinate tuples).")

        self._select_blend_part_patches()
        self._limit_dataset_patches()

        self.patch_start_coords_list = getattr(self.dataset, expected_attr_name)
        self.num_total_patches = len(self.patch_start_coords_list)

        # ensure dataset __len__ matches coordinate list length
        if len(self.dataset) != self.num_total_patches:
            print(f"Warning: Dataset __len__ ({len(self.dataset)}) mismatch with "
                  f"{expected_attr_name} length ({self.num_total_patches}). Using {expected_attr_name} list length.")

        if self.num_total_patches == 0:
            print(
                f"Part {self.part_id}/{self.num_parts} has no patch positions; "
                "empty output stores will still be written so downstream blending can enumerate parts uniformly."
            )
            self.num_active_patches = 0
            self.dataloader = None
            return self.dataset, self.dataloader

        # Let the dataset decide whether to expose a filtered view (e.g. a Subset
        # over non-empty patches when the input zarr's chunk occupancy has been
        # pre-indexed). len(loader_dataset) drives tqdm and the written-count
        # assertion below, so progress/ETA reflect only patches the model actually sees.
        loader_dataset = self.dataset.active_view()
        self.num_active_patches = len(loader_dataset)
        if self.verbose:
            if self.num_active_patches != self.num_total_patches:
                print(
                    f"Pre-filtered to {self.num_active_patches} of {self.num_total_patches} patches "
                    f"({100.0 * self.num_active_patches / self.num_total_patches:.1f}%)"
                )
            print(f"Total patches to process for part {self.part_id}: {self.num_active_patches}")

        self.dataloader = DataLoader(
            loader_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_dataloader_workers,
            pin_memory=self.device.type == 'cuda',
            collate_fn=VCDataset.collate_fn  # we use custom collate fn here to tag patches that contain only zeros
                                             # so we don't run them through the model
        )
        return self.dataset, self.dataloader
    
    def _concat_multi_task_outputs(self, outputs_dict):
        """Concatenate multi-task model outputs into a single tensor.
        
        Args:
            outputs_dict: Dictionary of target_name -> tensor outputs from multi-task model
            
        Returns:
            Concatenated tensor with all target outputs along the channel dimension
        """
        if not isinstance(outputs_dict, dict):
            return outputs_dict
            
        # Sort targets by their start_channel to preserve the correct channel order
        # This ensures outputs are concatenated in the same order they were allocated during model loading
        sorted_targets = sorted(self.target_info.items(), key=lambda x: x[1]['start_channel'])
        
        # Collect outputs in the correct channel order
        output_tensors = []
        for target_name, target_info in sorted_targets:
            if target_name in outputs_dict:
                output_tensors.append(outputs_dict[target_name])
            else:
                raise ValueError(f"Target '{target_name}' not found in model outputs")
        
        # Concatenate along channel dimension (dim=1)
        concatenated = torch.cat(output_tensors, dim=1)
        
        return concatenated
        
    def _zarr_codec(self):
        name = self.compressor_name.lower()
        if name == 'none':
            return {'compressor': None}
        if name in ('zstd', 'lz4', 'zlib'):
            return {'cname': name, 'level': self.compression_level, 'shuffle': 1}
        return {'cname': 'zstd', 'level': 1, 'shuffle': 1}

    def _original_volume_shape(self):
        """Spatial (Z, Y, X) shape of the input volume, or None if the dataset does not expose it."""
        if not hasattr(self.dataset, 'input_shape'):
            return None
        if len(self.dataset.input_shape) == 4:  # has channel dimension
            return list(self.dataset.input_shape[1:])
        return list(self.dataset.input_shape)  # no channel dimension

    def _create_in_memory_blender(self):
        volume_shape = self._original_volume_shape()
        if volume_shape is None:
            raise RuntimeError("In-memory blending needs the input volume shape, which the dataset does not expose.")
        coords = np.asarray(self.patch_start_coords_list, dtype=np.int64).reshape(-1, 3)
        z_range = getattr(self, '_blend_z_range', None)
        needed = InMemoryBlender.required_bytes(coords, self.patch_size, self.num_classes, volume_shape, z_range)
        available = psutil.virtual_memory().available
        print(f"In-memory blending: the blend sums need {needed / 2**30:.1f} GiB "
              f"({available / 2**30:.1f} GiB available)")
        if needed > available:
            raise MemoryError(
                f"In-memory blending needs {needed / 2**30:.1f} GiB for this region but only "
                f"{available / 2**30:.1f} GiB is available. Use a smaller --bbox or more --num_parts, "
                f"or drop --blend_in_memory and blend the written logits with blend_and_finalize.")
        self.blender = InMemoryBlender(coords, self.patch_size, self.num_classes, volume_shape,
                                       sigma_scale=self.in_memory_blend.get('sigma_scale', 8.0),
                                       z_range=z_range)
        self.coords_store_path = None
        self._prepare_in_memory_blend()
        return self.blender

    def _create_output_stores(self):
        if self.num_classes is None or self.patch_size is None or self.num_total_patches is None:
            raise RuntimeError("Cannot create output stores: model/patch info missing.")
        if self.in_memory_blend is not None:
            return self._create_in_memory_blender()
        # An empty patch list is valid: we still write zarrs with shape[0]=0 so
        # blending can enumerate logits_part_*.zarr files uniformly across parts.

        codec = self._zarr_codec()
        output_shape = (self.num_total_patches, self.num_classes, *self.patch_size)
        output_chunks = (1, self.num_classes, *self.patch_size)  # we align chunks to patch size for better write performance
        main_store_path = os.path.join(self.output_dir, f"logits_part_{self.part_id}.zarr")
        
        print(f"Creating output store at: {main_store_path}")
        
        # We skip empty chunks here so we don't write all zero patches to the array but keep
        # the proper indices for later re-zarring.
        self.output_store = ZarrWriter.create(
            main_store_path,
            shape=output_shape,
            chunks=output_chunks,
            dtype=np.float16,
            overwrite=True,
            skip_empty=True,
            **codec,
        )
        
        print(f"Created zarr array at {main_store_path} with shape {self.output_store.shape}")
        
        self.coords_store_path = os.path.join(self.output_dir, f"coordinates_part_{self.part_id}.zarr")
        coord_shape = (self.num_total_patches, len(self.patch_size))
        # zarr rejects chunks with a zero dimension even when shape[0] is 0, so floor at 1.
        coord_chunks = (max(1, min(self.num_total_patches, 4096)), len(self.patch_size))
        
        print(f"Creating coordinates store at: {self.coords_store_path}")
        
        coords_store = ZarrWriter.create(
            self.coords_store_path,
            shape=coord_shape,
            chunks=coord_chunks,
            dtype=np.int32,
            overwrite=True,
            skip_empty=True,
            **codec,
        )
        
        print(f"Created coordinates zarr array at {self.coords_store_path} with shape {coords_store.shape}")
        
        try:
            original_volume_shape = self._original_volume_shape()
            if original_volume_shape is not None and self.verbose:
                print(f"Derived original volume shape from dataset.input_shape: {original_volume_shape}")
            
            # store some metadata we might later want 
            self.output_store.attrs['patch_size'] = list(self.patch_size)
            self.output_store.attrs['overlap'] = self.overlap
            self.output_store.attrs['part_id'] = self.part_id
            self.output_store.attrs['num_parts'] = self.num_parts
            # Record whether test-time augmentation was used. Patch size and overlap are
            # already here, but TTA is the setting that changes the output most and it
            # leaves no trace otherwise, so a stored prediction cannot be reproduced from
            # itself without guessing it.
            self.output_store.attrs['tta'] = bool(self.do_tta)
            if self.do_tta:
                self.output_store.attrs['tta_type'] = self.tta_type
            if self.bbox is not None:
                # Record the requested ROI (global voxel coords, half-open) so the
                # output is self-describing about which region was processed.
                self.output_store.attrs['bbox'] = list(self.bbox)
            
            # Store multi-task metadata if applicable
            if self.is_multi_task and self.target_info:
                self.output_store.attrs['is_multi_task'] = True
                self.output_store.attrs['target_info'] = self.target_info
                if self.verbose:
                    print(f"Stored multi-task metadata in output zarr")
            
            if original_volume_shape:
                self.output_store.attrs['original_volume_shape'] = original_volume_shape
            
            coords_store.attrs['part_id'] = self.part_id
            coords_store.attrs['num_parts'] = self.num_parts
            
        except Exception as e:
            print(f"Warning: Failed to write custom attributes: {e}")

        if self.patch_start_coords_list:
            coords_np = np.array(self.patch_start_coords_list, dtype=np.int32)
            coords_store[:] = coords_np
        else:
            coords_np = np.zeros((0, len(self.patch_size)), dtype=np.int32)

        # Compute and store bounding box for efficient blending filtering
        if len(coords_np) > 0:
            pZ, pY, pX = self.patch_size
            bbox = {
                'z_min': int(coords_np[:, 0].min()),
                'z_max': int(coords_np[:, 0].max()) + pZ,
                'y_min': int(coords_np[:, 1].min()),
                'y_max': int(coords_np[:, 1].max()) + pY,
                'x_min': int(coords_np[:, 2].min()),
                'x_max': int(coords_np[:, 2].max()) + pX
            }
            coords_store.attrs['bbox'] = bbox
            if self.verbose:
                print(f"Stored bounding box in coordinates .zattrs: {bbox}")

        if self.verbose:
            print(f"Created output stores: {main_store_path} and {self.coords_store_path}")
        
        return self.output_store

    def _process_batches(self):
        self.current_patch_write_index = 0
        max_workers = self.writer_workers if self.writer_workers is not None else min(16, os.cpu_count() or 4)

        zarr_path = os.path.join(self.output_dir, f"logits_part_{self.part_id}.zarr")

        if not zarr_path:
            error_msg = f"Error: Empty zarr_path generated from output_dir='{self.output_dir}'"
            print(error_msg)
            raise ValueError(error_msg)

        if self.output_store is None and self.blender is None:
            raise RuntimeError(f"Error: output_store is None. Make sure _create_output_stores() was called successfully.")

        if self.verbose and self.blender is None:
            print(f"Using existing output store: {zarr_path}")
            print(f"Output store shape: {self.output_store.shape}")

        progress_lock = threading.Lock()

        def to_device(tensor):
            return tensor.to(self.device, non_blocking=(self.device.type == 'cuda'))

        with tqdm(total=self.num_active_patches, desc=f"Inferring Part {self.part_id}", **get_tqdm_kwargs()) as pbar:
            def on_progress():
                with progress_lock:
                    self.current_patch_write_index += 1
                pbar.update(1)

            if self.blender is not None:
                # One thread adds patches to the in-memory blend, in the order they are submitted,
                # so the float32 sums are reproducible; it overlaps with the next batch's inference.
                store, max_workers, max_inflight = self.blender, 1, max(2, 2 * self.batch_size)
            else:
                store, max_inflight = self.output_store, None
            with BoundedPatchWriter(
                store,
                max_workers=max_workers,
                pbar=pbar,
                on_progress=on_progress,
                max_inflight=max_inflight,
            ) as writer:
                if self.verbose:
                    print(f"Writer pool: {writer.max_workers} workers, max in-flight: {writer.max_inflight}")
                for batch_data in self.dataloader:
                    if isinstance(batch_data, dict):
                        input_batch = to_device(batch_data['data'])
                        is_empty_flags = batch_data.get('is_empty', [False] * input_batch.shape[0])
                    elif isinstance(batch_data, (list, tuple)):
                        input_batch = to_device(batch_data[0])
                        is_empty_flags = [False] * input_batch.shape[0]
                    else:
                        input_batch = to_device(batch_data)
                        is_empty_flags = [False] * input_batch.shape[0]
                    
                    # the case that the batch is empty is valid, e.g. when the input volume is smaller than the patch size
                    if input_batch is None or input_batch.shape[0] == 0:
                        if self.verbose:
                            print("Skipping batch with no valid data")
                        continue
                    
                    batch_size = input_batch.shape[0]
                    output_shape = (batch_size, self.num_classes, *self.patch_size)
                    output_dtype = torch.float16 if self.device.type == 'cuda' else input_batch.dtype
                    output_batch = torch.zeros(output_shape, device=self.device, dtype=output_dtype)
                    
                    # Find non-empty patches that need model inference
                    non_empty_indices = [i for i, is_empty in enumerate(is_empty_flags) if not is_empty]
                    
                    # Only perform inference if there are non-empty patches
                    if non_empty_indices:
                        non_empty_input = input_batch[non_empty_indices]

                        use_autocast = (
                            self.device.type == 'cuda'
                            and getattr(self, '_autocast_enabled', True)
                        )
                        autocast_dtype = getattr(self, '_autocast_dtype', torch.float16)
                        with torch.inference_mode(), torch.amp.autocast(
                                self.device.type,
                                dtype=autocast_dtype if use_autocast else None,
                                enabled=use_autocast):
                            if self.do_tta:
                                non_empty_output = infer_with_tta(
                                    self.model,
                                    non_empty_input,
                                    self.tta_type,
                                    is_multi_task=self.is_multi_task,
                                    concat_multi_task_outputs=self._concat_multi_task_outputs
                                )
                            else:
                                non_empty_output = self.model(non_empty_input)
                                if self.is_multi_task:
                                    non_empty_output = self._concat_multi_task_outputs(non_empty_output)
                        non_empty_output = non_empty_output.to(dtype=output_batch.dtype)

                        # Place non-empty patch outputs in the correct positions
                        for idx, original_idx in enumerate(non_empty_indices):
                            output_batch[original_idx] = non_empty_output[idx]

                    else:
                        if self.verbose:
                            print("Batch contains only empty patches, skipping model inference")

                    output_np = self._finalize_output_batch(output_batch)
                    current_batch_size = output_np.shape[0]

                    patch_indices = batch_data.get('index', list(range(current_batch_size)))

                    for i in range(current_batch_size):
                        patch_data = output_np[i]  # Shape: (C, Z, Y, X)
                        write_index = patch_indices[i] if i < len(patch_indices) else i
                        writer.submit(write_index, patch_data)

            total_wait = writer.total_wait_seconds
            elapsed = writer.elapsed_seconds

        if total_wait > 0:
            pct = (total_wait / elapsed * 100.0) if elapsed > 0 else 0.0
            print(f"Writer backpressure: {total_wait:.1f}s total wait ({pct:.1f}% of {elapsed:.1f}s wall clock)")

        if self.verbose:
            print(f"Finished writing {self.current_patch_write_index} patches.")
        
        if self.current_patch_write_index != self.num_active_patches:
            print(f"Warning: Expected {self.num_active_patches} patches, but wrote {self.current_patch_write_index}.")

    def _finalize_output_batch(self, output_batch):
        if output_batch.dtype != torch.float16:
            output_batch = output_batch.to(dtype=torch.float16)
        return output_batch.cpu().numpy()

    def _run_inference(self):
        if self.verbose: print("Loading model...")
        self.model = self._load_model()

        if self.verbose: print("Creating dataset and dataloader...")
        self._create_dataset_and_loader()

        if self.verbose: print("Creating output stores...")
        self._create_output_stores()

        if self.num_total_patches > 0:
            if self.verbose: print("Starting inference and writing logits...")
            self._process_batches()
        else:
            print(f"Part {self.part_id} has no patches; wrote empty output stores and skipped inference.")

        if self.blender is not None:
            self._write_in_memory_blend()

        if self.verbose: print("Inference complete.")

    def _prepare_in_memory_blend(self):
        config = self.in_memory_blend
        finalize_config = config.get('finalize_config')
        if finalize_config is not None:
            finalize_config.is_multi_task = bool(self.is_multi_task and self.target_info)
            finalize_config.target_info = self.target_info if finalize_config.is_multi_task else None
        self.blender.prepare_output(
            config['output_path'],
            chunk_size=config.get('chunk_size'),
            compression_level=config.get('compression_level', 1),
            finalize_config=finalize_config,
            verbose=self.verbose,
            create=self.part_id == 0,
            part_id=self.part_id,
            run_id=config.get('run_id'),
            wait_timeout=config.get('wait_timeout', 300),
        )

    def _write_in_memory_blend(self):
        config = self.in_memory_blend
        self.blender.write(
            config['output_path'],
            chunk_size=config.get('chunk_size'),
            finalize_config=config.get('finalize_config'),
            verbose=self.verbose,
        )

    def infer(self):
        try:
            self._run_inference()
            if self.blender is not None:
                return self.in_memory_blend['output_path'], None
            main_output_path = os.path.join(self.output_dir, f"logits_part_{self.part_id}.zarr")
            return main_output_path, self.coords_store_path
        except Exception as e:
            print(f"An error occurred during inference: {e}")
            import traceback
            traceback.print_exc() 


def _parse_bbox_arg(value):
    """Parse "z0:z1,y0:y1,x0:x1" (half-open, global voxel coords) into a 6-tuple.

    An omitted bound becomes None and is resolved to the volume edge once the
    dataset opens the volume, so "1000:1400,:,2000:" is valid.
    """
    parts = value.split(',')
    if len(parts) != 3:
        raise ValueError(
            f"--bbox expects three comma-separated ranges 'z0:z1,y0:y1,x0:x1', got '{value}'"
        )
    bounds = []
    for axis_label, part in zip('zyx', parts):
        piece = part.strip()
        if ':' not in piece:
            raise ValueError(
                f"--bbox {axis_label}-range '{piece}' must contain ':' "
                f"(use ':' alone for the full axis)"
            )
        lo_s, hi_s = piece.split(':', 1)
        try:
            bounds.append(int(lo_s) if lo_s.strip() else None)
            bounds.append(int(hi_s) if hi_s.strip() else None)
        except ValueError:
            raise ValueError(
                f"--bbox {axis_label}-range '{piece}' has a non-integer bound"
            ) from None
    return tuple(bounds)


def build_parser():
    """Build the predict CLI parser (separate from main so it can be tested)."""
    import argparse
    parser = HyphenUnderscoreParser(description='Run nnUNet inference on Zarr data')
    parser.add_argument('--model_path', type=str, required=True,
                      help='Path to nnUNet model folder, train.py .pth, or external model path (when enabled)')
    parser.add_argument('--input_dir', type=str, required=True, help='Path to the input Zarr volume')
    parser.add_argument('--input_anon', action='store_true',
                      help='Use anonymous (unsigned) S3 requests for the input volume. '
                           'Required when reading from a public bucket while AWS credentials '
                           'are configured for writes to a different bucket.')
    parser.add_argument('--output_dir', type=str, required=True, help='Path to store output predictions')
    parser.add_argument('--tta_type', type=str, default='mirroring', choices=['mirroring', 'rotation'],
                      help='TTA type (mirroring or rotation). Default: rotation')
    parser.add_argument('--disable_tta', action='store_true', help='Disable test time augmentation')
    parser.add_argument('--num_parts', type=int, default=1, help='Number of parts to split processing into')
    parser.add_argument('--part_id', type=int, default=0, help='Part ID to process (0-indexed)')
    parser.add_argument('--overlap', type=float, default=0.5, help='Overlap between patches (0-1)')
    parser.add_argument('--batch_size', type=int, default=1, help='Batch size for inference')
    parser.add_argument('--patch_size', type=str, default=None, 
                      help='Optional: Override patch size, comma-separated (e.g., "192,192,192"). If not provided, uses the model\'s default patch size.')
    parser.add_argument('--amp_dtype', type=str, default='auto',
                      choices=['auto', 'default', 'fp16', 'bf16', 'none'],
                      help='CUDA autocast precision: auto (follow checkpoint mixed_precision, else fp16), fp16, bf16, or none.')
    parser.add_argument('--save_softmax', action='store_true', help='Save softmax outputs')
    parser.add_argument('--normalization', type=str, default='instance_zscore',
                      help='Normalization scheme (instance_zscore, global_zscore, instance_minmax, minmax, rescale_to_01, divide, percentile_minmax, robust, robust_mad, ct, none)')
    parser.add_argument('--device', type=str, default=None,
                        help='Device to use (cuda, mps, cpu). Default: cuda, then mps, then cpu')
    parser.add_argument('--num_workers', type=int, default=4,
                      help='Number of DataLoader workers. Use 0 in low /dev/shm environments (e.g. Docker).')
    parser.add_argument('--writer_workers', type=int, default=None,
                      help='Number of threads used to write patches to the output zarr. '
                           'Default: min(16, cpu_count). Increase for S3 outputs to push more parallelism.')
    parser.add_argument('--verbose', action='store_true', help='Enable verbose output')
    parser.add_argument('--skip_empty_patches', action='store_true',
                      help='Skip patches that are empty (all values the same). Default: True')
    parser.add_argument('--no_skip_empty_patches', dest='skip_empty_patches', action='store_false',
                      help='Process all patches, even if they appear empty')
    parser.set_defaults(skip_empty_patches=True)
    
    # Add arguments for Zarr compression
    parser.add_argument('--zarr_compressor', type=str, default='zstd',
                      choices=['zstd', 'lz4', 'zlib', 'none'],
                      help='Zarr compression algorithm')
    parser.add_argument('--zarr_compression_level', type=int, default=3,
                      help='Compression level (1-9, higher = better compression but slower)')
    
    # Add arguments for Hugging Face model loading
    parser.add_argument('--hf_token', type=str, default=None, help='Hugging Face token for accessing private repositories')
    parser.add_argument('--model_type', type=str, default='auto',
                      choices=['auto', 'nnunet', 'train_py', 'resnet'],
                      help='Model loader type. Use "resnet" for external ink_model.py + .pth loading.')
    parser.add_argument('--model_cache_dir', type=str, default=DEFAULT_MODEL_CACHE_DIR,
                      help=f'Local directory used to cache models downloaded from S3. '
                           f'Only applies when --model_path is an s3:// URL. '
                           f'Default: {DEFAULT_MODEL_CACHE_DIR}')
    parser.add_argument('--chunk_cache_mb', type=int, default=0,
                      help='Keep up to this many MB of fetched input chunks in an in-memory LRU '
                           'cache, so overlapping patches reuse chunks instead of downloading '
                           'them again. Each DataLoader worker keeps its own cache. Requires '
                           'zarr 3. Default 0 (off).')
    parser.add_argument('--max_patches', type=int, default=None,
                      help='Optional cap on patch positions processed by this part. '
                           'Intended for smoke tests; production inference leaves this unset.')
    parser.add_argument('--bbox', type=str, default=None,
                      help='Restrict inference to a region of interest given as '
                           '"z0:z1,y0:y1,x0:x1" in global voxel coordinates (half-open). '
                           'Omit a bound to reach the volume edge, e.g. "1000:1400,:,2000:". '
                           'Patch coordinates stay in the global frame, so blend_logits and '
                           'finalize_outputs need no extra flags. When streaming a remote '
                           'volume only the chunks intersecting the ROI are fetched.')
    # In-memory blending: blend in RAM and write what blend_and_finalize would, with no per-patch logits.
    parser.add_argument('--blend_in_memory', type=str, default=None, metavar='OUTPUT_PATH',
                        help='Blend the patches in memory and write the finalized output Zarr here, '
                             'instead of writing logits_part_*.zarr for blend_and_finalize. Needs '
                             '(num_classes + 1) * 4 bytes of RAM per voxel of the region the patches cover. '
                             'With --num_parts N, part --part_id blends and writes one chunk-aligned Z slab '
                             'of that region (running the patches that reach into it), so the parts are '
                             'independent jobs writing disjoint chunks of the same output; part 0 creates it.')
    parser.add_argument('--blend_run_id', type=str, default=None,
                        help='With split --blend_in_memory: required ID shared by all parts. Use a fresh '
                             'ID for every run so existing output cannot release waiting parts.')
    parser.add_argument('--blend_wait_timeout', type=int, default=300, metavar='SECONDS',
                        help='With --blend_in_memory: seconds to wait for part 0 to initialize this run '
                             'before inference (positive integer; default: 300). Increase for scheduler delays.')
    parser.add_argument('--mode', type=str, choices=['binary', 'multiclass'], default='binary',
                        help='With --blend_in_memory: finalization mode, as in blend_and_finalize. Default: binary')
    from vesuvius.models.run.finalize_outputs import add_threshold_arguments
    add_threshold_arguments(parser)
    parser.add_argument('--blend_sigma_scale', type=float, default=8.0,
                        help='With --blend_in_memory: Gaussian sigma = patch_size / blend_sigma_scale, '
                             'as blend_and_finalize --sigma_scale. Default: 8.0')
    parser.add_argument('--blend_chunk_size', type=str, default=None,
                        help='With --blend_in_memory: spatial chunk size (Z,Y,X) of the output. '
                             'Default: the patch size')
    parser.add_argument('--blend_compression_level', type=int, default=1, choices=range(10),
                        help='With --blend_in_memory: compression level (0-9, 0=none) of the output, '
                             'as blend_and_finalize --compression_level. Default: 1')
    return parser


def main():
    import sys

    parser = build_parser()
    args = parser.parse_args()
    
    # Parse optional patch size if provided
    patch_size = None
    if args.patch_size:
        try:
            patch_size = tuple(map(int, args.patch_size.split(',')))
            print(f"Using user-specified patch size: {patch_size}")
        except Exception as e:
            print(f"Error parsing patch_size: {e}")
            print("Expected format: comma-separated integers, e.g. '192,192,192'")
            print("Using model's default patch size instead.")
    
    bbox = None
    if args.bbox:
        try:
            bbox = _parse_bbox_arg(args.bbox)
        except ValueError as e:
            parser.error(str(e))
        print(f"Restricting inference to bbox (z0,z1,y0,y1,x0,x1): {bbox}")

    in_memory_blend = None
    if args.blend_in_memory:
        from vesuvius.models.run.finalize_outputs import FinalizeConfig, resolve_threshold
        if args.num_parts > 1 and (not args.blend_run_id or not args.blend_run_id.strip()):
            parser.error("--blend_run_id is required with split --blend_in_memory; "
                         "share one fresh ID across all parts of each run.")
        if args.blend_wait_timeout <= 0:
            parser.error("--blend_wait_timeout must be positive.")
        blend_chunk_size = None
        if args.blend_chunk_size:
            try:
                blend_chunk_size = tuple(map(int, args.blend_chunk_size.split(',')))
                if len(blend_chunk_size) != 3:
                    raise ValueError()
            except ValueError:
                parser.error("Invalid --blend_chunk_size. Expected 3 comma-separated integers (Z,Y,X).")
        in_memory_blend = {
            'output_path': args.blend_in_memory,
            'run_id': args.blend_run_id,
            'wait_timeout': args.blend_wait_timeout,
            'sigma_scale': args.blend_sigma_scale,
            'chunk_size': blend_chunk_size,
            'compression_level': args.blend_compression_level,
            'finalize_config': FinalizeConfig(mode=args.mode, threshold=resolve_threshold(parser, args)),
        }

    print("\n--- Initializing Inferer ---")
    try:
        inferer = Inferer(
            model_path=args.model_path,
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            tta_type=args.tta_type,
            do_tta=not args.disable_tta,
            num_parts=args.num_parts,
            part_id=args.part_id,
            overlap=args.overlap,
            batch_size=args.batch_size,
            patch_size=patch_size,  # Will use model's patch size if None
            save_softmax=args.save_softmax,
            normalization_scheme=args.normalization,
            device=args.device,
            num_dataloader_workers=args.num_workers,
            writer_workers=args.writer_workers,
            verbose=args.verbose,
            skip_empty_patches=args.skip_empty_patches,  # Skip empty patches flag
            # Pass Volume-specific parameters to VCDataset
            # Pass Zarr compression settings
            compressor_name=args.zarr_compressor,
            compression_level=args.zarr_compression_level,
            # Pass Hugging Face parameters
            hf_token=args.hf_token,
            model_type=args.model_type,
            input_anon=args.input_anon,
            model_cache_dir=args.model_cache_dir,
            max_patches=args.max_patches,
            bbox=bbox,
            chunk_cache_mb=args.chunk_cache_mb,
            in_memory_blend=in_memory_blend,
            amp_dtype=args.amp_dtype,
        )
    except ValueError as init_e:
        print(f"\n--- Inference Initialization Failed ---")
        print(f"Error: {init_e}", file=sys.stderr)
        return 1

    try:
        print("\n--- Starting Inference ---")
        result = inferer.infer()
        if result is None:
            # infer() already printed the exception and its traceback; do not
            # bury it under "cannot unpack non-iterable NoneType object".
            print("\n--- Inference Failed ---")
            print("Inference raised the error shown above and wrote no output.")
            return 1
        logits_path, coords_path = result

        if in_memory_blend is not None:
            print(f"\n--- Inference Finished ---")
            print(f"Blended output written to: {logits_path}")
            return 0

        if logits_path and coords_path:
            # Check if paths exist
            logits_exists = False
            coords_exists = False
            
            try:
                if logits_path.startswith('s3://'):
                    logits_exists = ObjectStore(logits_path).exists('.zarray')
                else:
                    logits_exists = os.path.exists(logits_path)
                    
                if coords_path.startswith('s3://'):
                    coords_exists = ObjectStore(coords_path).exists('.zarray')
                else:
                    coords_exists = os.path.exists(coords_path)
            except Exception as e:
                print(f"Warning: Could not verify if output files exist: {e}")
                print("Attempting to proceed with inspection anyway...")
                logits_exists = True
                coords_exists = True
            
            if logits_exists and coords_exists:
                print(f"\n--- Inference Finished ---")
                print(f"Output logits saved to: {logits_path}")

                print("\n--- Inspecting Output Store ---")
                try:
                    output_store = open_zarr(logits_path)
                    print(f"Output shape: {output_store.shape}")
                    print(f"Output dtype: {output_store.dtype}")
                    print(f"Output chunks: {output_store.chunks}")
                except Exception as inspect_e:
                    print(f"Could not inspect output Zarr: {inspect_e}")
                
                # Print empty patches report if skip_empty_patches was enabled
                if inferer.skip_empty_patches and hasattr(inferer.dataset, 'get_empty_patches_report'):
                    report = inferer.dataset.get_empty_patches_report()
                    print("\n--- Empty Patches Report ---")
                    print(f"  Empty Patches Skipped: {report['total_skipped']}")
                    print(f"  Total Available Positions: {report['total_positions']}")
                    if report['total_skipped'] > 0:
                        print(f"  Skip Ratio: {report['skip_ratio']:.2%}")
                        print(f"  Effective Speedup: {1/(1-report['skip_ratio']):.2f}x")

                print("\n--- Inspecting Coordinate Store ---")
                try:
                    coords_store = open_zarr(coords_path)
                    print(f"Coords shape: {coords_store.shape}")
                    print(f"Coords dtype: {coords_store.dtype}")
                    first_few_coords = coords_store[0:5]
                    print(f"First few coordinates:\n{first_few_coords}")
                except Exception as inspect_e:
                    print(f"Could not inspect coordinate Zarr: {inspect_e}")
                return 0
            else:
                print(f"\n--- Inference finished, but output paths don't seem to exist ---")
                print(f"Logits path: {logits_path} (exists: {logits_exists})")
                print(f"Coordinates path: {coords_path} (exists: {coords_exists})")
                return 1
        else:
            print("\n--- Inference finished, but output paths are None ---")
            return 1

    except Exception as main_e:
        print(f"\n--- Inference Failed ---")
        print(f"Error: {main_e}")
        import traceback
        traceback.print_exc()
        return 1

# --- Command line usage ---
if __name__ == '__main__':
    import sys
    sys.exit(main())
