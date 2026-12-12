"""Tests for #2884 source-identity propagation and external validation isolation.

Exercises the full synthetic fixture matrix (I01-I04, S01-S13) plus end-to-end
samples_mapping.json -> ZarrDataset._load_from_mapping -> PatchInfo -> both
semi-supervised trainers (TrainMeanTeacher and TrainUncertaintyAwareMeanTeacher).
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.data import Dataset


VILLA_ROOT = Path(__file__).parents[3]
SSL_ROOT = VILLA_ROOT / "src/vesuvius/models/training/trainers/semi_supervised"
PREPROC_FILE = VILLA_ROOT / "src/vesuvius/models/preprocessing/pack_tifs_to_sparse_zarr.py"
ZARR_DATASET_FILE = VILLA_ROOT / "src/vesuvius/models/datasets/zarr_dataset.py"


class _BaseTrainer:
    def __init__(self, mgr=None, verbose=True):
        self.mgr = mgr
        self.verbose = verbose
        self.device = torch.device("cpu")


class _PatchDataset(Dataset):
    """Minimal dataset exposing PatchInfo-compatible valid_patches."""

    def __init__(self, data_path, patches, *, is_packed_mapping=True, ome_zarr_resolution=0):
        self.data_path = data_path
        self.valid_patches = list(patches)
        self._is_packed_mapping = is_packed_mapping
        self.ome_zarr_resolution = ome_zarr_resolution

    def __len__(self):
        return len(self.valid_patches)

    def __getitem__(self, index):
        return {"index": index}

    def get_labeled_unlabeled_patch_indices(self):
        labeled = [i for i, p in enumerate(self.valid_patches) if not _pget(p, "is_unlabeled_fg", False)]
        unlabeled = [i for i, p in enumerate(self.valid_patches) if _pget(p, "is_unlabeled_fg", False)]
        return labeled, unlabeled


def _pget(patch, key, default=None):
    return patch.get(key, default) if isinstance(patch, dict) else getattr(patch, key, default)


def _patch(
    frame,
    bounds=None,
    *,
    is_unlabeled=False,
    packed_pos=(0, 0, 0),
    volume_name="volume",
    is_packed=True,
    origin=None,
    shape=None,
    raw_level=0,
    source_scale=None,
):
    return SimpleNamespace(
        volume_index=0,
        volume_name=volume_name,
        position=packed_pos,
        patch_size=(32, 64, 64),
        is_unlabeled_fg=is_unlabeled,
        safe_boundary=None,
        source_frame_id=frame,
        source_bounds=bounds,
        source_origin=origin,
        source_shape=shape,
        raw_level=raw_level,
        source_scale=source_scale,
        is_packed=is_packed,
    )


def _disjoint_filler(prefix, count, *, is_unlabeled=False, start_idx=0):
    return [
        _patch(
            f"{prefix}-{start_idx + i}",
            ((i * 100, 0, 0), (i * 100 + 32, 64, 64)),
            is_unlabeled=is_unlabeled,
            packed_pos=(i * 64, 0, 0),
        )
        for i in range(count)
    ]


def _load_ssl_modules():
    with pytest.MonkeyPatch.context() as patch:
        def install(name, module):
            patch.setitem(sys.modules, name, module)

        train_module = ModuleType("vesuvius.models.training.train")
        train_module.BaseTrainer = _BaseTrainer
        install(train_module.__name__, train_module)

        ramps_name = "vesuvius.models.training.trainers.semi_supervised.ramps"
        ramps_spec = importlib.util.spec_from_file_location(ramps_name, SSL_ROOT / "ramps.py")
        ramps = importlib.util.module_from_spec(ramps_spec)
        install(ramps_name, ramps)
        ramps_spec.loader.exec_module(ramps)

        pkg = ModuleType("vesuvius.models.training.trainers.semi_supervised")
        pkg.__path__ = [str(SSL_ROOT)]
        pkg.ramps = ramps
        install(pkg.__name__, pkg)

        sampler_name = "vesuvius.models.training.trainers.semi_supervised.two_stream_batch_sampler"
        sampler_spec = importlib.util.spec_from_file_location(sampler_name, SSL_ROOT / "two_stream_batch_sampler.py")
        sampler = importlib.util.module_from_spec(sampler_spec)
        install(sampler_name, sampler)
        sampler_spec.loader.exec_module(sampler)

        loaded = {"sampler": sampler}
        for key, filename in (
            ("mean_teacher", "train_mean_teacher.py"),
            ("uamt", "train_uncertainty_aware_mean_teacher.py"),
        ):
            name = f"ext_val_iso_{key}"
            spec = importlib.util.spec_from_file_location(name, SSL_ROOT / filename)
            mod = importlib.util.module_from_spec(spec)
            install(name, mod)
            spec.loader.exec_module(mod)
            loaded[key] = mod
        return loaded


def _load_packer_and_zarr_modules():
    """Load pack_tifs_to_sparse_zarr.py and zarr_dataset.py with stubbed native vc_reader."""
    with pytest.MonkeyPatch.context() as patch:
        def install(name, module):
            patch.setitem(sys.modules, name, module)

        # Stub native C++ vc_reader and optional helpers not exercised by mapping/parser paths
        vc_reader = ModuleType("vc_reader")
        vc_reader_reader = ModuleType("vc_reader.reader")
        vc_reader_reader.ZarrGroup = object
        vc_reader_reader.ZarrReader = object
        vc_reader_reader.ZarrWriteGroup = object
        vc_reader_reader.ZarrWriter = object
        vc_reader_reader.create_group = lambda *a, **kw: None
        vc_reader_reader.open_node = lambda *a, **kw: None
        vc_reader_images = ModuleType("vc_reader.images")
        vc_reader_images.read = lambda p: np.zeros((16, 16, 16), dtype=np.uint8)
        vc_reader_transforms = ModuleType("vc_reader.transforms")
        vc_reader.reader = vc_reader_reader
        vc_reader.images = vc_reader_images
        vc_reader.transforms = vc_reader_transforms
        install("vc_reader", vc_reader)
        install("vc_reader.reader", vc_reader_reader)
        install("vc_reader.images", vc_reader_images)
        install("vc_reader.transforms", vc_reader_transforms)

        # Minimal package hierarchy for relative imports in zarr_dataset.py
        for pkg_name in (
            "vesuvius",
            "vesuvius.utils",
            "vesuvius.utils.utils",
            "vesuvius.models",
            "vesuvius.models.datasets",
            "vesuvius.models.datasets.intensity_properties",
            "vesuvius.models.augmentation",
            "vesuvius.models.augmentation.pipelines",
        ):
            install(pkg_name, ModuleType(pkg_name))
        sys.modules["vesuvius.utils.utils"].pad_or_crop_3d = None
        sys.modules["vesuvius.utils.utils"].pad_or_crop_2d = None
        sys.modules["vesuvius.models.datasets.intensity_properties"].initialize_intensity_properties = None
        sys.modules["vesuvius.models.augmentation.pipelines"].create_training_transforms = None
        sys.modules["vesuvius.models.augmentation.pipelines"].sample_seed = None

        packer_spec = importlib.util.spec_from_file_location("vesuvius.models.preprocessing.pack_tifs_to_sparse_zarr", PREPROC_FILE)
        packer_mod = importlib.util.module_from_spec(packer_spec)
        install(packer_spec.name, packer_mod)
        packer_spec.loader.exec_module(packer_mod)

        zd_spec = importlib.util.spec_from_file_location("vesuvius.models.datasets.zarr_dataset", ZARR_DATASET_FILE)
        zd_mod = importlib.util.module_from_spec(zd_spec)
        install(zd_spec.name, zd_mod)
        zd_spec.loader.exec_module(zd_mod)
        return packer_mod, zd_mod


@pytest.fixture(scope="module")
def ssl_modules():
    return _load_ssl_modules()


@pytest.fixture(scope="module")
def data_modules():
    return _load_packer_and_zarr_modules()


def _manager(policy="strict", require_source_identity=False, seed=17):
    return SimpleNamespace(
        train_batch_size=4,
        labeled_batch_size=2,
        labeled_ratio=1.0,
        num_labeled=None,
        train_num_dataloader_workers=0,
        tr_val_split=0.75,
        seed=seed,
        verbose=False,
        out_channels=2,
        uncertainty_T=2,
        external_val_policy=policy,
        require_source_identity=require_source_identity,
    )


def _run_trainer(ssl_modules, name, train_ds, val_ds, *, policy="strict", require_source_identity=False):
    cls = (
        ssl_modules[name].TrainMeanTeacher
        if name == "mean_teacher"
        else ssl_modules[name].TrainUncertaintyAwareMeanTeacher
    )
    trainer = cls(_manager(policy=policy, require_source_identity=require_source_identity), verbose=False)
    tl, vl, l_idx, v_idx = trainer._configure_dataloaders(train_ds, val_ds)
    return (
        trainer,
        list(tl.batch_sampler.primary_indices),
        list(tl.batch_sampler.secondary_indices),
        list(v_idx),
    )


# ---------------------------------------------------------------------------
# S01-S13: Synthetic source-identity fixture matrix on both trainers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["mean_teacher", "uamt"])
def test_s01_same_source_different_export_excluded_in_both_streams(ssl_modules, name):
    # 12-patch reporter topology: 8 labeled (0..7) + 4 unlabeled (8..11)
    # 2 labeled (0, 1) and 2 unlabeled (8, 9) share source bounds with external val
    shared_l0 = _patch("frame-A", ((100, 200, 300), (132, 264, 364)), is_unlabeled=False)
    shared_l1 = _patch("frame-A", ((200, 200, 300), (232, 264, 364)), is_unlabeled=False)
    shared_u0 = _patch("frame-A", ((300, 200, 300), (332, 264, 364)), is_unlabeled=True)
    shared_u1 = _patch("frame-A", ((400, 200, 300), (432, 264, 364)), is_unlabeled=True)
    train_patches = (
        [shared_l0, shared_l1]
        + _disjoint_filler("L", 6, is_unlabeled=False)
        + [shared_u0, shared_u1]
        + _disjoint_filler("U", 2, is_unlabeled=True)
    )
    val_patches = [
        _patch("frame-A", ((100, 200, 300), (132, 264, 364)), packed_pos=(999, 0, 0)),
        _patch("frame-A", ((200, 200, 300), (232, 264, 364)), packed_pos=(888, 0, 0)),
        _patch("frame-A", ((300, 200, 300), (332, 264, 364)), packed_pos=(777, 0, 0)),
        _patch("frame-A", ((400, 200, 300), (432, 264, 364)), packed_pos=(666, 0, 0)),
    ]
    tr, primary, secondary, val_idx = _run_trainer(
        ssl_modules, name, _PatchDataset("export-T", train_patches), _PatchDataset("export-V", val_patches)
    )
    assert set(primary).isdisjoint({0, 1})
    assert set(secondary).isdisjoint({8, 9})
    assert len(primary) == 6
    assert len(secondary) == 2
    assert val_idx == [0, 1, 2, 3]
    assert sorted(tr.external_val_isolation_report.excluded_labeled_indices) == [0, 1]
    assert sorted(tr.external_val_isolation_report.excluded_unlabeled_indices) == [8, 9]
    assert tr.external_val_isolation_report.is_independent_holdout is True


@pytest.mark.parametrize("name", ["mean_teacher", "uamt"])
def test_s02_partial_overlap_excluded_touching_boundary_retained(ssl_modules, name):
    overlapping = _patch("frame-A", ((100, 200, 300), (132, 264, 364)))
    touching_only = _patch("frame-A", ((148, 232, 332), (180, 296, 396)))  # touches at z=148 (zero volume)
    train_patches = [overlapping, touching_only] + _disjoint_filler("L", 3) + _disjoint_filler("U", 3, is_unlabeled=True)
    val_patches = [_patch("frame-A", ((116, 232, 332), (148, 296, 396)))]
    tr, primary, _, _ = _run_trainer(
        ssl_modules, name, _PatchDataset("export-T", train_patches), _PatchDataset("export-V", val_patches)
    )
    assert 0 not in primary
    assert 1 in primary
    assert tr.external_val_isolation_report.excluded_labeled_indices == [0]


@pytest.mark.parametrize("name", ["mean_teacher", "uamt"])
def test_s03_different_source_same_packed_key_retained(ssl_modules, name):
    train_patches = [
        _patch("frame-A", ((0, 0, 0), (32, 64, 64)), packed_pos=(0, 0, 0), volume_name="volume"),
        *_disjoint_filler("L", 3),
        *_disjoint_filler("U", 3, is_unlabeled=True),
    ]
    val_patches = [
        _patch("frame-B", ((0, 0, 0), (32, 64, 64)), packed_pos=(0, 0, 0), volume_name="volume"),
    ]
    tr, primary, _, _ = _run_trainer(
        ssl_modules, name, _PatchDataset("export-T", train_patches), _PatchDataset("export-V", val_patches)
    )
    assert 0 in primary
    assert tr.external_val_isolation_report.excluded_labeled_indices == []


@pytest.mark.parametrize("name", ["mean_teacher", "uamt"])
def test_s04_same_frame_disjoint_retained(ssl_modules, name):
    train_patches = [
        _patch("frame-A", ((0, 0, 0), (32, 64, 64))),
        *_disjoint_filler("L", 3),
        *_disjoint_filler("U", 3, is_unlabeled=True),
    ]
    val_patches = [_patch("frame-A", ((64, 128, 128), (96, 192, 192)))]
    tr, primary, _, _ = _run_trainer(
        ssl_modules, name, _PatchDataset("export-T", train_patches), _PatchDataset("export-V", val_patches)
    )
    assert 0 in primary
    assert tr.external_val_isolation_report.excluded_labeled_indices == []


@pytest.mark.parametrize("name", ["mean_teacher", "uamt"])
def test_s05_resolved_scale_transform_excludes_overlap(ssl_modules, name):
    train_patches = [
        _patch("frame-A", ((100, 200, 300), (132, 264, 364)), raw_level=0, source_scale=(1.0, 1.0, 1.0)),
        *_disjoint_filler("L", 3),
        *_disjoint_filler("U", 3, is_unlabeled=True),
    ]
    val_patches = [
        _patch("frame-A", ((50, 100, 150), (66, 132, 182)), raw_level=1, source_scale=(2.0, 2.0, 2.0)),
    ]
    tr, primary, _, _ = _run_trainer(
        ssl_modules, name, _PatchDataset("export-T", train_patches), _PatchDataset("export-V", val_patches)
    )
    assert 0 not in primary
    assert tr.external_val_isolation_report.excluded_labeled_indices == [0]


@pytest.mark.parametrize("name", ["mean_teacher", "uamt"])
@pytest.mark.parametrize(
    "bad_patch",
    [
        _patch("unknown", None),
        _patch(None, None, is_packed=True),
        _patch("frame-A", ((50, 100, 150), (66, 132, 182)), raw_level=1, source_scale=None),
    ],
)
def test_s06_unresolved_identity_or_scale_fails_closed(ssl_modules, name, bad_patch):
    train_patches = [bad_patch, *_disjoint_filler("L", 3), *_disjoint_filler("U", 3, is_unlabeled=True)]
    val_patches = [_patch("frame-A", ((100, 200, 300), (132, 264, 364)))]
    with pytest.raises(ValueError, match="unresolved source identity"):
        _run_trainer(
            ssl_modules, name, _PatchDataset("export-T", train_patches), _PatchDataset("export-V", val_patches)
        )


@pytest.mark.parametrize("name", ["mean_teacher", "uamt"])
def test_s07_s08_strict_vs_transductive_stream_policies(ssl_modules, name):
    # S07 (labeled overlap idx 0) + S08 (unlabeled overlap idx 4)
    train_patches = [
        _patch("frame-A", ((100, 200, 300), (132, 264, 364)), is_unlabeled=False),
        *_disjoint_filler("L", 3, is_unlabeled=False),
        _patch("frame-A", ((500, 200, 300), (532, 264, 364)), is_unlabeled=True),
        *_disjoint_filler("U", 3, is_unlabeled=True),
    ]
    val_patches = [
        _patch("frame-A", ((100, 200, 300), (132, 264, 364))),
        _patch("frame-A", ((500, 200, 300), (532, 264, 364))),
    ]
    # Strict: removes BOTH labeled idx 0 and unlabeled idx 4
    tr_s, pri_s, sec_s, _ = _run_trainer(
        ssl_modules, name, _PatchDataset("export-T", train_patches), _PatchDataset("export-V", val_patches), policy="strict"
    )
    assert 0 not in pri_s
    assert 4 not in sec_s
    assert tr_s.external_val_isolation_report.is_independent_holdout is True

    # Transductive: removes labeled idx 0, retains unlabeled idx 4 explicitly and marks non-independent
    tr_t, pri_t, sec_t, _ = _run_trainer(
        ssl_modules, name, _PatchDataset("export-T", train_patches), _PatchDataset("export-V", val_patches), policy="transductive"
    )
    assert 0 not in pri_t
    assert 4 in sec_t
    assert tr_t.external_val_isolation_report.transductive_unlabeled_overlap_indices == [4]
    assert tr_t.external_val_isolation_report.is_independent_holdout is False


@pytest.mark.parametrize("name", ["mean_teacher", "uamt"])
def test_s09_empty_or_insufficient_pool_after_filter_fails_with_counts(ssl_modules, name):
    # All 3 labeled patches overlap validation -> remaining=0 < required=2
    train_patches = [
        _patch("frame-A", ((100, 200, 300), (132, 264, 364)), is_unlabeled=False),
        _patch("frame-A", ((100, 200, 300), (132, 264, 364)), is_unlabeled=False),
        _patch("frame-A", ((100, 200, 300), (132, 264, 364)), is_unlabeled=False),
        *_disjoint_filler("U", 3, is_unlabeled=True),
    ]
    val_patches = [_patch("frame-A", ((100, 200, 300), (132, 264, 364)))]
    with pytest.raises(ValueError, match=r"remaining=0, required=2, excluded_labeled=3"):
        _run_trainer(
            ssl_modules, name, _PatchDataset("export-T", train_patches), _PatchDataset("export-V", val_patches)
        )


@pytest.mark.parametrize("name", ["mean_teacher", "uamt"])
def test_s10_disjoint_regression_preserves_full_pools(ssl_modules, name):
    train_patches = _disjoint_filler("frame-A", 8, is_unlabeled=False) + _disjoint_filler("frame-A", 4, is_unlabeled=True, start_idx=10)
    val_patches = _disjoint_filler("frame-B", 5, is_unlabeled=False)
    tr, primary, secondary, val_idx = _run_trainer(
        ssl_modules, name, _PatchDataset("export-T", train_patches), _PatchDataset("export-V", val_patches)
    )
    assert len(primary) == 8
    assert len(secondary) == 4
    assert val_idx == [0, 1, 2, 3, 4]
    assert tr.external_val_isolation_report.excluded_labeled_indices == []
    assert tr.external_val_isolation_report.excluded_unlabeled_indices == []


@pytest.mark.parametrize("name", ["mean_teacher", "uamt"])
def test_s11_duplicate_patch_entries_all_excluded(ssl_modules, name):
    dup = _patch("frame-A", ((100, 200, 300), (132, 264, 364)), is_unlabeled=True)
    train_patches = _disjoint_filler("L", 4) + [dup, dup] + _disjoint_filler("U", 3, is_unlabeled=True)
    val_patches = [_patch("frame-A", ((100, 200, 300), (132, 264, 364)))]
    tr, _, secondary, _ = _run_trainer(
        ssl_modules, name, _PatchDataset("export-T", train_patches), _PatchDataset("export-V", val_patches)
    )
    assert 4 not in secondary and 5 not in secondary
    assert sorted(tr.external_val_isolation_report.excluded_unlabeled_indices) == [4, 5]


@pytest.mark.parametrize("name", ["mean_teacher", "uamt"])
def test_s12_variable_actual_shape_same_origin(ssl_modules, name):
    # Train uses actual 172^3 shape, val uses 236^3 shape from same origin
    train_patches = [
        _patch("frame-A", bounds=None, origin=(0, 0, 0), shape=(172, 172, 172)),
        _patch("frame-A", bounds=None, origin=(236, 0, 0), shape=(172, 172, 172)),  # disjoint (starts at 236)
        *_disjoint_filler("L", 2),
        *_disjoint_filler("U", 3, is_unlabeled=True),
    ]
    val_patches = [_patch("frame-A", bounds=None, origin=(0, 0, 0), shape=(236, 236, 236))]
    tr, primary, _, _ = _run_trainer(
        ssl_modules, name, _PatchDataset("export-T", train_patches), _PatchDataset("export-V", val_patches)
    )
    assert 0 not in primary
    assert 1 in primary  # proves 236^3 was used, NOT a hardcoded 300^3!
    assert tr.external_val_isolation_report.excluded_labeled_indices == [0]


@pytest.mark.parametrize("name", ["mean_teacher", "uamt"])
def test_s13_position_list_vs_tuple_normalization(ssl_modules, name):
    train_patches = [
        _patch("frame-A", [[1, 2, 3], [5, 6, 7]], packed_pos=[1, 2, 3]),
        *_disjoint_filler("L", 3),
        *_disjoint_filler("U", 3, is_unlabeled=True),
    ]
    val_patches = [_patch("frame-A", ((1, 2, 3), (5, 6, 7)), packed_pos=(1, 2, 3))]
    tr, primary, _, _ = _run_trainer(
        ssl_modules, name, _PatchDataset("export-T", train_patches), _PatchDataset("export-V", val_patches)
    )
    assert 0 not in primary
    assert tr.external_val_isolation_report.excluded_labeled_indices == [0]


# ---------------------------------------------------------------------------
# I01-I04 + end-to-end packer -> samples_mapping.json -> ZarrDataset -> trainers
# ---------------------------------------------------------------------------


def test_i01_parse_vesuvius_filename_handles_nnunet_channel_suffix(data_modules):
    packer, _ = data_modules
    assert packer.parse_vesuvius_filename("s1_z10240_y2560_x2560.tif") == {
        "segment": "s1",
        "z": 10240,
        "y": 2560,
        "x": 2560,
    }
    assert packer.parse_vesuvius_filename("s1_z10240_y2560_x2560_0000.tif") == {
        "segment": "s1",
        "z": 10240,
        "y": 2560,
        "x": 2560,
        "channel": "0000",
    }
    assert packer.parse_vesuvius_filename("unrelated_patch.tif") is None


def test_i01_i03_process_single_sample_channel_pairing_and_empty_mask(data_modules, tmp_path, monkeypatch):
    packer, _ = data_modules
    img_dir = tmp_path / "images"
    lbl_dir = tmp_path / "labels"
    img_dir.mkdir()
    lbl_dir.mkdir()
    img_path = img_dir / "s1_z10240_y2560_x2560_0000.tif"
    lbl_path = lbl_dir / "s1_z10240_y2560_x2560.tif"  # raw nnU-Net label without _0000
    img_path.write_bytes(b"")
    lbl_path.write_bytes(b"")

    arrays = {
        str(img_path): np.ones((172, 172, 172), dtype=np.uint8),
        str(lbl_path): np.zeros((172, 172, 172), dtype=np.uint8),  # I03: all-zero -> unlabeled
    }
    monkeypatch.setattr(packer.images, "read", lambda p: arrays[p])

    info = packer._process_single_sample(0, img_path, lbl_dir, {"s1_z10240_y2560_x2560": "train"})
    assert info is not None
    assert info.label_path == lbl_path
    assert info.original_coords == {"segment": "s1", "z": 10240, "y": 2560, "x": 2560, "channel": "0000"}
    assert info.shape == (172, 172, 172)
    assert info.has_labels is False
    assert info.split == "train"


@pytest.mark.parametrize("name", ["mean_teacher", "uamt"])
def test_end_to_end_mapping_to_zarr_dataset_to_trainers(ssl_modules, data_modules, tmp_path, name):
    """Exercise ZarrDataset._load_from_mapping directly into both semi-supervised trainers."""
    _, zd_mod = data_modules

    def build_dataset(subdir, samples):
        root = tmp_path / subdir
        root.mkdir()
        for s in samples:
            s.setdefault("original_shape", list(s.get("sample_shape", [172, 172, 172])))
        mapping = {
            "source": {"path": str(root), "num_samples": len(samples)},
            "target_name": "ink",
            "layout": {"sample_shape": [172, 172, 172], "gap_size": 32},
            "samples": samples,
        }
        (root / "samples_mapping.json").write_text(json.dumps(mapping))

        ds = zd_mod.ZarrDataset.__new__(zd_mod.ZarrDataset)
        ds.data_path = root
        ds.patch_size = (128, 128, 128)
        ds.target_names = ["ink"]
        ds.is_2d = False
        ds.allow_gap_extension = True
        ds.ome_zarr_resolution = 0
        ds._volumes = [SimpleNamespace(volume_id="volume", has_labels=True)]
        ds._patches = []
        ds._n_labeled_fg = 0
        ds._n_unlabeled_fg = 0
        ds._is_packed_mapping = False
        ds._load_from_mapping(root / "samples_mapping.json")
        return ds

    train_samples = [
        # Overlapping labeled sample (even with _0000 filename and omitted original_coords!)
        {"index": 0, "filename": "s1_z1000_y0_x0_0000.tif", "zarr_position": [0, 0, 0], "sample_shape": [172, 172, 172], "has_labels": True},
        # Disjoint labeled samples
        {"index": 1, "filename": "s1_z2000_y0_x0_0000.tif", "zarr_position": [256, 0, 0], "sample_shape": [172, 172, 172], "has_labels": True},
        {"index": 2, "filename": "s4_z0_y0_x0_0000.tif", "zarr_position": [512, 0, 0], "sample_shape": [172, 172, 172], "has_labels": True},
        # Overlapping unlabeled sample
        {"index": 3, "filename": "s1_z3000_y0_x0_0000.tif", "zarr_position": [768, 0, 0], "sample_shape": [172, 172, 172], "has_labels": False},
        # Disjoint unlabeled samples
        {"index": 4, "filename": "s5_z0_y0_x0_0000.tif", "zarr_position": [1024, 0, 0], "sample_shape": [172, 172, 172], "has_labels": False},
        {"index": 5, "filename": "s5_z500_y0_x0_0000.tif", "zarr_position": [1280, 0, 0], "sample_shape": [172, 172, 172], "has_labels": False},
    ]
    # External val export reuses packed position [0, 0, 0] for s1_z1000 and [256, 0, 0] for s1_z3000
    val_samples = [
        {"index": 0, "filename": "s1_z1000_y0_x0_0000.tif", "zarr_position": [0, 0, 0], "sample_shape": [172, 172, 172], "has_labels": True},
        {"index": 1, "filename": "s1_z3000_y0_x0_0000.tif", "zarr_position": [256, 0, 0], "sample_shape": [172, 172, 172], "has_labels": True},
    ]

    train_ds = build_dataset("export_train", train_samples)
    val_ds = build_dataset("export_val", val_samples)

    # Verify PatchInfo propagated source identity and clipped gap padding to sample_shape (172)
    assert all(p.is_packed for p in train_ds.valid_patches)
    assert all(p.source_frame_id is not None and p.source_bounds is not None for p in train_ds.valid_patches)
    s0_patches = [p for p in train_ds.valid_patches if p.source_filename == "s1_z1000_y0_x0_0000.tif"]
    assert all(p.source_bounds[1][0] <= 1172.0 for p in s0_patches)

    tr, primary, secondary, _ = _run_trainer(ssl_modules, name, train_ds, val_ds, policy="strict")
    kept_labeled_files = {train_ds.valid_patches[i].source_filename for i in primary}
    kept_unlabeled_files = {train_ds.valid_patches[i].source_filename for i in secondary}
    assert "s1_z1000_y0_x0_0000.tif" not in kept_labeled_files
    assert "s1_z3000_y0_x0_0000.tif" not in kept_unlabeled_files
    # Disjoint sample s4_z0_y0_x0 must be retained!
    assert "s4_z0_y0_x0_0000.tif" in kept_labeled_files
    assert "s5_z0_y0_x0_0000.tif" in kept_unlabeled_files
    assert len(tr.external_val_isolation_report.excluded_labeled_indices) > 0
    assert len(tr.external_val_isolation_report.excluded_unlabeled_indices) > 0


# ---------------------------------------------------------------------------
# BaseTrainer._configure_dataloaders external validation unification tests
# ---------------------------------------------------------------------------


def _extract_base_trainer_configure(sampler_mod):
    """Compile BaseTrainer._configure_dataloaders cleanly without heavy optional deps."""
    import ast
    from torch.utils.data import (
        DataLoader,
        DistributedSampler,
        RandomSampler,
        Subset,
        SubsetRandomSampler,
        WeightedRandomSampler,
    )

    train_file = VILLA_ROOT / "src/vesuvius/models/training/train.py"
    src = train_file.read_text()
    tree = ast.parse(src)
    bt_cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "BaseTrainer")
    cfg_fn = next(n for n in bt_cls.body if isinstance(n, ast.FunctionDef) and n.name == "_configure_dataloaders")
    mod_ast = ast.Module(body=[cfg_fn], type_ignores=[])
    ast.fix_missing_locations(mod_ast)
    ns = {
        "np": np,
        "torch": torch,
        "DataLoader": DataLoader,
        "DistributedSampler": DistributedSampler,
        "RandomSampler": RandomSampler,
        "Subset": Subset,
        "SubsetRandomSampler": SubsetRandomSampler,
        "WeightedRandomSampler": WeightedRandomSampler,
    }
    exec(compile(mod_ast, str(train_file), "exec"), ns)
    return ns["_configure_dataloaders"]


def _run_base_trainer_configure(ssl_modules, train_ds, val_ds, monkeypatch):
    configure_fn = _extract_base_trainer_configure(ssl_modules["sampler"])
    # Ensure lazy import inside BaseTrainer._configure_dataloaders resolves our candidate sampler
    pkg_name = "vesuvius.models.training.trainers.semi_supervised.two_stream_batch_sampler"
    monkeypatch.setitem(sys.modules, pkg_name, ssl_modules["sampler"])
    trainer = SimpleNamespace(
        mgr=SimpleNamespace(
            train_batch_size=2,
            train_num_dataloader_workers=0,
            tr_val_split=0.75,
            seed=17,
            verbose=False,
            bg_to_fg_ratio=0.5,
        ),
        device=torch.device("cpu"),
        is_distributed=False,
        world_size=1,
        rank=0,
    )
    train_loader, val_loader, train_indices, val_indices = configure_fn(trainer, train_ds, val_ds)
    return trainer, list(train_indices), list(val_indices)


def test_base_trainer_excludes_cross_export_overlap_and_retains_packed_collision(ssl_modules, monkeypatch):
    # Patch 0: SAME source as val (different packed pos) -> MUST exclude (fixes false-negative leakage)
    # Patch 1: DIFFERENT source frame with SAME packed key ('volume', (0,0,0)) -> MUST retain (fixes false-positive exclusion)
    # Patch 2: Partial spatial overlap with val -> MUST exclude
    # Patch 3: Touching boundary (zero volume) -> MUST retain
    train_patches = [
        _patch("frame-A", ((100, 200, 300), (132, 264, 364)), packed_pos=(512, 0, 0)),
        _patch("frame-B", ((0, 0, 0), (32, 64, 64)), packed_pos=(0, 0, 0), volume_name="volume"),
        _patch("frame-A", ((116, 232, 332), (148, 296, 396)), packed_pos=(1024, 0, 0)),
        _patch("frame-A", ((132, 200, 300), (164, 264, 364)), packed_pos=(1536, 0, 0)),
    ]
    val_patches = [
        _patch("frame-A", ((100, 200, 300), (132, 264, 364)), packed_pos=(0, 0, 0), volume_name="volume"),
    ]
    train_ds = _PatchDataset("export-T", train_patches)
    train_ds.n_fg = 3
    val_ds = _PatchDataset("export-V", val_patches)

    trainer, train_idx, val_idx = _run_base_trainer_configure(ssl_modules, train_ds, val_ds, monkeypatch)
    assert train_idx == [1, 3]
    assert val_idx == [0]
    assert trainer.external_val_isolation_report.excluded_labeled_indices == [0, 2]
    assert trainer.external_val_isolation_report.is_independent_holdout is True


def test_base_trainer_fails_closed_on_unresolved_identity_and_empty_pool(ssl_modules, monkeypatch):
    bad_train = _PatchDataset("export-T", [_patch(None, None, is_packed=True)])
    val_ds = _PatchDataset("export-V", [_patch("frame-A", ((0, 0, 0), (32, 64, 64)))])
    with pytest.raises(ValueError, match="unresolved source identity"):
        _run_base_trainer_configure(ssl_modules, bad_train, val_ds, monkeypatch)

    all_overlap = _PatchDataset("export-T", [_patch("frame-A", ((0, 0, 0), (32, 64, 64)))])
    with pytest.raises(ValueError, match=r"remaining=0, required=1, excluded_labeled=1"):
        _run_base_trainer_configure(ssl_modules, all_overlap, val_ds, monkeypatch)


# ---------------------------------------------------------------------------
# Adversarial edge-case & scalability regressions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["mean_teacher", "uamt"])
def test_num_labeled_filters_overlap_before_subsampling(ssl_modules, name):
    """Overlap filtering must run before num_labeled/labeled_ratio truncation."""
    overlapping = [_patch("frame-A", ((i * 50, 0, 0), (i * 50 + 32, 64, 64))) for i in range(6)]
    disjoint_l = _disjoint_filler("L", 6, is_unlabeled=False)
    disjoint_u = _disjoint_filler("U", 4, is_unlabeled=True)
    train_ds = _PatchDataset("export-T", overlapping + disjoint_l + disjoint_u)
    val_ds = _PatchDataset("export-V", overlapping)

    cls = (
        ssl_modules[name].TrainMeanTeacher
        if name == "mean_teacher"
        else ssl_modules[name].TrainUncertaintyAwareMeanTeacher
    )
    mgr = _manager(policy="strict", seed=17)
    mgr.num_labeled = 4
    trainer = cls(mgr, verbose=False)
    tl, _, _, _ = trainer._configure_dataloaders(train_ds, val_ds)
    primary = list(tl.batch_sampler.primary_indices)
    assert len(primary) == 4
    assert set(primary).isdisjoint(set(range(6)))
    assert len(trainer.external_val_isolation_report.excluded_labeled_indices) == 6


def test_same_data_path_handles_path_vs_str_and_trailing_slash(ssl_modules, tmp_path):
    is_same = ssl_modules["sampler"].is_same_data_path
    d = tmp_path / "scroll_export"
    d.mkdir()
    assert is_same(d, str(d) + "/") is True
    assert is_same("shared", Path("shared")) is True
    assert is_same("train-a", "val-b") is False

    # Path vs str pointing to same directory must trigger internal split, not external-val
    ds_a = _PatchDataset(d, _disjoint_filler("L", 8) + _disjoint_filler("U", 4, is_unlabeled=True))
    ds_b = _PatchDataset(str(d) + "/", _disjoint_filler("L", 8) + _disjoint_filler("U", 4, is_unlabeled=True))
    tr, primary, _, val_idx = _run_trainer(ssl_modules, "mean_teacher", ds_a, ds_b)
    assert tr.external_val_isolation_report is None
    assert len(primary) == 6
    assert len(val_idx) == 2


def test_non_packed_same_level_resolution_one_allowed_cross_level_blocked(ssl_modules):
    flt = ssl_modules["sampler"].filter_external_val_overlap

    # Non-packed direct OME-Zarr datasets both at level 1 -> allowed and accurately filtered
    tr_patches = [
        _patch(None, None, is_packed=False, volume_name="scroll1", packed_pos=(0, 0, 0), raw_level=1),
        _patch(None, None, is_packed=False, volume_name="scroll1", packed_pos=(100, 0, 0), raw_level=1),
    ]
    val_patches = [
        _patch(None, None, is_packed=False, volume_name="scroll1", packed_pos=(0, 0, 0), raw_level=1),
    ]
    tr_ds = _PatchDataset("direct-T", tr_patches, is_packed_mapping=False, ome_zarr_resolution=1)
    val_ds = _PatchDataset("direct-V", val_patches, is_packed_mapping=False, ome_zarr_resolution=1)
    rep = flt(tr_ds, val_ds, [0, 1], [], min_labeled=1, min_unlabeled=0)
    assert rep.kept_labeled_indices == [1]
    assert rep.excluded_labeled_indices == [0]

    # Cross-level (train level 0 vs val level 1) without explicit source_scale -> fails closed
    tr_l0 = _PatchDataset(
        "direct-T",
        [_patch(None, None, is_packed=False, volume_name="scroll1", packed_pos=(0, 0, 0), raw_level=0)],
        is_packed_mapping=False,
        ome_zarr_resolution=0,
    )
    with pytest.raises(ValueError, match="cross-level comparison"):
        flt(tr_l0, val_ds, [0], [], min_labeled=1, min_unlabeled=0)


def test_large_scale_overlap_filter_is_fast(ssl_modules):
    import time

    flt = ssl_modules["sampler"].filter_external_val_overlap
    # 10,000 train patches vs 2,000 val patches in same frame; every 5th train patch overlaps
    train_patches = [
        _patch("scroll-1", ((i * 100, 0, 0), (i * 100 + 32, 64, 64)))
        for i in range(10_000)
    ]
    val_patches = [
        _patch("scroll-1", ((i * 500, 0, 0), (i * 500 + 32, 64, 64)))
        for i in range(2_000)
    ]
    tr_ds = _PatchDataset("big-T", train_patches)
    val_ds = _PatchDataset("big-V", val_patches)

    t0 = time.perf_counter()
    rep = flt(tr_ds, val_ds, list(range(10_000)), [], min_labeled=1, min_unlabeled=0)
    elapsed = time.perf_counter() - t0
    assert len(rep.excluded_labeled_indices) == 2_000
    assert len(rep.kept_labeled_indices) == 8_000
    assert elapsed < 2.0, f"Overlap filter too slow: {elapsed:.2f}s"


def test_ome_tif_double_suffix_and_scaled_sample_source_bounds(data_modules, tmp_path):
    packer, zd_mod = data_modules
    assert packer.parse_vesuvius_filename("s1_z10240_y2560_x2560_0000.ome.tif") == {
        "segment": "s1",
        "z": 10240,
        "y": 2560,
        "x": 2560,
        "channel": "0000",
    }

    # Pre-scaled sample_info['source_bounds'] spanning 2x sample_shape (200 -> 400 canonical units)
    root = tmp_path / "scaled_export"
    root.mkdir()
    mapping = {
        "source": {"path": str(root), "num_samples": 1},
        "target_name": "ink",
        "layout": {"sample_shape": [200, 200, 200], "gap_size": 0},
        "samples": [
            {
                "index": 0,
                "filename": "s1_z0_y0_x0_0000.ome.tif",
                "zarr_position": [0, 0, 0],
                "sample_shape": [200, 200, 200],
                "source_frame_id": "scroll-1-canonical",
                "source_bounds": [[1000.0, 2000.0, 3000.0], [1400.0, 2400.0, 3400.0]],
                "has_labels": True,
            }
        ],
    }
    (root / "samples_mapping.json").write_text(json.dumps(mapping))
    ds = zd_mod.ZarrDataset.__new__(zd_mod.ZarrDataset)
    ds.data_path = root
    ds.patch_size = (100, 100, 100)
    ds.target_names = ["ink"]
    ds.is_2d = False
    ds.allow_gap_extension = False
    ds.ome_zarr_resolution = 0
    ds._volumes = [SimpleNamespace(volume_id="volume", has_labels=True)]
    ds._patches = []
    ds._n_labeled_fg = 0
    ds._n_unlabeled_fg = 0
    ds._is_packed_mapping = False
    ds._load_from_mapping(root / "samples_mapping.json")

    # 100-voxel sub-patch inside 200-voxel sample spanning 400 canonical units => 200 canonical units
    p0 = ds.valid_patches[0]
    assert p0.source_bounds == ((1000.0, 2000.0, 3000.0), (1200.0, 2200.0, 3200.0))


def _make_mapping_dataset(
    zd_mod,
    root: Path,
    mapping: dict,
    *,
    patch_size=(16, 16, 16),
    is_2d: bool = False,
    ome_zarr_resolution: int = 0,
    spatial_shape=(64, 64, 64),
):
    root.mkdir(parents=True, exist_ok=True)
    (root / "samples_mapping.json").write_text(json.dumps(mapping))
    ds = zd_mod.ZarrDataset.__new__(zd_mod.ZarrDataset)
    ds.data_path = root
    ds.patch_size = patch_size
    ds.target_names = ["ink"]
    ds.is_2d = is_2d
    ds.allow_gap_extension = False
    ds.ome_zarr_resolution = ome_zarr_resolution
    ds.skip_patch_validation = True
    ds.cache_enabled = False
    ds.cache_dir = root / ".patches_cache"
    ds._volumes = [
        SimpleNamespace(
            volume_id="volume",
            has_labels=True,
            spatial_shape=spatial_shape,
            label_arrays={"ink": None},
        )
    ]
    ds._patches = []
    ds._n_labeled_fg = 0
    ds._n_unlabeled_fg = 0
    ds._is_packed_mapping = False
    ds._invalid_packed_mapping_reason = None
    ds._load_from_mapping(root / "samples_mapping.json")
    return ds


def test_explicit_source_bounds_with_source_scale_not_double_scaled(
    data_modules, ssl_modules, tmp_path
):
    _, zd_mod = data_modules
    sampler = ssl_modules["sampler"]

    # Explicit source_bounds are already in canonical full-res units; source_scale=2.0
    # must NOT be applied a second time (both source raw_level=0 and pre-downsampled raw_level=1
    # packed into level-0 sparse zarr).
    for raw_level in (0, 1):
        mapping = {
            "source": {
                "path": str(tmp_path),
                "num_samples": 1,
                "source_frame_id": "scroll-1",
                "source_scale": 2.0,
            },
            "target_name": "ink",
            "layout": {"sample_shape": [200, 200, 200], "gap_size": 0},
            "samples": [
                {
                    "index": 0,
                    "filename": "s1_z0_y0_x0.tif",
                    "zarr_position": [0, 0, 0],
                    "sample_shape": [200, 200, 200],
                    "original_shape": [200, 200, 200],
                    "raw_level": raw_level,
                    "source_bounds": [[1000.0, 2000.0, 3000.0], [1400.0, 2400.0, 3400.0]],
                    "has_labels": True,
                }
            ],
        }
        tr_ds = _make_mapping_dataset(
            zd_mod,
            tmp_path / f"scaled_l{raw_level}",
            mapping,
            patch_size=(100, 100, 100),
            ome_zarr_resolution=0,
        )
        assert len(tr_ds.valid_patches) == 8
        p0 = tr_ds.valid_patches[0]
        assert p0.source_bounds_are_canonical is True
        region0 = sampler.extract_patch_source_region(p0, dataset=tr_ds)
        assert region0.bounds == ((1000.0, 2000.0, 3000.0), (1200.0, 2200.0, 3200.0))
        assert region0.has_explicit_scale is True

        # Full-res external validation at [1000..1128, 2000..2128, 3000..3128] overlaps p0 only
        val_ds = _PatchDataset(
            "fullres-V",
            [
                _patch(
                    "scroll-1",
                    ((1000.0, 2000.0, 3000.0), (1128.0, 2128.0, 3128.0)),
                    raw_level=0,
                    source_scale=None,
                )
            ],
        )
        rep = sampler.filter_external_val_overlap(
            tr_ds, val_ds, list(range(len(tr_ds.valid_patches))), [], min_labeled=1, min_unlabeled=0
        )
        assert rep.excluded_labeled_indices == [0]
        assert len(rep.kept_labeled_indices) == 7


def test_resized_packed_samples_preserve_original_extent_and_interpolation_support(
    data_modules, ssl_modules, tmp_path
):
    packer, zd_mod = data_modules
    sampler = ssl_modules["sampler"]

    # 1. Packer saves original_shape whenever a sample is resized (32^3 -> 16^3 downsample)
    s_down = packer.SampleInfo(
        index=0,
        filename="scroll1_z0_y0_x0.tif",
        image_path=tmp_path / "img.tif",
        label_path=tmp_path / "lbl.tif",
        original_coords=packer.parse_vesuvius_filename("scroll1_z0_y0_x0.tif"),
        split="train",
        shape=(16, 16, 16),
        original_shape=(32, 32, 32),
        has_labels=True,
        labeled_ratio=0.5,
    )
    layout_down = packer.calculate_layout(1, (16, 16, 16), gap=0, chunk_size=16)
    down_dir = tmp_path / "down_export"
    down_dir.mkdir()
    packer.save_mapping(down_dir, [s_down], layout_down, tmp_path, "ink", num_levels=1)
    saved = json.loads((down_dir / "samples_mapping.json").read_text())
    assert saved["samples"][0]["original_shape"] == [32, 32, 32]

    ds_down = _make_mapping_dataset(
        zd_mod, down_dir, saved, patch_size=(16, 16, 16), spatial_shape=(16, 16, 16)
    )
    assert ds_down.valid_patches[0].source_bounds == ((0.0, 0.0, 0.0), (32.0, 32.0, 32.0))
    val_down = _PatchDataset(
        "V-down", [_patch("scroll1", ((24.0, 24.0, 24.0), (40.0, 40.0, 40.0)))]
    )
    rep_down = sampler.filter_external_val_overlap(
        ds_down, val_down, [0], [], min_labeled=0, min_unlabeled=0
    )
    assert rep_down.excluded_labeled_indices == [0]

    # 2. 16^3 -> 32^3 upsample: packed [0, 16) uses scipy.ndimage.zoom(order=1) at
    #    15 * 15 / 31 = 7.258 -> interpolates source voxel 8, so support is [0, 9)
    #    and MUST overlap val [8, 16). Packed [16, 32) interpolates voxel 7 -> [7, 16).
    up_mapping = {
        "source": {"path": str(tmp_path), "num_samples": 1},
        "target_name": "ink",
        "layout": {"sample_shape": [32, 32, 32], "gap_size": 0},
        "samples": [
            {
                "index": 0,
                "filename": "scroll1_z0_y0_x0.tif",
                "zarr_position": [0, 0, 0],
                "sample_shape": [32, 32, 32],
                "original_shape": [16, 16, 16],
                "has_labels": True,
            }
        ],
    }
    ds_up = _make_mapping_dataset(
        zd_mod, tmp_path / "up_export", up_mapping, patch_size=(16, 16, 16), spatial_shape=(32, 32, 32)
    )
    p_first = ds_up.valid_patches[0]  # packed [0, 16)^3
    p_last = ds_up.valid_patches[-1]  # packed [16, 32)^3
    assert p_first.source_bounds == ((0.0, 0.0, 0.0), (9.0, 9.0, 9.0))
    assert p_last.source_bounds == ((7.0, 7.0, 7.0), (16.0, 16.0, 16.0))

    val_hi = _PatchDataset("V-up-hi", [_patch("scroll1", ((8.0, 8.0, 8.0), (16.0, 16.0, 16.0)))])
    rep_hi = sampler.filter_external_val_overlap(
        ds_up, val_hi, [0], [], min_labeled=0, min_unlabeled=0
    )
    assert rep_hi.excluded_labeled_indices == [0]

    # 3. Explicit source_bounds upsampled without original_shape still covers [0, 9)
    up_explicit = {
        "source": {"path": str(tmp_path), "num_samples": 1},
        "target_name": "ink",
        "layout": {"sample_shape": [32, 32, 32], "gap_size": 0},
        "samples": [
            {
                "index": 0,
                "filename": "img_up.tif",
                "zarr_position": [0, 0, 0],
                "sample_shape": [32, 32, 32],
                "source_frame_id": "scroll1",
                "source_bounds": [[0.0, 0.0, 0.0], [16.0, 16.0, 16.0]],
                "has_labels": True,
            }
        ],
    }
    ds_up_exp = _make_mapping_dataset(
        zd_mod,
        tmp_path / "up_explicit",
        up_explicit,
        patch_size=(16, 16, 16),
        spatial_shape=(32, 32, 32),
    )
    assert ds_up_exp.valid_patches[0].source_bounds == ((0.0, 0.0, 0.0), (9.0, 9.0, 9.0))

    # 4. Unresized 1:1 export stays exact without spurious boundary expansion
    exact_mapping = {
        "source": {"path": str(tmp_path), "num_samples": 1},
        "target_name": "ink",
        "layout": {"sample_shape": [32, 32, 32], "gap_size": 0},
        "samples": [
            {
                "index": 0,
                "filename": "scroll1_z0_y0_x0.tif",
                "zarr_position": [0, 0, 0],
                "sample_shape": [32, 32, 32],
                "has_labels": True,
            }
        ],
    }
    ds_exact = _make_mapping_dataset(
        zd_mod, tmp_path / "exact_export", exact_mapping, patch_size=(16, 16, 16), spatial_shape=(32, 32, 32)
    )
    assert ds_exact.valid_patches[0].source_bounds == ((0.0, 0.0, 0.0), (16.0, 16.0, 16.0))


def test_packed_2d_slices_preserve_z_plane_identity_and_2d_scale(
    data_modules, ssl_modules, tmp_path
):
    _, zd_mod = data_modules
    sampler = ssl_modules["sampler"]

    train_mapping = {
        "source": {"path": str(tmp_path), "num_samples": 3},
        "target_name": "ink",
        "layout": {"type": "2d_grid", "sample_shape": [32, 32], "gap_size": 0},
        "samples": [
            {
                "index": 0,
                "filename": "scroll1_z0_y0_x0.tif",
                "zarr_position": [0, 0],
                "sample_shape": [32, 32],
                "original_shape": [32, 32],
                "has_labels": True,
            },
            {
                "index": 1,
                "filename": "scroll1_z1_y0_x0.tif",
                "zarr_position": [0, 32],
                "sample_shape": [32, 32],
                "original_shape": [32, 32],
                "has_labels": True,
            },
            {
                "index": 2,
                "filename": "scroll1_z8_y16_x0.tif",
                "zarr_position": [32, 0],
                "sample_shape": [32, 32],
                "original_shape": [32, 32],
                "has_labels": True,
            },
        ],
    }
    val_mapping = {
        "source": {"path": str(tmp_path), "num_samples": 1, "source_scale": [1.0, 1.0]},
        "target_name": "ink",
        "layout": {"type": "2d_grid", "sample_shape": [32, 32], "gap_size": 0},
        "samples": [
            {
                "index": 0,
                "filename": "scroll1_z8_y0_x0.tif",
                "zarr_position": [0, 0],
                "sample_shape": [32, 32],
                "original_shape": [32, 32],
                "has_labels": True,
            }
        ],
    }
    tr_ds = _make_mapping_dataset(
        zd_mod,
        tmp_path / "tr_2d",
        train_mapping,
        patch_size=(32, 32),
        is_2d=True,
        spatial_shape=(64, 64),
    )
    val_ds = _make_mapping_dataset(
        zd_mod,
        tmp_path / "val_2d",
        val_mapping,
        patch_size=(32, 32),
        is_2d=True,
        spatial_shape=(32, 32),
    )
    assert [p.source_frame_id for p in tr_ds.valid_patches] == ["scroll1", "scroll1", "scroll1"]
    assert [p.source_bounds for p in tr_ds.valid_patches] == [
        ((0.0, 0.0, 0.0), (1.0, 32.0, 32.0)),
        ((1.0, 0.0, 0.0), (2.0, 32.0, 32.0)),
        ((8.0, 16.0, 0.0), (9.0, 48.0, 32.0)),
    ]
    assert val_ds.valid_patches[0].source_frame_id == "scroll1"
    assert val_ds.valid_patches[0].source_bounds == ((8.0, 0.0, 0.0), (9.0, 32.0, 32.0))

    # z=0 and z=1 stay kept; same-plane overlapping z=8 crop (y=16..48 vs y=0..32) is excluded!
    rep = sampler.filter_external_val_overlap(
        tr_ds, val_ds, [0, 1, 2], [], min_labeled=1, min_unlabeled=0
    )
    assert rep.kept_labeled_indices == [0, 1]
    assert rep.excluded_labeled_indices == [2]

    # Disjoint crop on same plane z=8 with 2D identity source_scale=(1.0, 1.0) on val side is kept
    disjoint_same_plane = {
        "source": {"path": str(tmp_path), "num_samples": 1},
        "target_name": "ink",
        "layout": {"type": "2d_grid", "sample_shape": [32, 32], "gap_size": 0},
        "samples": [
            {
                "index": 0,
                "filename": "scroll1_z8_y32_x0.tif",
                "zarr_position": [0, 0],
                "sample_shape": [32, 32],
                "original_shape": [32, 32],
                "has_labels": True,
            }
        ],
    }
    tr_disjoint = _make_mapping_dataset(
        zd_mod,
        tmp_path / "tr_2d_disjoint",
        disjoint_same_plane,
        patch_size=(32, 32),
        is_2d=True,
        spatial_shape=(32, 32),
    )
    rep_disjoint = sampler.filter_external_val_overlap(
        tr_disjoint, val_ds, [0], [], min_labeled=1, min_unlabeled=0
    )
    assert rep_disjoint.kept_labeled_indices == [0]


def test_empty_or_corrupt_samples_mapping_fails_closed_in_strict_validation(
    data_modules, ssl_modules, tmp_path
):
    _, zd_mod = data_modules
    sampler = ssl_modules["sampler"]

    for name, raw_text in (("empty_obj", "{}"), ("corrupt_json", "{not valid json")):
        root = tmp_path / name
        root.mkdir()
        (root / "samples_mapping.json").write_text(raw_text)
        ds = zd_mod.ZarrDataset.__new__(zd_mod.ZarrDataset)
        ds.data_path = root
        ds.patch_size = (16, 16, 16)
        ds.target_names = ["ink"]
        ds.is_2d = False
        ds.allow_gap_extension = False
        ds.ome_zarr_resolution = 0
        ds.skip_patch_validation = True
        ds.cache_enabled = False
        ds.cache_dir = root / ".patches_cache"
        ds._volumes = [
            SimpleNamespace(
                volume_id="volume",
                has_labels=True,
                spatial_shape=(32, 32, 32),
                label_arrays={"ink": None},
            )
        ]
        ds._patches = []
        ds._n_labeled_fg = 0
        ds._n_unlabeled_fg = 0
        ds._is_packed_mapping = False
        ds._invalid_packed_mapping_reason = None
        ds._load_from_mapping(root / "samples_mapping.json")

        # Ordinary dataset fallback still enumerates patches, but keeps packed status
        assert len(ds.valid_patches) > 0
        assert ds._is_packed_mapping is True
        assert ds._invalid_packed_mapping_reason is not None
        assert all(p.is_packed for p in ds.valid_patches)

        # Strict external validation MUST fail closed instead of falling back to frame 'volume'
        val_ds = _PatchDataset("V", [_patch("scroll1", ((0, 0, 0), (16, 16, 16)))])
        with pytest.raises(ValueError, match="invalid packed samples_mapping.json"):
            sampler.filter_external_val_overlap(
                ds, val_ds, [0], [], min_labeled=1, min_unlabeled=0
            )


def test_plain_non_coordinate_filenames_fail_closed_with_recovery_instructions(
    data_modules, ssl_modules, tmp_path
):
    _, zd_mod = data_modules
    sampler = ssl_modules["sampler"]
    val_ds = _PatchDataset("V", [_patch("scroll1", ((0, 0, 0), (16, 16, 16)))])

    # Case 1: Plain filename with neither source_frame_id nor source_bounds
    plain_mapping = {
        "source": {"path": str(tmp_path), "num_samples": 1},
        "target_name": "ink",
        "layout": {"sample_shape": [16, 16, 16], "gap_size": 0},
        "samples": [
            {
                "index": 0,
                "filename": "training-labeled.tif",
                "zarr_position": [0, 0, 0],
                "sample_shape": [16, 16, 16],
                "has_labels": True,
            }
        ],
    }
    tr_plain = _make_mapping_dataset(
        zd_mod, tmp_path / "plain_no_meta", plain_mapping, patch_size=(16, 16, 16)
    )
    with pytest.raises(ValueError) as exc_info:
        sampler.filter_external_val_overlap(
            tr_plain, val_ds, [0], [], min_labeled=1, min_unlabeled=0
        )
    msg = str(exc_info.value)
    assert "training-labeled.tif" in msg
    assert "source_frame_id" in msg
    assert "source_bounds" in msg
    assert "samples_mapping.json" in msg

    # Case 2: Plain filename with source_frame_id set, still missing source_bounds
    frame_only = {
        "source": {"path": str(tmp_path), "num_samples": 1, "source_frame_id": "scroll1"},
        "target_name": "ink",
        "layout": {"sample_shape": [16, 16, 16], "gap_size": 0},
        "samples": [
            {
                "index": 0,
                "filename": "img_001.tif",
                "zarr_position": [0, 0, 0],
                "sample_shape": [16, 16, 16],
                "has_labels": True,
            }
        ],
    }
    tr_frame_only = _make_mapping_dataset(
        zd_mod, tmp_path / "plain_frame_only", frame_only, patch_size=(16, 16, 16)
    )
    with pytest.raises(ValueError) as exc_info2:
        sampler.filter_external_val_overlap(
            tr_frame_only, val_ds, [0], [], min_labeled=1, min_unlabeled=0
        )
    msg2 = str(exc_info2.value)
    assert "img_001.tif" in msg2
    assert "source_bounds" in msg2
    assert "samples_mapping.json" in msg2

    # Case 3: Supplying trusted source_frame_id + source_bounds + original_shape recovers cleanly
    recovered = {
        "source": {"path": str(tmp_path), "num_samples": 1, "source_frame_id": "scroll1"},
        "target_name": "ink",
        "layout": {"sample_shape": [16, 16, 16], "gap_size": 0},
        "samples": [
            {
                "index": 0,
                "filename": "img_001.tif",
                "zarr_position": [0, 0, 0],
                "sample_shape": [16, 16, 16],
                "original_shape": [16, 16, 16],
                "source_bounds": [[64.0, 0.0, 0.0], [80.0, 16.0, 16.0]],
                "has_labels": True,
            }
        ],
    }
    tr_rec = _make_mapping_dataset(
        zd_mod, tmp_path / "plain_recovered", recovered, patch_size=(16, 16, 16)
    )
    rep_rec = sampler.filter_external_val_overlap(
        tr_rec, val_ds, [0], [], min_labeled=1, min_unlabeled=0
    )
    assert rep_rec.kept_labeled_indices == [0]


def test_legacy_exports_verify_original_tif_shape_and_reject_unverifiable_or_relative_paths(
    data_modules, ssl_modules, tmp_path, monkeypatch
):
    import tifffile

    _, zd_mod = data_modules
    sampler = ssl_modules["sampler"]

    # (a) Legacy resized export (main's packer, no original_shape): 32^3 TIFF resized to 16^3
    src_resized = tmp_path / "legacy_src_resized"
    (src_resized / "images").mkdir(parents=True)
    tifffile.imwrite(
        src_resized / "images" / "scroll1_z0_y0_x0.tif",
        np.zeros((32, 32, 32), dtype=np.uint8),
    )
    legacy_resized_mapping = {
        "source": {"path": str(src_resized), "num_samples": 1},
        "target_name": "ink",
        "layout": {"sample_shape": [16, 16, 16], "gap_size": 0},
        "samples": [
            {
                "index": 0,
                "filename": "scroll1_z0_y0_x0.tif",
                "zarr_position": [0, 0, 0],
                "sample_shape": [16, 16, 16],
                "has_labels": True,
            }
        ],
    }
    ds_res = _make_mapping_dataset(
        zd_mod, tmp_path / "legacy_resized_out", legacy_resized_mapping, patch_size=(16, 16, 16)
    )
    assert ds_res.valid_patches[0].source_geometry_unverified is False
    assert ds_res.valid_patches[0].source_bounds == ((0.0, 0.0, 0.0), (32.0, 32.0, 32.0))
    val_24_40 = _PatchDataset("V", [_patch("scroll1", ((24.0, 24.0, 24.0), (40.0, 40.0, 40.0)))])
    rep_res = sampler.filter_external_val_overlap(
        ds_res, val_24_40, [0], [], min_labeled=0, min_unlabeled=0
    )
    assert rep_res.excluded_labeled_indices == [0]

    # (b) Legacy unresized export with verifiable absolute source TIFF stays usable
    src_unresized = tmp_path / "legacy_src_unresized"
    (src_unresized / "images").mkdir(parents=True)
    tifffile.imwrite(
        src_unresized / "images" / "scroll1_z0_y0_x0.tif",
        np.zeros((16, 16, 16), dtype=np.uint8),
    )
    legacy_unresized_mapping = {
        "source": {"path": str(src_unresized), "num_samples": 1},
        "target_name": "ink",
        "layout": {"sample_shape": [16, 16, 16], "gap_size": 0},
        "samples": [
            {
                "index": 0,
                "filename": "scroll1_z0_y0_x0.tif",
                "zarr_position": [0, 0, 0],
                "sample_shape": [16, 16, 16],
                "has_labels": True,
            }
        ],
    }
    ds_ok = _make_mapping_dataset(
        zd_mod, tmp_path / "legacy_unresized_out", legacy_unresized_mapping, patch_size=(16, 16, 16)
    )
    assert ds_ok.valid_patches[0].source_geometry_unverified is False
    rep_ok = sampler.filter_external_val_overlap(
        ds_ok, val_24_40, [0], [], min_labeled=1, min_unlabeled=0
    )
    assert rep_ok.kept_labeled_indices == [0]

    # (c) 16->32 upsample with explicit canonical bounds [0, 32] (no original_shape):
    #     with verifiable 16^3 TIFF, first packed patch [0, 16) covers [0, 18) -> overlaps val [16, 32).
    #     without verifiable TIFF, strict mode fails closed!
    src_up16 = tmp_path / "legacy_src_up16"
    (src_up16 / "images").mkdir(parents=True)
    tifffile.imwrite(
        src_up16 / "images" / "s1_up.tif",
        np.zeros((16, 16, 16), dtype=np.uint8),
    )
    up_with_tif = {
        "source": {"path": str(src_up16), "num_samples": 1, "source_frame_id": "scroll1"},
        "target_name": "ink",
        "layout": {"sample_shape": [32, 32, 32], "gap_size": 0},
        "samples": [
            {
                "index": 0,
                "filename": "s1_up.tif",
                "zarr_position": [0, 0, 0],
                "sample_shape": [32, 32, 32],
                "source_bounds": [[0.0, 0.0, 0.0], [32.0, 32.0, 32.0]],
                "has_labels": True,
            }
        ],
    }
    ds_up_ver = _make_mapping_dataset(
        zd_mod, tmp_path / "up_ver_out", up_with_tif, patch_size=(16, 16, 16), spatial_shape=(32, 32, 32)
    )
    assert ds_up_ver.valid_patches[0].source_bounds == ((0.0, 0.0, 0.0), (18.0, 18.0, 18.0))
    val_16_32 = _PatchDataset("V16", [_patch("scroll1", ((16.0, 16.0, 16.0), (32.0, 32.0, 32.0)))])
    rep_up = sampler.filter_external_val_overlap(
        ds_up_ver, val_16_32, [0], [], min_labeled=0, min_unlabeled=0
    )
    assert rep_up.excluded_labeled_indices == [0]

    up_no_tif = {
        **up_with_tif,
        "source": {"path": str(tmp_path / "nonexistent_dir"), "num_samples": 1, "source_frame_id": "scroll1"},
    }
    ds_up_unver = _make_mapping_dataset(
        zd_mod, tmp_path / "up_unver_out", up_no_tif, patch_size=(16, 16, 16), spatial_shape=(32, 32, 32)
    )
    with pytest.raises(ValueError, match="original_shape"):
        sampler.filter_external_val_overlap(
            ds_up_unver, val_16_32, [0], [], min_labeled=0, min_unlabeled=0
        )

    # (d) Relative source.path trap: even if CWD contains an unrelated 16^3 TIFF with the same
    #     basename, relative source.path MUST NOT be trusted -> fails closed!
    decoy_cwd = tmp_path / "decoy_cwd"
    (decoy_cwd / "rel_src" / "images").mkdir(parents=True)
    tifffile.imwrite(
        decoy_cwd / "rel_src" / "images" / "scroll1_z0_y0_x0.tif",
        np.zeros((16, 16, 16), dtype=np.uint8),
    )
    monkeypatch.chdir(decoy_cwd)
    rel_mapping = {
        "source": {"path": "rel_src", "num_samples": 1},
        "target_name": "ink",
        "layout": {"sample_shape": [16, 16, 16], "gap_size": 0},
        "samples": [
            {
                "index": 0,
                "filename": "scroll1_z0_y0_x0.tif",
                "zarr_position": [0, 0, 0],
                "sample_shape": [16, 16, 16],
                "has_labels": True,
            }
        ],
    }
    ds_rel = _make_mapping_dataset(
        zd_mod, tmp_path / "rel_out", rel_mapping, patch_size=(16, 16, 16)
    )
    assert ds_rel.valid_patches[0].source_geometry_unverified is True
    with pytest.raises(ValueError, match="original_shape"):
        sampler.filter_external_val_overlap(
            ds_rel, val_24_40, [0], [], min_labeled=0, min_unlabeled=0
        )


def test_2d_slice_metadata_normalization_unresolved_plane_and_placeholder_frame(
    data_modules, ssl_modules, tmp_path
):
    _, zd_mod = data_modules
    sampler = ssl_modules["sampler"]

    # Training: filename-derived 2D slice at z=8
    tr_2d = _make_mapping_dataset(
        zd_mod,
        tmp_path / "tr_2d_norm",
        {
            "source": {"path": str(tmp_path), "num_samples": 1},
            "target_name": "ink",
            "layout": {"type": "2d_grid", "sample_shape": [32, 32], "gap_size": 0},
            "samples": [
                {
                    "index": 0,
                    "filename": "s1_z8_y0_x0.tif",
                    "zarr_position": [0, 0],
                    "sample_shape": [32, 32],
                    "original_shape": [32, 32],
                    "has_labels": True,
                }
            ],
        },
        patch_size=(32, 32),
        is_2d=True,
        spatial_shape=(32, 32),
    )

    # (a) Validation uses explicit 3D ZYX source_bounds + frame 's1' -> MUST match and exclude!
    val_zyx = _make_mapping_dataset(
        zd_mod,
        tmp_path / "val_2d_zyx",
        {
            "source": {"path": str(tmp_path), "num_samples": 1, "source_frame_id": "s1"},
            "target_name": "ink",
            "layout": {"type": "2d_grid", "sample_shape": [32, 32], "gap_size": 0},
            "samples": [
                {
                    "index": 0,
                    "filename": "val_plain.tif",
                    "zarr_position": [0, 0],
                    "sample_shape": [32, 32],
                    "original_shape": [32, 32],
                    "source_bounds": [[8.0, 0.0, 0.0], [9.0, 32.0, 32.0]],
                    "has_labels": True,
                }
            ],
        },
        patch_size=(32, 32),
        is_2d=True,
        spatial_shape=(32, 32),
    )
    rep_zyx = sampler.filter_external_val_overlap(
        tr_2d, val_zyx, [0], [], min_labeled=0, min_unlabeled=0
    )
    assert rep_zyx.excluded_labeled_indices == [0]

    # (b) Validation uses explicit source_z=8 + 2D XY source_bounds -> MUST match and exclude!
    val_src_z = _make_mapping_dataset(
        zd_mod,
        tmp_path / "val_2d_src_z",
        {
            "source": {"path": str(tmp_path), "num_samples": 1, "source_frame_id": "s1"},
            "target_name": "ink",
            "layout": {"type": "2d_grid", "sample_shape": [32, 32], "gap_size": 0},
            "samples": [
                {
                    "index": 0,
                    "filename": "val_plain.tif",
                    "zarr_position": [0, 0],
                    "sample_shape": [32, 32],
                    "original_shape": [32, 32],
                    "source_z": 8,
                    "source_bounds": [[0.0, 0.0], [32.0, 32.0]],
                    "has_labels": True,
                }
            ],
        },
        patch_size=(32, 32),
        is_2d=True,
        spatial_shape=(32, 32),
    )
    rep_src_z = sampler.filter_external_val_overlap(
        tr_2d, val_src_z, [0], [], min_labeled=0, min_unlabeled=0
    )
    assert rep_src_z.excluded_labeled_indices == [0]

    # (c) Plain 2D validation with frame 's1', XY-only bounds, and NO Z metadata -> FAILS CLOSED!
    val_no_z = _make_mapping_dataset(
        zd_mod,
        tmp_path / "val_2d_no_z",
        {
            "source": {"path": str(tmp_path), "num_samples": 1, "source_frame_id": "s1"},
            "target_name": "ink",
            "layout": {"type": "2d_grid", "sample_shape": [32, 32], "gap_size": 0},
            "samples": [
                {
                    "index": 0,
                    "filename": "val_plain.tif",
                    "zarr_position": [0, 0],
                    "sample_shape": [32, 32],
                    "original_shape": [32, 32],
                    "source_bounds": [[0.0, 0.0], [32.0, 32.0]],
                    "has_labels": True,
                }
            ],
        },
        patch_size=(32, 32),
        is_2d=True,
        spatial_shape=(32, 32),
    )
    with pytest.raises(ValueError, match="Z plane identity"):
        sampler.filter_external_val_overlap(
            tr_2d, val_no_z, [0], [], min_labeled=0, min_unlabeled=0
        )

    # (d) Placeholder frame ('unknown' or 'unknown:z=8') MUST NOT become a valid frame!
    for bad_frame in ("unknown", "volume", "unknown:z=8"):
        tr_bad = _make_mapping_dataset(
            zd_mod,
            tmp_path / f"tr_bad_{bad_frame.replace(':', '_')}",
            {
                "source": {"path": str(tmp_path), "num_samples": 1, "source_frame_id": bad_frame},
                "target_name": "ink",
                "layout": {"type": "2d_grid", "sample_shape": [32, 32], "gap_size": 0},
                "samples": [
                    {
                        "index": 0,
                        "filename": "s1_z8_y0_x0.tif",
                        "zarr_position": [0, 0],
                        "sample_shape": [32, 32],
                        "original_shape": [32, 32],
                        "has_labels": True,
                    }
                ],
            },
            patch_size=(32, 32),
            is_2d=True,
            spatial_shape=(32, 32),
        )
        with pytest.raises(ValueError, match="Unresolved source_frame_id"):
            sampler.filter_external_val_overlap(
                tr_bad, val_zyx, [0], [], min_labeled=0, min_unlabeled=0
            )


def test_packed_pyramid_nonzero_resolution_fails_closed_with_recovery(
    data_modules, ssl_modules, tmp_path
):
    _, zd_mod = data_modules
    sampler = ssl_modules["sampler"]

    # Even with canonical source_bounds and source_scale=[2, 2], opening a packed sparse-zarr
    # store at ome_zarr_resolution=1 slices level-1 arrays with level-0 positions -> must fail closed!
    packed_l1 = _make_mapping_dataset(
        zd_mod,
        tmp_path / "packed_l1",
        {
            "source": {
                "path": str(tmp_path),
                "num_samples": 1,
                "source_frame_id": "s1",
                "source_scale": [2.0, 2.0],
            },
            "target_name": "ink",
            "layout": {"type": "2d_grid", "sample_shape": [32, 32], "gap_size": 0},
            "samples": [
                {
                    "index": 0,
                    "filename": "s1_z0_y0_x0.tif",
                    "zarr_position": [0, 0],
                    "sample_shape": [32, 32],
                    "original_shape": [32, 32],
                    "source_bounds": [[0.0, 0.0, 0.0], [1.0, 64.0, 64.0]],
                    "has_labels": True,
                }
            ],
        },
        patch_size=(32, 32),
        is_2d=True,
        ome_zarr_resolution=1,
        spatial_shape=(32, 32),
    )
    val_ds = _PatchDataset("V", [_patch("s1", ((8.0, 0.0, 0.0), (9.0, 32.0, 32.0)))])
    with pytest.raises(ValueError, match="ome_zarr_resolution=1"):
        sampler.filter_external_val_overlap(
            packed_l1, val_ds, [0], [], min_labeled=0, min_unlabeled=0
        )


def test_copied_packed_store_missing_mapping_detected_via_multiscales_marker(
    data_modules, ssl_modules, tmp_path
):
    _, zd_mod = data_modules
    sampler = ssl_modules["sampler"]
    val_ds = _PatchDataset("V", [_patch("s1", ((0.0, 0.0, 0.0), (16.0, 16.0, 16.0)))])

    # (a) Zarr v2 (.zattrs) and Zarr v3 (zarr.json) packed stores with deleted samples_mapping.json
    for fmt in ("zarr_v2", "zarr_v3"):
        store_root = tmp_path / f"copied_packed_{fmt}"
        img_zarr = store_root / "images" / "volume.zarr"
        img_zarr.mkdir(parents=True)
        multiscales = [
            {
                "version": "0.4",
                "name": "volume",
                "metadata": {"method": "strided 2x downsampling", "is_packed_samples": True},
            }
        ]
        if fmt == "zarr_v2":
            (img_zarr / ".zattrs").write_text(json.dumps({"multiscales": multiscales}))
        else:
            (img_zarr / "zarr.json").write_text(
                json.dumps({"zarr_format": 3, "node_type": "group", "attributes": {"multiscales": multiscales}})
            )

        ds = zd_mod.ZarrDataset.__new__(zd_mod.ZarrDataset)
        ds.data_path = store_root
        ds.patch_size = (16, 16, 16)
        ds.target_names = ["ink"]
        ds.is_2d = False
        ds.allow_gap_extension = False
        ds.ome_zarr_resolution = 0
        ds.skip_patch_validation = True
        ds.cache_enabled = False
        ds.cache_dir = store_root / ".patches_cache"
        ds._volumes = [
            SimpleNamespace(
                volume_id="volume",
                image_path=img_zarr,
                label_paths={},
                has_labels=True,
                spatial_shape=(32, 32, 32),
                label_arrays={"ink": None},
            )
        ]
        ds._patches = []
        ds._n_labeled_fg = 0
        ds._n_unlabeled_fg = 0
        ds._is_packed_mapping = False
        ds._invalid_packed_mapping_reason = None
        ds._unsupported_packed_pyramid_reason = None
        ds._try_load_cache = lambda: None
        ds._build_patch_index()

        assert ds._is_packed_mapping is True
        assert ds._invalid_packed_mapping_reason is not None
        assert "is_packed_samples=True" in ds._invalid_packed_mapping_reason
        assert all(p.is_packed for p in ds.valid_patches)
        with pytest.raises(ValueError, match="Missing samples_mapping.json"):
            sampler.filter_external_val_overlap(
                ds, val_ds, [0], [], min_labeled=1, min_unlabeled=0
            )

    # (b) Genuine direct-volume OME-Zarr store (no is_packed_samples marker) remains usable
    direct_root = tmp_path / "genuine_direct"
    direct_zarr = direct_root / "images" / "scroll9.zarr"
    direct_zarr.mkdir(parents=True)
    (direct_zarr / ".zattrs").write_text(
        json.dumps({"multiscales": [{"version": "0.4", "name": "scroll9"}]})
    )
    ds_direct = zd_mod.ZarrDataset.__new__(zd_mod.ZarrDataset)
    ds_direct.data_path = direct_root
    ds_direct.patch_size = (16, 16, 16)
    ds_direct.target_names = ["ink"]
    ds_direct.is_2d = False
    ds_direct.allow_gap_extension = False
    ds_direct.ome_zarr_resolution = 0
    ds_direct.skip_patch_validation = True
    ds_direct.cache_enabled = False
    ds_direct.cache_dir = direct_root / ".patches_cache"
    ds_direct._volumes = [
        SimpleNamespace(
            volume_id="scroll9",
            image_path=direct_zarr,
            label_paths={},
            has_labels=True,
            spatial_shape=(32, 32, 32),
            label_arrays={"ink": None},
        )
    ]
    ds_direct._patches = []
    ds_direct._n_labeled_fg = 0
    ds_direct._n_unlabeled_fg = 0
    ds_direct._is_packed_mapping = False
    ds_direct._invalid_packed_mapping_reason = None
    ds_direct._unsupported_packed_pyramid_reason = None
    ds_direct._try_load_cache = lambda: None
    ds_direct._build_patch_index()

    assert ds_direct._is_packed_mapping is False
    rep_direct = sampler.filter_external_val_overlap(
        ds_direct, val_ds, [0], [], min_labeled=1, min_unlabeled=0
    )
    assert rep_direct.kept_labeled_indices == [0]




