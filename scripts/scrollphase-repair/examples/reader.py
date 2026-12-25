"""Load local, verified Reader V3 code and weights for CPU research."""

import contextlib
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np

WEIGHTS = "ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def digest(a):
    return sha(np.ascontiguousarray(a).tobytes())


def check(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected contents at {path}")


class Reader:
    def __init__(self, vendor, weights):
        import torch

        torch.set_num_threads(1)
        for name, entry in json.loads(
            Path(__file__).with_name("roster.json").read_text()
        ).items():
            check(vendor / name, entry["sha256"])
        sys.path.insert(0, str(vendor.resolve()))
        from koine_machines.models.make_model import make_model
        from vesuvius.image_proc.intensity.normalization import normalize_robust

        check(weights, WEIGHTS)
        obj = torch.load(weights, map_location="cpu", weights_only=True)
        cfg = obj["config"]
        if (
            cfg["model_type"] != "vesuvius_unet_3d_stem_2d"
            or cfg["image_normalization"]["mode"] != "robust_mad"
            or tuple(cfg["patch_size"]) != (17, 384, 384)
        ):
            raise ValueError("bad architecture")
        with contextlib.redirect_stdout(io.StringIO()):
            self.model = make_model(cfg).eval()
            self.model.load_state_dict(obj["model"], strict=True)
        for p in self.model.parameters():
            if p.ndim == 4:
                p.data = p.data.contiguous(memory_format=torch.channels_last)
            if p.ndim == 5:
                p.data = p.data.contiguous(memory_format=torch.channels_last_3d)
        self.normalize = normalize_robust
        self.torch = torch
