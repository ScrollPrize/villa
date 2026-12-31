"""Prepare or load the pinned CPU reader for the optional CT replay.

Adapted from Scrollphase Repair reader.py and prepare_reader.py.
Copyright (c) 2026 Scrollphase Repair contributors. See ../LICENSE (MIT).
The third-party model and architecture retain the terms of their providers.
"""

import argparse
import base64
import re
from urllib.request import urlopen

from reading import ROOT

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
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    if h.hexdigest() != expected:
        raise ValueError(f"Unexpected contents at {path}")


class Reader:
    def __init__(self, vendor, weights):
        import torch

        torch.set_num_threads(1)
        check(
            ROOT / "roster.json",
            "fbe7a845fc1522e918a8991cc149f0dfb157385ca38b5518fc8c3b4c7e5b5d02",
        )
        for name, entry in json.loads((ROOT / "roster.json").read_text()).items():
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


API = "https://api.github.com/repos/ScrollPrize/villa/git/blobs/"
URL = "https://huggingface.co/domenicor046/reader-v3/resolve/aee1d64bced4eb35546348f3d276b9e2a0b99c46/reader-v3.pth"
PRUNE = {
    b"from .primus_wrapper import PrimusEncoder, PrimusDecoder\n",
    b"from .pretrained_backbones.dinov2 import build_dinov2_backbone, build_dinov2_decoder\n",
}


def adapt(b):
    return b"".join(line for line in b.splitlines(keepends=True) if line not in PRUNE)


def download(url, maximum):
    with urlopen(url, timeout=90) as f:
        if not f.url.startswith("https://"):
            raise ValueError("HTTPS required")
        data = f.read(maximum + 1)
        if not data or len(data) > maximum:
            raise ValueError("wrong size")
    return data


def prepare(destination, fetch=False, sources_only=False):
    src = ROOT / "roster.json"
    check(src, "fbe7a845fc1522e918a8991cc149f0dfb157385ca38b5518fc8c3b4c7e5b5d02")

    def receive(relpath, expected, get):
        q = destination / relpath
        if q.is_symlink() or not q.resolve().is_relative_to(destination.resolve()):
            raise ValueError("unsafe path")
        if not q.exists():
            if not fetch:
                raise FileNotFoundError(q)
            b = get()
            if sha(b) != expected:
                raise ValueError(f"unexpected source bytes {relpath}")
            q.parent.mkdir(parents=True, exist_ok=True)
            with q.open("xb") as f:
                f.write(b)
        check(q, expected)
        print(relpath, expected, flush=True)

    for name, info in json.loads(src.read_bytes()).items():
        key = info["original_git_blob"]
        if not re.fullmatch(r"[0-9a-f]{40}", key):
            raise ValueError("Git ID")

        def get(key=key):
            doc = json.loads(download(API + key, 200000))
            if doc["sha"] != key or doc["encoding"] != "base64":
                raise ValueError("blob")
            raw = base64.b64decode(doc["content"])
            if hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() != key:
                raise ValueError("source")
            return adapt(raw)

        receive("vendor/" + name, info["sha256"], get)
    if not sources_only:
        receive("v3.pth", WEIGHTS, lambda: download(URL, 138379659))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--sources-only", action="store_true")
    a = p.parse_args()
    prepare(a.destination, a.fetch, a.sources_only)
