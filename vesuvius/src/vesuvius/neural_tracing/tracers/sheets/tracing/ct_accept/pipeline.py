"""End-to-end CT-refit and learned local acceptance runner for 7-point sheet rollouts."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from vesuvius.neural_tracing.tracers.shared.hub import hf_repo, hub_folder
from vesuvius.neural_tracing.tracers.sheets.checkpoint import load_checkpoint
from vesuvius.neural_tracing.tracers.sheets.tracing import inference

from . import accept, consensus, local_tracer, refit

DEFAULT_WEIGHTS = "CanadaApollo6/sheet-tracer-ct-accept"
TRUST_SPEC = (("trust1.safetensors", 48), ("trust2.safetensors", 48), ("trust3.safetensors", 64))


def resolve_weights(weights: str | Path) -> Path:
    """Resolve a local weights directory or a Hugging Face repo ORG/NAME[@REVISION]."""
    repo = hf_repo(str(weights))
    if repo is None:
        path = Path(weights).expanduser()
        if not path.is_dir():
            raise FileNotFoundError(f"Weights directory not found: {weights}")
        return path
    return hub_folder(repo, patterns=("*.safetensors", "SHA256SUMS"))


@dataclass
class TraceResult:
    """Output surface coordinates, retained vertex mask, and intermediate diagnostics."""

    xyz: np.ndarray
    keep: np.ndarray
    refit_keep: np.ndarray
    risk: np.ndarray
    trust_logits: np.ndarray | None
    villa_rows: np.ndarray
    villa_conf: np.ndarray


class CTAcceptPipeline:
    """Run permissive Villa 7-point rollout, local CT front tracer, normal refit, and acceptance."""

    def __init__(
        self,
        checkpoint: str | Path = inference.DEFAULT_CHECKPOINT,
        weights: str | Path = DEFAULT_WEIGHTS,
        *,
        device: str | torch.device = "cuda",
        load_trust: bool = True,
        threshold: float = 0.92,
    ):
        self.device = torch.device(device)
        if self.device.type == "cuda" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
            raise ValueError("Use a bfloat16-capable CUDA device or select cpu")
        self.threshold = float(threshold)
        ckpt_path = inference.resolve_checkpoint(checkpoint)
        self.villa, self.cfg, _ = load_checkpoint(ckpt_path, self.device)
        if self.cfg.data.volume_level != 0:
            raise ValueError(f"CT-refit requires a level-0 checkpoint (got volume_level={self.cfg.data.volume_level})")
        self.villa.eval()
        weight_dir = resolve_weights(weights)
        self.local = local_tracer.Local()
        self.local.load_state_dict(load_file(weight_dir / "local.safetensors"), strict=True)
        self.local.eval().to(self.device)
        self.profile = refit.SurfaceNet()
        self.profile.load_state_dict(load_file(weight_dir / "profile.safetensors"), strict=True)
        self.profile.eval().to(self.device)
        self.profile.stem.to(memory_format=torch.channels_last_3d)
        self.trust: list[accept.Trust] | None = None
        if load_trust:
            nets = []
            for filename, width in TRUST_SPEC:
                net = accept.Trust(width)
                net.load_state_dict(load_file(weight_dir / filename), strict=True)
                nets.append(net.eval())  # Run small 13x37 acceptance ensemble on CPU.
            self.trust = nets

    def baseline(
        self,
        volume,
        points: np.ndarray,
        direction: np.ndarray,
        *,
        threshold: float = 0.50,
        steps: int = 12,
    ) -> tuple[np.ndarray, np.ndarray]:
        cfg = copy.deepcopy(self.cfg)
        cfg.trace.confidence_threshold = threshold
        return inference.trace(self.villa, cfg, points, direction, steps, self.device, volume=volume)

    @torch.no_grad()
    def _predict_local(self, ct: np.ndarray) -> np.ndarray:
        return self.local(torch.from_numpy(ct).to(self.device)).cpu().numpy()

    @torch.inference_mode()
    def _predict_sections(self, ct: np.ndarray) -> np.ndarray:
        xs = torch.from_numpy(np.ascontiguousarray(ct)).to(self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            return torch.cat([self.profile(x) for x in xs.split(256)]).float().cpu().numpy()

    @torch.no_grad()
    def _predict_trust(self, signals: np.ndarray) -> np.ndarray:
        assert self.trust is not None
        batch = torch.from_numpy(signals[None])
        return np.mean([net(batch).numpy()[0] for net in self.trust], axis=0)

    def extend(
        self,
        volume,
        points: np.ndarray,
        direction: np.ndarray,
        *,
        mode: str = "accepted",
    ) -> TraceResult:
        """Extend a 7-point seed by up to 12 steps (240 voxels) with CT refit and acceptance."""
        if mode not in ("accepted", "refit"):
            raise ValueError("mode must be 'accepted' or 'refit'")
        if mode == "accepted" and self.trust is None:
            raise ValueError("Initialize CTAcceptPipeline(load_trust=True) for mode='accepted'")

        rows, conf = self.baseline(volume, points, direction, threshold=0.10, steps=12)
        local_xyz, local_conf = local_tracer.trace_local(volume, self._predict_local, points, direction, steps=12)
        proposal = consensus.combine(rows, conf, local_xyz)
        if len(proposal.xyz) == 1:
            ext = refit.correct(proposal, conf[:1], np.empty((0, 25), np.float32))
            return TraceResult(ext.xyz, ext.keep, ext.keep, ext.risk, None, rows, conf)

        mask, _, ct = refit.sections(volume, proposal.xyz)
        if len(ct):
            logit0 = self._predict_sections(ct)
            logit1 = self._predict_sections(ct[:, ::-1, ::-1])[:, ::-1]
        else:
            logit0 = logit1 = np.empty((0, 25), np.float32)
        ext = refit.correct(proposal, conf[: len(proposal.xyz)], (logit0 + logit1) * 0.5)
        if mode == "refit":
            return TraceResult(ext.xyz, ext.keep, ext.keep, ext.risk, None, rows, conf)

        sig = accept.features(proposal, conf, local_xyz, local_conf, logit0, logit1)
        z = self._predict_trust(sig)
        keep = accept.choose(ext.xyz, mask, z, threshold=self.threshold)
        return TraceResult(ext.xyz, keep, ext.keep, ext.risk, z, rows, conf)
