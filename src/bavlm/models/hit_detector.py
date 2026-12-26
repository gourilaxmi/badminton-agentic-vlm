"""Hit-event detector for the hit-centric baseline (FineBadminton section 5).

Architecture: VideoMAE-B/16 features (15 fps, stride 2; mean over the spatial
tokens of each 2-frame tubelet group) -> normalized per-step features ->
residual temporal conv encoder -> per-step hit probability. Only the head is
trained; the VideoMAE backbone is frozen and its features are cached once.

This module keeps the model definition importable on a CPU laptop so unit tests
and smoke checks do not need a GPU. Heavy decoding lives in the scripts.
"""
from __future__ import annotations

from typing import Iterable, Sequence

try:
    import torch
    import torch.nn as nn
except Exception:  # pragma: no cover - torch is a project dependency
    torch = None  # type: ignore
    nn = None  # type: ignore

import numpy as np


class HitHead(nn.Module if nn is not None else object):  # type: ignore[misc]
    """Temporal conv encoder + per-step hit probability head.

    Inputs are standardized with train-split per-dimension stats (stored as
    buffers) and centred over the sequence, then passed through a small
    residual 1-D conv stack (kernel 5 = 0.67 s of context per layer). The
    cached VideoMAE features are dominated by static scene content (within-rally
    std ~0.015 against 0.50 between rallies); without normalization and
    centering the head collapsed to one constant probability. A transformer
    encoder over the same features did not fit the 1289 train rallies (train
    loss stayed near 0.65, val frame AP 0.167); the conv stack reaches val
    frame AP ~0.55 at the same epochs.
    """

    def __init__(self, in_dim: int = 768, hidden: int = 256,
                 n_layers: int = 3, kernel: int = 5, dropout: float = 0.1) -> None:
        if nn is None:
            raise RuntimeError("torch is required for HitHead")
        super().__init__()
        self.inp = nn.Linear(in_dim, hidden)
        self.convs = nn.ModuleList([
            nn.Conv1d(hidden, hidden, kernel, padding=kernel // 2)
            for _ in range(n_layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(n_layers)])
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, 1)
        self.register_buffer("feat_mean", torch.zeros(in_dim))
        self.register_buffer("feat_std", torch.ones(in_dim))

    def set_feature_stats(self, mean, std) -> None:
        """Store train-split feature mean/std used by forward()."""
        with torch.no_grad():
            self.feat_mean.copy_(mean.detach().float().reshape(-1))
            self.feat_std.copy_(std.detach().float().reshape(-1).clamp_min(1e-6))

    def forward(self, x):
        # x: (B, T, D) or (T, D)
        squeeze = False
        if x.dim() == 2:
            x = x.unsqueeze(0)
            squeeze = True
        x = (x - self.feat_mean) / self.feat_std
        x = x - x.mean(dim=1, keepdim=True)
        h = self._encode(x)                       # (B, T, hidden)
        logits = self.out(h).squeeze(-1)          # (B, T)
        probs = torch.sigmoid(logits)
        return probs.squeeze(0) if squeeze else probs

    def _encode(self, x):
        h = self.inp(x).transpose(1, 2)           # (B, hidden, T)
        for conv, norm in zip(self.convs, self.norms):
            z = conv(h).transpose(1, 2)           # (B, T, hidden)
            z = self.drop(torch.nn.functional.gelu(norm(z))).transpose(1, 2)
            h = h + z
        return h.transpose(1, 2)


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def extract_videomae_features(frames: Sequence, model=None, processor=None,
                              device: str = "cpu", clip_len: int = 16,
                              stride: int = 2, batch_size: int = 8,
                              max_clips: int | None = None) -> "torch.Tensor":
    """Run a (frozen) VideoMAE backbone over a list of PIL frames.

    Returns a (T', D) tensor of per-clip features. Heavy; call from a script.
    If ``model``/``processor`` are None, raises so callers fail loudly rather
    than silently returning zeros.

    Clips are submitted to the processor and model in batches (default 8) to
    avoid a single-clip GPU forward per window. ``max_clips`` caps the number
    of sliding-window clips; the feature stage uses it to skip the extra
    overlapping clips that a wide decode window would otherwise compute.
    """
    if torch is None:
        raise RuntimeError("torch is required")
    if model is None or processor is None:
        raise ValueError("extract_videomae_features requires a loaded model and processor")
    import torch as _t

    n = len(frames)
    if n == 0:
        raise RuntimeError("no features extracted")
    step = stride if stride > 0 else clip_len
    total = (n + step - 1) // step
    if max_clips is not None:
        total = min(total, max(0, int(max_clips)))
    if total <= 0:
        raise RuntimeError("no features extracted")

    def make_clip(i: int) -> list:
        chunk = list(frames[i:i + clip_len])
        if len(chunk) < clip_len:
            chunk = chunk + [chunk[-1]] * (clip_len - len(chunk))
        return chunk

    feats: list = []
    model.eval()
    b = max(1, int(batch_size))
    j = 0
    with _t.no_grad():
        while j < total:
            starts = [j * step + k * step for k in range(min(b, total - j))]
            clips = [make_clip(i) for i in starts]
            inputs = processor(clips, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            try:
                out = model(**inputs)
            except RuntimeError as e:
                if "out of memory" in str(e).lower() and b > 1:
                    b = max(1, b // 2)
                    if _t.cuda.is_available():
                        _t.cuda.empty_cache()
                    continue
                raise
            # pool over the clip into one feature vector per clip
            hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out.pooler_output
            vec = hidden.mean(dim=1) if hidden.dim() == 3 else hidden
            if vec.dim() == 1:
                vec = vec.unsqueeze(0)
            feats.append(vec.detach().cpu())
            j += len(starts)
    return _t.cat(feats, dim=0)


def features_cache_path(root, clip_id: str) -> str:
    import pathlib
    return str(pathlib.Path(root) / f"{clip_id}.pt")


__all__ = ["HitHead", "count_parameters", "extract_videomae_features",
           "features_cache_path"]
