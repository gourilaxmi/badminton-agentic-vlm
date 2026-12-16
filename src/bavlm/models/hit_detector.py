"""Hit-event detector for the hit-centric baseline (FineBadminton section 5).

Architecture: VideoMAE-B/16 features (15 fps, stride 2) -> attention pooling ->
transformer temporal encoder -> per-frame hit probability. Only the head is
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
    """Temporal encoder + per-frame hit probability head."""

    def __init__(self, in_dim: int = 768, hidden: int = 256,
                 n_layers: int = 2, n_heads: int = 4, dropout: float = 0.1) -> None:
        if nn is None:
            raise RuntimeError("torch is required for HitHead")
        super().__init__()
        self.proj = nn.Linear(in_dim, hidden)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=n_heads, dim_feedforward=hidden * 4,
            dropout=dropout, batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x):
        # x: (B, T, D) or (T, D)
        squeeze = False
        if x.dim() == 2:
            x = x.unsqueeze(0)
            squeeze = True
        h = self.proj(x)
        h = self.encoder(h)
        logits = self.out(h).squeeze(-1)
        probs = torch.sigmoid(logits)
        return (probs.squeeze(0) if squeeze else probs)


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def extract_videomae_features(frames: Sequence, model=None, processor=None,
                              device: str = "cpu", clip_len: int = 16,
                              stride: int = 2) -> "torch.Tensor":
    """Run a (frozen) VideoMAE backbone over a list of PIL frames.

    Returns a (T', D) tensor of per-clip features. Heavy; call from a script.
    If ``model``/``processor`` are None, raises so callers fail loudly rather
    than silently returning zeros.
    """
    if torch is None:
        raise RuntimeError("torch is required")
    if model is None or processor is None:
        raise ValueError("extract_videomae_features requires a loaded model and processor")
    import torch as _t

    feats: list = []
    model.eval()
    with _t.no_grad():
        i = 0
        n = len(frames)
        while i < n:
            chunk = list(frames[i:i + clip_len])
            if len(chunk) < clip_len:
                # pad by repeating last
                if chunk:
                    chunk = chunk + [chunk[-1]] * (clip_len - len(chunk))
                else:
                    break
            inputs = processor(chunk, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            out = model(**inputs)
            # pool over the clip into one feature vector
            if hasattr(out, "last_hidden_state"):
                vec = out.last_hidden_state.mean(dim=1)
            else:
                vec = out.pooler_output
            feats.append(vec.squeeze(0).detach().cpu())
            i += stride if stride > 0 else clip_len
        if not feats:
            raise RuntimeError("no features extracted")
        return _t.stack(feats)


def features_cache_path(root, clip_id: str) -> str:
    import pathlib
    return str(pathlib.Path(root) / f"{clip_id}.pt")


__all__ = ["HitHead", "count_parameters", "extract_videomae_features",
           "features_cache_path"]
