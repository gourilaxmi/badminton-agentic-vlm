#!/usr/bin/env python3
"""Phase 2 -- reproduce FineBadminton's hit-centric keyframe selection.

Steps (see docs/PLAN_REVIEW3.md W2):
  1. Gold-interval sampling (no detector) -- upper bound, runnable on 20K.
  2. Feature extraction for 20K + FBBench clips (Kaggle kernel).
  3. Train the hit head on 45 matches, validate on 5.
  4. Run the detector on FBBench clips.
  5. 500-question hit-centric arm.

Usage:
    # Gold-mode coverage check on 20K (no GPU):
    python scripts/02_reproduce_baseline.py --mode gold-coverage \
        --root data/fb20k --out results/hit_coverage.json

    # Feature extraction (GPU):
    python scripts/02_reproduce_baseline.py --mode features \
        --root data/fb20k --out data/hit_features

    # Train detector (GPU):
    python scripts/02_reproduce_baseline.py --mode train \
        --features data/hit_features --split configs/split_20k.json \
        --out results/hit_detector.pt

    # FBBench arm (GPU):
    python scripts/02_reproduce_baseline.py --mode fbbench \
        --fbbench data/fbbench --frames <frame_cache> \
        --detector results/hit_detector.pt --limit 500 \
        --out results/hit_centric_arm.jsonl
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from bavlm.data.splits import load_rallies, match_split, benchmark_videos  # noqa: E402
from bavlm.sampling.hit_centric import (  # noqa: E402
    gold_hit_frames, gold_hit_times, hit_coverage, hit_centric_indices,
    soft_hit_labels, uniform_k_indices,
)
from bavlm.sampling.uniform import uniform_indices  # noqa: E402


def mode_gold_coverage(args) -> int:
    root = pathlib.Path(args.root)
    rallies = load_rallies(root)
    bench = benchmark_videos(root)
    split = match_split(rallies, bench, val_matches=5, seed=0)
    val = split["val"]
    # Dense fps proxy: use each rally's own fps (no decode here).
    cov_hit = []
    cov_uni = []
    for r in val:
        n = r.end_frame - r.start_frame + 1
        fps = r.fps
        K = max(1, min(25, n))  # screening K
        hits = r.hits if hasattr(r, "hits") else r.hitting
        # gold intervals -> dense frame indices
        ivs = [(h.get("start_frame", 0) - r.start_frame,
                h.get("end_frame", 0) - r.start_frame) for h in (hits or [])]
        sel_hit = hit_centric_indices(n, fps, ivs, K)
        sel_uni = uniform_k_indices(n, K)
        c_hit = hit_coverage(sel_hit, ivs, n, fps)
        c_uni = hit_coverage(sel_uni, ivs, n, fps)
        cov_hit.append(c_hit)
        cov_uni.append(c_uni)
    out = {
        "n_rallies": len(val),
        "K": "min(25,n)",
        "hit_coverage": float(np.mean(cov_hit)) if cov_hit else 0.0,
        "uniform_coverage": float(np.mean(cov_uni)) if cov_uni else 0.0,
    }
    print(json.dumps(out, indent=2))
    if args.out:
        pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(args.out).write_text(json.dumps(out, indent=2))
    return 0


def mode_features(args) -> int:
    print("Feature extraction is a GPU task; see kernels/hit-features.")
    print("This script's feature mode is a placeholder that documents the contract.")
    return 0


def mode_train(args) -> int:
    print("Training is a GPU task; run on Kaggle. Placeholder.")
    return 0


def mode_fbbench(args) -> int:
    print("FBBench hit-centric arm requires a trained detector; placeholder.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["gold-coverage", "features", "train", "fbbench"],
                    default="gold-coverage")
    ap.add_argument("--root", type=pathlib.Path, default=ROOT / "data" / "fb20k")
    ap.add_argument("--out", type=pathlib.Path, default=None)
    ap.add_argument("--features", type=pathlib.Path, default=None)
    ap.add_argument("--split", type=pathlib.Path, default=None)
    ap.add_argument("--fbbench", type=pathlib.Path, default=ROOT / "data" / "fbbench")
    ap.add_argument("--frames", type=pathlib.Path, default=None)
    ap.add_argument("--detector", type=pathlib.Path, default=None)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    if a.mode == "gold-coverage":
        return mode_gold_coverage(a)
    if a.mode == "features":
        return mode_features(a)
    if a.mode == "train":
        return mode_train(a)
    if a.mode == "fbbench":
        return mode_fbbench(a)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
