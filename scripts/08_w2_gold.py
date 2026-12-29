#!/usr/bin/env python3
"""W2 descope ladder -- gold-hit variant as the 20K-only upper bound.

Annotated hits exist only for FineBadminton-20K, so this variant cannot run on
FBBench. It measures the selection level on the 20K val split with the same
frame space, budget and allocation rule as the fixed-sampler arm:
15 fps frame indices, K_q = min(25, round(duration_s * 2), n15), gold hits as
anchors, ``allocate`` keeps the anchors and fills the rest of the budget.
Coverage is reported against hit contacts (interval start, the detection
target) and against interval midpoints (the earlier gold-check convention),
with uniform at the same K_q as the reference.

Usage:
    python scripts/08_w2_gold.py --annotations data/fb20k \
        --out results/hit_coverage_gold.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bavlm.data.splits import (  # noqa: E402
    benchmark_videos, load_rallies, match_split,
)
from bavlm.eval.metrics import bootstrap_ci  # noqa: E402
from bavlm.sampling.hit_centric import allocate, uniform_k_indices  # noqa: E402

FPS15 = 15.0
TOL_S = 0.25
CAP_K = 25
VAL_MATCHES = 5
SEED = 0


def cover(selected: list[int], points: list[int], tol: int) -> float:
    """Fraction of gold points within ``tol`` frames of a selected frame."""
    if not points:
        return 1.0
    return float(np.mean([any(abs(p - s) <= tol for s in selected) for p in points]))


def gold_points(rally, n15: int) -> tuple[list[int], list[int]]:
    """Return (contact starts, interval midpoints) in 15 fps frame indices."""
    start, fps = int(rally.start_frame), float(rally.fps)
    starts: list[int] = []
    mids: list[int] = []
    for h in rally.hits or []:
        sf, ef = int(h["start_frame"]), int(h["end_frame"])
        s15 = max(0, min(n15 - 1, int(round((sf - start) * FPS15 / fps))))
        e15 = max(0, min(n15 - 1, int(round((ef - start) * FPS15 / fps))))
        starts.append(s15)
        mids.append((s15 + e15) // 2)
    return starts, mids


def check(annotations_dir: pathlib.Path) -> dict:
    """Run the gold upper-bound coverage check on the 20K val split."""
    rallies = load_rallies(annotations_dir)
    bench = benchmark_videos(annotations_dir)
    val = match_split(rallies, bench, val_matches=VAL_MATCHES, seed=SEED)["val"]
    tol = int(round(TOL_S * FPS15))
    rows: list[dict] = []
    for r in val:
        n15 = max(1, int(round((r.end_frame - r.start_frame + 1) / r.fps * FPS15)))
        starts, mids = gold_points(r, n15)
        K = max(1, min(CAP_K, int(round(n15 / FPS15 * 2.0)), n15))
        sel_start = allocate(n15, sorted(set(starts)), K)
        sel_mid = allocate(n15, sorted(set(mids)), K)
        sel_uni = uniform_k_indices(n15, K)
        rows.append({
            "K": K, "n_hits": len(r.hits or []),
            "gold_start": cover(sel_start, starts, tol),
            "uni_start": cover(sel_uni, starts, tol),
            "gold_mid": cover(sel_mid, mids, tol),
            "uni_mid": cover(sel_uni, mids, tol),
        })

    def mean(key: str) -> float:
        return round(float(np.mean([r[key] for r in rows])), 4)

    def paired(gold_key: str, uni_key: str) -> dict:
        diff = np.array([r[gold_key] - r[uni_key] for r in rows])
        lo, hi = bootstrap_ci(diff, n_resamples=2000, confidence=0.95, seed=SEED)
        return {
            "diff_pt": round(float(diff.mean()) * 100, 2),
            "ci95_low_pt": round(lo * 100, 2),
            "ci95_high_pt": round(hi * 100, 2),
            "rallies_gt": int((diff > 0).sum()),
            "rallies_lt": int((diff < 0).sum()),
            "rallies_eq": int((diff == 0).sum()),
        }

    return {
        "n_rallies": len(rows),
        "mean_K_q": round(float(np.mean([r["K"] for r in rows])), 2),
        "mean_gold_hits": round(float(np.mean([r["n_hits"] for r in rows])), 2),
        "tolerance_s": TOL_S,
        "space": "15 fps frame indices; hit coverage = gold hit point within 0.25 s of a selected frame",
        "gold_anchors_vs_contact_start": {
            "hit_centric": mean("gold_start"), "uniform": mean("uni_start"),
        },
        "gold_anchors_vs_interval_midpoint": {
            "hit_centric": mean("gold_mid"), "uniform": mean("uni_mid"),
        },
        "paired_vs_contact_start": paired("gold_start", "uni_start"),
        "paired_vs_interval_midpoint": paired("gold_mid", "uni_mid"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--annotations", type=pathlib.Path, default=ROOT / "data" / "fb20k")
    ap.add_argument("--out", type=pathlib.Path,
                    default=ROOT / "results" / "hit_coverage_gold.json")
    a = ap.parse_args()
    out = check(a.annotations)
    print(json.dumps(out, indent=2))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(out, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
