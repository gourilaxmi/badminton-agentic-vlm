#!/usr/bin/env python3
"""W2 gate B1 selection check -- hit coverage on the 20K val split.

Re-derives ``results/hit_coverage_detected.json``:
for every val rally, select K_q frames with the hit-centric arm rule (detected
peaks -> frames, top up to K_q) and with uniform at the same K_q, then measure
how many gold hits have a selected frame within 0.25 s. K_q follows the arm:
min(25, round(duration_s * 2), n15), measured in 15 fps frames.

Coverage is reported against two gold points because the head is trained on
hit contacts (interval start), while the earlier gold check used interval
midpoints. Gold anchors (midpoints) and uniform are also reported for reference.

Inputs are the W2 artifacts: ``feature_manifest.json``, the val feature .pt
files and ``hit_detector.pt`` (see scripts/w2_common.py). Use ``--fetch`` to
download them from the Kaggle kernel output first.

Usage:
    python scripts/08_w2_coverage.py --fetch --features .cache/w2 \
        --out results/hit_coverage_detected.json

    python scripts/08_w2_coverage.py --features /kaggle/working/w2 \
        --annotations data/fb20k --out results/hit_coverage_detected.json
"""
from __future__ import annotations

import argparse
import base64
import json
import pathlib
import sys
import urllib.request

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bavlm.data.splits import load_rallies  # noqa: E402
from bavlm.models.hit_detector import HitHead  # noqa: E402
from bavlm.sampling.hit_centric import (  # noqa: E402
    allocate, hit_centric_indices, pick_peaks, uniform_k_indices,
)

FPS15 = 15.0
FPS_FEAT = 7.5
STRIDE = 2
TOL_S = 0.25
CAP_K = 25
KERNEL_OUTPUT = (
    "https://www.kaggle.com/api/v1/kernels/output"
    "?userName=amalvpratish&kernelSlug=finebadminton-hit-features"
)


# ----------------------------------------------------------------- artifact fetch
def _auth_header() -> dict[str, str]:
    """Basic auth header from ~/.kaggle/kaggle.json."""
    cred = json.loads((pathlib.Path.home() / ".kaggle" / "kaggle.json").read_text())
    token = base64.b64encode(f"{cred['username']}:{cred['key']}".encode()).decode()
    return {"Authorization": "Basic " + token}


def _list_output(header: dict[str, str]) -> dict[str, str]:
    """Map ``w2/<name>`` to download URL for every kernel output file."""
    out: dict[str, str] = {}
    token = None
    while True:
        url = KERNEL_OUTPUT + (f"&pageToken={token}" if token else "")
        req = urllib.request.Request(url, headers=header)
        data = json.loads(urllib.request.urlopen(req, timeout=60).read())
        for f in data.get("files", []):
            name = f.get("fileNameNullable") or ""
            if not name.startswith("w2/"):
                name = "w2/" + name
            if f.get("urlNullable"):
                out[name] = f["urlNullable"]
        token = data.get("nextPageToken")
        if not token:
            return out


def _download(url: str, dst: pathlib.Path, header: dict[str, str]) -> None:
    """Download one file unless a non-empty copy already exists."""
    if dst.exists() and dst.stat().st_size > 0:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers=header)
    dst.write_bytes(urllib.request.urlopen(req, timeout=300).read())


def fetch_kaggle(features_dir: pathlib.Path, log) -> None:
    """Fetch the val feature files and the detector from the kernel output."""
    header = _auth_header()
    files = _list_output(header)
    man_path = features_dir / "feature_manifest.json"
    _download(files["w2/feature_manifest.json"], man_path, header)
    manifest = json.loads(man_path.read_text())
    val = [m for m in manifest if m.get("split") == "val"]
    log(f"fetch: {len(val)} val rallies")
    for m in val:
        name = pathlib.Path(m["file"]).name
        _download(files["w2/features/" + name], features_dir / "features" / name, header)
    _download(files["w2/hit_detector.pt"], features_dir / "hit_detector.pt", header)


# ----------------------------------------------------------------- coverage
def cover(selected: list[int], points: list[int], tol: int) -> float:
    """Fraction of gold points within ``tol`` frames of a selected frame."""
    if not points:
        return 1.0
    return float(np.mean([any(abs(p - s) <= tol for s in selected) for p in points]))


def feature_path(features_dir: pathlib.Path, entry: dict) -> pathlib.Path:
    """Locate a feature .pt named in the manifest."""
    rel = pathlib.Path(entry["file"])
    candidates = [
        features_dir / rel,
        features_dir / "features" / rel,
        features_dir / "features" / rel.name,
        features_dir / rel.name,
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(f"feature file not found for {entry.get('rally_id')}: {rel}")


def rally_key(rally) -> str:
    """Manifest rally_id form: <video without .mp4>_<start>_<end>."""
    return f"{rally.video.removesuffix('.mp4')}_{rally.start_frame}_{rally.end_frame}"


def arm_selection(probs: np.ndarray, T: int, K: int, n15: int) -> list[int]:
    """Detector peaks -> 15 fps frames, same rule as scripts/08_w2_arm.py."""
    peaks = pick_peaks(probs, fps=FPS_FEAT, min_distance_s=0.3, threshold=0.5)
    sel: list[int] = []
    for c in hit_centric_indices(T, FPS_FEAT, peaks, K):
        fi = min(n15 - 1, max(0, c * STRIDE))
        if fi not in sel:
            sel.append(fi)
    for i in range(n15):
        if len(sel) >= K:
            break
        if i not in sel:
            sel.append(i)
    return sel[:K]


def check(features_dir: pathlib.Path, annotations_dir: pathlib.Path,
          detector_path: pathlib.Path, log) -> dict:
    """Run the selection check and return the result dict."""
    rallies = {rally_key(r): r for r in load_rallies(annotations_dir)}
    manifest = json.loads((features_dir / "feature_manifest.json").read_text())
    val = [m for m in manifest if m.get("split") == "val"]

    state = torch.load(detector_path, map_location="cpu", weights_only=False)
    sd = state["state_dict"]
    model = HitHead(in_dim=int(sd["feat_mean"].shape[0]))
    model.load_state_dict(sd)
    model.eval()
    vm = state.get("val_metrics") or {}
    log(f"detector head_version={state.get('head_version')} val_frame_ap={vm.get('frame_ap')}")

    tol = int(round(TOL_S * FPS15))
    rows: list[dict] = []
    for m in val:
        item = torch.load(feature_path(features_dir, m), map_location="cpu", weights_only=False)
        x = item["features"].float()
        T, n15 = int(x.shape[0]), int(item["n15"])
        with torch.no_grad():
            probs = model(x).numpy().ravel()

        r = rallies[m["rally_id"]]
        start, fps = int(r.start_frame), float(r.fps)
        hits = r.hits or []
        starts: list[int] = []
        mids: list[int] = []
        for h in hits:
            sf, ef = int(h["start_frame"]), int(h["end_frame"])
            s15 = max(0, min(n15 - 1, int(round((sf - start) * FPS15 / fps))))
            e15 = max(0, min(n15 - 1, int(round((ef - start) * FPS15 / fps))))
            starts.append(s15)
            mids.append((s15 + e15) // 2)

        K = max(1, min(CAP_K, int(round(n15 / FPS15 * 2.0)), n15))
        sel = arm_selection(probs, T, K, n15)
        n_peaks = len(pick_peaks(probs, fps=FPS_FEAT, min_distance_s=0.3, threshold=0.5))
        sel_gold = allocate(n15, sorted(set(mids)), K)
        sel_uni = uniform_k_indices(n15, K)
        rows.append({
            "K": K, "n_hits": len(hits), "n_peaks": n_peaks,
            "det_start": cover(sel, starts, tol), "uni_start": cover(sel_uni, starts, tol),
            "det_mid": cover(sel, mids, tol), "uni_mid": cover(sel_uni, mids, tol),
            "gold_mid": cover(sel_gold, mids, tol), "gold_start": cover(sel_gold, starts, tol),
        })

    def mean(key: str) -> float:
        return round(float(np.mean([r[key] for r in rows])), 4)

    return {
        "n_rallies": len(rows),
        "mean_K_q": round(float(np.mean([r["K"] for r in rows])), 2),
        "mean_peaks": round(float(np.mean([r["n_peaks"] for r in rows])), 2),
        "mean_gold_hits": round(float(np.mean([r["n_hits"] for r in rows])), 2),
        "tolerance_s": TOL_S,
        "space": "15 fps frame indices; hit coverage = gold hit point within 0.25 s of a selected frame",
        "detected_peaks_vs_contact_start": {"hit_centric": mean("det_start"), "uniform": mean("uni_start")},
        "detected_peaks_vs_interval_midpoint": {"hit_centric": mean("det_mid"), "uniform": mean("uni_mid")},
        "gold_anchors_vs_interval_midpoint": {"hit_centric": mean("gold_mid"), "uniform": mean("uni_mid")},
        "rallies_det_start_gt_uniform": int(sum(r["det_start"] > r["uni_start"] for r in rows)),
        "rallies_det_start_lt_uniform": int(sum(r["det_start"] < r["uni_start"] for r in rows)),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--features", type=pathlib.Path, required=True,
                    help="dir with feature_manifest.json, val features and hit_detector.pt")
    ap.add_argument("--annotations", type=pathlib.Path, default=ROOT / "data" / "fb20k")
    ap.add_argument("--detector", type=pathlib.Path, default=None,
                    help="default: <features>/hit_detector.pt")
    ap.add_argument("--out", type=pathlib.Path,
                    default=ROOT / "results" / "hit_coverage_detected.json")
    ap.add_argument("--fetch", action="store_true",
                    help="download val features + detector from the Kaggle kernel output")
    a = ap.parse_args()

    log = lambda msg: print(msg, flush=True)  # noqa: E731
    a.features.mkdir(parents=True, exist_ok=True)
    if a.fetch:
        fetch_kaggle(a.features, log)
    detector = a.detector or (a.features / "hit_detector.pt")
    out = check(a.features, a.annotations, detector, log)
    print(json.dumps(out, indent=2))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(out, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
