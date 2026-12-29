#!/usr/bin/env python3
"""W2 stage 1 -- extract VideoMAE features for 20K train/val rallies.

Writes, under ``--out``:
  features/<rally_id>.pt   {"features", "labels", "rally_id", "video", "split",
                            "n15", "feature_version", "target"}
  feature_manifest.json    list of saved feature files with split metadata
  run.log
"""
from __future__ import annotations

import argparse
import gc
import json
import pathlib
import shutil
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from bavlm.data.splits import benchmark_videos, load_rallies, match_split  # noqa: E402
from bavlm.sampling.hit_centric import point_hit_labels  # noqa: E402
import w2_common as w2  # noqa: E402


def feature_file_ok(path: pathlib.Path, version: int) -> bool:
    """True if a saved .pt already has the current feature/target version."""
    import torch

    if not path.exists():
        return False
    try:
        item = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        return False
    return int(item.get("feature_version", 0) or 0) == int(version)


def extract_rally_features(vr, rally, vm, device):
    """Return (features [T, D] cpu, labels [T], n15) for one rally."""
    import time

    import torch

    native_fps = float(vr.get_avg_fps()) or 25.0
    start, end = int(rally.start_frame), int(rally.end_frame)
    uniq, n15 = w2.indices_15fps(start, end, native_fps)
    n = len(uniq)
    w2.log(f"    indices n15={n15} uniq={n}")

    # Stream small decode windows so a long rally never holds every frame.
    t0 = time.time()
    T = len(range(0, n, w2.STRIDE))
    feats = w2.extract_features_gpu(
        lambda idx: vr.get_batch(idx), uniq, T, vm, device
    )
    T = int(feats.shape[0])
    w2.log(f"    extracted {T} clips in {time.time() - t0:.1f}s")
    w2.log(f"    features shape={tuple(feats.shape)}")

    # Hit intervals tile the rally, so the contact is the interval start step.
    contacts = []
    for h in (rally.hits or []):
        sf = int(h.get("start_frame", start)) - start
        s15 = max(0, min(n15 - 1, int(round(sf * w2.FPS_FEAT / native_fps))))
        contacts.append(min(T - 1, s15 // w2.STRIDE))
    labels = point_hit_labels(contacts, T, radius=w2.TARGET_RADIUS_STEPS)
    w2.log(f"    labels T={T} contacts={len(contacts)} target_sum={labels.sum():.1f}")
    return feats, torch.tensor(labels, dtype=torch.float32), n15


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("/kaggle/working/w2"))
    a = ap.parse_args()
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    w2.set_logfile(out / "run.log")
    feat_root = out / "features"
    feat_root.mkdir(parents=True, exist_ok=True)

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    w2.log(f"stage=features device={device} feature_version={w2.FEATURE_VERSION}")

    # ---- 20K annotations + split ----
    ann = w2.download_20k(out)
    rallies = load_rallies(ann)
    bench = benchmark_videos(ann)
    split = match_split(rallies, bench, val_matches=w2.VAL_MATCHES, seed=w2.SEED)
    train_rallies, val_rallies = split["train"], split["val"]
    w2.log(f"train rallies={len(train_rallies)} val rallies={len(val_rallies)}")

    # Rebuild the manifest from disk first: saved features are reused even if
    # this run cannot decode the video or load VideoMAE.
    manifest = []
    missing_by_video = {}
    all_rallies = [(r, "train") for r in train_rallies] + [(r, "val") for r in val_rallies]
    for r, sp in all_rallies:
        rid = f"{r.video.removesuffix('.mp4')}_{r.start_frame}_{r.end_frame}"
        rel_file = f"features/{rid}.pt"
        entry = {"file": rel_file, "split": sp, "video": r.video, "rally_id": rid}
        if feature_file_ok(feat_root / f"{rid}.pt", w2.FEATURE_VERSION):
            manifest.append(entry)
        else:
            missing_by_video.setdefault(r.video, []).append((r, sp, rid, feat_root / f"{rid}.pt", entry))
    w2.log(f"existing features={len(manifest)} missing={sum(len(v) for v in missing_by_video.values())}")

    if missing_by_video:
        # ---- load VideoMAE ----
        vm_dir = w2.find_model_dir()
        if vm_dir is None:
            vm_dir = "MCG-NJU/videomae-base"
            w2.log("videomae not found locally; will download from HF")
        w2.log(f"videomae dir={vm_dir}")
        from transformers import AutoModel

        vm = AutoModel.from_pretrained(str(vm_dir)).to(device).eval()

        for video, items in sorted(missing_by_video.items()):
            w2.log(f"processing video {video} ({len(items)} rallies)")
            vpath = w2.ensure_video(video, ann / "videos")
            try:
                vr = w2.FrameReader(vpath)
            except Exception as e:
                w2.log(f"decord failed for {video}: {e}")
                continue
            for r, sp, rid, out_file, entry in items:
                w2.log(f"  start {rid} nframes~{r.end_frame - r.start_frame + 1}")
                try:
                    feats, labels, n15 = extract_rally_features(vr, r, vm, device)
                except Exception as e:
                    w2.log(f"feature failed {rid}: {type(e).__name__}: {e}")
                    continue
                torch.save(
                    {"features": feats, "labels": labels, "rally_id": rid,
                     "video": video, "split": sp, "n15": n15,
                     "feature_version": w2.FEATURE_VERSION, "target": "point_start"},
                    out_file,
                )
                manifest.append(entry)
                w2.log(f"  saved {rid} feats={tuple(feats.shape)}")
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            del vr
            try:
                vpath.unlink()
            except OSError:
                pass
            w2.log(f"finished video {video}")

    manifest.sort(key=lambda m: m["file"])
    manifest_path = out / "feature_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    w2.log(f"manifest entries={len(manifest)}")
    shutil.rmtree(ann / "videos", ignore_errors=True)
    w2.log("stage features done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
