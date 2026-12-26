#!/usr/bin/env python3
"""W2 stage 2 -- train the hit head and check the detector on FBBench clips.

Reads ``feature_manifest.json`` and ``features/*.pt`` from the feature stage.
Writes, under ``--out``:
  hit_detector.pt          trained HitHead state dict + metadata
  detector_outputs.jsonl   one row per selected FBBench clip (steps, peaks)
  detector_manifest.json   run summary and hit-count diagnostic
  run.log (appended)
"""
from __future__ import annotations

import argparse
import gc
import json
import pathlib
import re
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from bavlm.eval.fbbench import load_questions  # noqa: E402
from bavlm.models.hit_detector import (  # noqa: E402
    HitHead,
    count_parameters,
)
from bavlm.sampling.hit_centric import pick_peaks  # noqa: E402
import w2_common as w2  # noqa: E402

_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def head_loss(model, items, opt=None, device: str = "cpu") -> float:
    """Mean BCE loss over items; updates the model when opt is given."""
    import torch
    import torch.nn.functional as F

    learning = opt is not None
    model.train(learning)
    total = 0.0
    count = 0
    with torch.set_grad_enabled(learning):
        for item in items:
            x = item["features"].float().to(device)
            y = item["labels"].float().to(device)
            if learning:
                opt.zero_grad()
            loss = F.binary_cross_entropy(model(x), y)
            if learning:
                loss.backward()
                opt.step()
            total += float(loss.item())
            count += 1
    return total / max(count, 1)


def label_contacts(labels, eps: float = 0.995) -> list[int]:
    """Contact steps = positions where the point target reaches its 1.0 peak."""
    import numpy as np

    y = np.asarray(labels, dtype=float).ravel()
    return [int(j) for j in np.flatnonzero(y >= eps)]


def frame_ap(probs_list, contacts_list, tol: int = 0) -> float | None:
    """Pooled frame average precision for contact steps (tol widens them)."""
    import numpy as np

    ys, ss = [], []
    for probs, contacts in zip(probs_list, contacts_list):
        p = np.asarray(probs, dtype=float).ravel()
        y = np.zeros(len(p), dtype=float)
        for c in contacts:
            lo = max(0, int(c) - tol)
            hi = min(len(y) - 1, int(c) + tol)
            if lo <= hi:
                y[lo:hi + 1] = 1.0
        ys.append(y)
        ss.append(p)
    y = np.concatenate(ys)
    s = np.concatenate(ss)
    npos = float(y.sum())
    if npos <= 0:
        return None
    order = np.argsort(-s, kind="mergesort")
    y = y[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1.0 - y)
    prec = tp / np.maximum(tp + fp, 1e-12)
    rec = tp / npos
    return float(np.sum(np.diff(np.concatenate([[0.0], rec])) * prec))


def peak_metrics(probs_list, contacts_list, fps: float) -> dict:
    """Peak recall/precision and localization error against contact steps."""
    import numpy as np

    covered = total = 0
    matched_peaks = 0
    n_peaks = 0
    errs: list[float] = []
    tol = 0.4
    for probs, contacts in zip(probs_list, contacts_list):
        peaks = pick_peaks(probs, fps=fps, min_distance_s=0.3, threshold=0.5)
        n_peaks += len(peaks)
        used = set()
        for c in contacts:
            total += 1
            near = [p for p in peaks if abs(p - c) <= tol * fps]
            if near:
                covered += 1
                best = min(near, key=lambda p: abs(p - c))
                used.add(best)
                errs.append(abs(best - c) / fps)
        matched_peaks += len(used)
    return {
        "n_contacts": total,
        "recall_within_0.4s": round(covered / max(total, 1), 4),
        "n_peaks": n_peaks,
        "peak_precision_within_0.4s": round(matched_peaks / max(n_peaks, 1), 4) if n_peaks else None,
        "loc_median_s": round(float(np.median(errs)), 3) if errs else None,
        "loc_within_0.4s": round(float(np.mean(np.array(errs) <= tol)), 4) if errs else None,
    }


def evaluate_detector(model, items: list, device: str) -> dict:
    """Frame AP and peak localization on a list of feature items."""
    import torch

    model.eval()
    probs_list, contacts_list = [], []
    with torch.no_grad():
        for item in items:
            x = item["features"].float().to(device)
            p = model(x).cpu().numpy().ravel()
            probs_list.append(p)
            contacts_list.append(label_contacts(item["labels"]))
    fps = w2.FPS_FEAT / w2.STRIDE
    out = {
        "frame_ap": None if frame_ap(probs_list, contacts_list, 0) is None else round(frame_ap(probs_list, contacts_list, 0), 4),
        "frame_ap_tol1": None if frame_ap(probs_list, contacts_list, 1) is None else round(frame_ap(probs_list, contacts_list, 1), 4),
    }
    out.update(peak_metrics(probs_list, contacts_list, fps))
    return out


def resolve_feature(out: pathlib.Path, entry: dict) -> pathlib.Path:
    p = pathlib.Path(entry["file"])
    return p if p.is_absolute() else out / p


def train_detector(out: pathlib.Path, manifest: list, retrain: bool,
                   device: str = "cpu") -> pathlib.Path:
    import torch

    detector_path = out / "hit_detector.pt"
    if detector_path.exists() and not retrain:
        try:
            meta = torch.load(detector_path, map_location="cpu", weights_only=False)
        except Exception:
            meta = {}
        version = int(meta.get("feature_version", 0) or 0)
        head_version = int(meta.get("head_version", 0) or 0)
        if (version == w2.FEATURE_VERSION and head_version == w2.HEAD_VERSION
                and meta.get("state_dict") is not None
                and "feat_mean" in meta["state_dict"]):
            w2.log(f"detector already exists, reusing {detector_path}")
            return detector_path
        w2.log(f"ignoring stale detector (feature_version={version}, "
               f"head_version={head_version} != {w2.FEATURE_VERSION}, {w2.HEAD_VERSION})")

    train_items, val_items = [], []
    for m in manifest:
        item = torch.load(resolve_feature(out, m), map_location="cpu")
        (train_items if m["split"] == "train" else val_items).append(item)
    w2.log(f"train items={len(train_items)} val items={len(val_items)}")

    # Per-dimension train statistics for HitHead input normalization.
    in_dim = int(train_items[0]["features"].shape[-1]) if train_items else 768
    total = 0
    ssum = torch.zeros(in_dim, dtype=torch.float64)
    ssq = torch.zeros(in_dim, dtype=torch.float64)
    for item in train_items:
        x = item["features"].float()
        ssum += x.sum(dim=0).double()
        ssq += (x * x).sum(dim=0).double()
        total += int(x.shape[0])
    mean = (ssum / max(total, 1)).float()
    var = (ssq / max(total, 1) - (ssum / max(total, 1)) ** 2).clamp_min(1e-12)
    std = var.sqrt().float()

    model = HitHead(in_dim=in_dim)
    model.set_feature_stats(mean, std)
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=w2.LR)
    best_ap = -1.0
    best_val = float("inf")
    best_metrics: dict = {}
    best_state = None
    bad = 0
    for epoch in range(w2.EPOCHS):
        tr_loss = head_loss(model, train_items, opt, device)
        val_loss = head_loss(model, val_items, None, device)
        metrics = evaluate_detector(model, val_items, device)
        ap = metrics.get("frame_ap") or 0.0
        w2.log(
            f"epoch {epoch + 1}/{w2.EPOCHS} train_loss={tr_loss:.4f} val_loss={val_loss:.4f} "
            f"val_frame_ap={ap:.4f} recall0.4={metrics.get('recall_within_0.4s')} "
            f"loc_med={metrics.get('loc_median_s')}"
        )
        if ap > best_ap:
            best_ap = ap
            best_val = val_loss
            best_metrics = dict(metrics)
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= w2.PATIENCE:
                w2.log("early stop")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save(
        {"state_dict": model.state_dict(), "val_loss": best_val,
         "val_metrics": best_metrics,
         "params": count_parameters(model),
         "feature_version": w2.FEATURE_VERSION,
         "head_version": w2.HEAD_VERSION,
         "target": {"kind": "point_start", "radius_steps": w2.TARGET_RADIUS_STEPS},
         "fps_feat": w2.FPS_FEAT, "stride": w2.STRIDE, "clip_len": w2.CLIP_LEN},
        detector_path,
    )
    w2.log(f"saved detector {detector_path} val_loss={best_val:.4f} val_metrics={json.dumps(best_metrics)}")
    return detector_path


def gold_count(question):
    """Numeric gold answer for hitting-count questions, else None."""
    if question.subtask != "hitting count":
        return None
    idx = ord(question.answer) - ord("A")
    if not 0 <= idx < len(question.options):
        return None
    m = _NUM.search(str(question.options[idx]))
    try:
        return float(m.group()) if m else None
    except ValueError:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("/kaggle/working/w2"))
    ap.add_argument("--retrain", action="store_true", help="retrain even if hit_detector.pt exists")
    ap.add_argument("--val-only", action="store_true",
                    help="train and report val frame AP only; skip the FBBench pass")
    a = ap.parse_args()
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    w2.set_logfile(out / "run.log")

    manifest_path = out / "feature_manifest.json"
    if not manifest_path.exists():
        raise SystemExit(f"missing {manifest_path}; run scripts/08_w2_features.py first")
    manifest = json.loads(manifest_path.read_text())

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    w2.log(f"stage=detector-check device={device} feature_version={w2.FEATURE_VERSION}")
    detector_path = train_detector(out, manifest, a.retrain, device)

    state = torch.load(detector_path, map_location="cpu", weights_only=False)
    if a.val_only:
        vm_out = {"feature_version": state.get("feature_version"), "val_loss": state.get("val_loss"),
                  "val_metrics": state.get("val_metrics"), "target": state.get("target")}
        (out / "val_metrics.json").write_text(json.dumps(vm_out, indent=2))
        w2.log(f"val-only check: {json.dumps(vm_out)}")
        w2.log("stage val-check done")
        return 0

    det_model = HitHead(in_dim=int(state["state_dict"]["feat_mean"].shape[0]))
    det_model.load_state_dict(state["state_dict"])
    det_model.eval().to(device)

    # ---- load VideoMAE for FBBench clips ----
    vm_dir = w2.find_model_dir()
    if vm_dir is None:
        vm_dir = "MCG-NJU/videomae-base"
        w2.log("videomae not found locally; will download from HF")
    w2.log(f"videomae dir={vm_dir}")
    from transformers import AutoModel

    vm = AutoModel.from_pretrained(str(vm_dir)).to(device).eval()

    bench_dir = w2.download_fbbench(out)
    questions = load_questions(bench_dir)
    w2.log(f"loaded {len(questions)} fbbench questions")
    selected_qs = w2.select_questions(questions)
    w2.log(f"selected {len(selected_qs)} questions")

    # ---- detector pass on FBBench clips ----
    from huggingface_hub import hf_hub_download

    det_out = out / "detector_outputs.jsonl"
    existing = w2.latest_by_qid(det_out)
    done = {qid for qid, row in existing.items() if not row.get("error")}
    w2.log(f"resuming detector: {len(done)} done, {len(existing) - len(done)} failed will retry")

    with det_out.open("a") as fh:
        for qi, q in enumerate(selected_qs, 1):
            if q.qid in done:
                continue
            t0 = time.time()
            row = {
                "qid": q.qid, "clip_id": q.clip_id, "domain": q.domain,
                "subtask": q.subtask, "gold_count": gold_count(q),
                "native_fps": None, "n_frames_15": None, "n_steps": None,
                "peaks": [], "error": None,
            }
            local = None
            try:
                local = hf_hub_download(
                    w2.BENCH_REPO,
                    filename=f"hf_video_clips_qa/{q.clip_id}.mp4",
                    repo_type="dataset",
                    revision=w2.BENCH_REV,
                    local_dir=str(bench_dir),
                )
                # Same GPU preprocessing as the feature stage: no PIL frames,
                # no full-clip decode in RAM (host OOM kills were seen with it).
                vr = w2.FrameReader(local)
                native_fps = float(vr.get_avg_fps()) or 30.0
                total = len(vr)
                uniq, _ = w2.indices_15fps(0, total - 1, native_fps)
                n_steps = len(range(0, len(uniq), w2.STRIDE))
                feats = w2.extract_features_gpu(
                    lambda idx: vr.get_batch(idx), uniq, n_steps, vm, device
                )
                del vr
                row["native_fps"] = native_fps
                row["n_frames_15"] = len(uniq)

                with torch.no_grad():
                    probs = det_model(feats.to(device).float()).cpu().numpy().ravel()
                peaks = pick_peaks(probs, fps=w2.FPS_FEAT / w2.STRIDE,
                                   min_distance_s=0.3, threshold=0.5)
                row["n_steps"] = int(len(probs))
                row["peaks"] = [int(p) for p in peaks]
            except Exception as e:
                row["error"] = f"{type(e).__name__}: {e}"
            finally:
                if local is not None:
                    try:
                        pathlib.Path(local).unlink()
                    except OSError:
                        pass
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            row["seconds"] = round(time.time() - t0, 3)
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            done.add(q.qid)
            if qi <= 5 or qi % 25 == 0 or row["error"]:
                w2.log(
                    f"{qi}/{len(selected_qs)} {q.qid} steps={row['n_steps']} "
                    f"peaks={len(row['peaks'])} {row['seconds']}s error={row['error']}"
                )
    w2.log("detector pass done")

    # ---- summary + hit-count diagnostic ----
    rows = list(w2.latest_by_qid(det_out).values())
    w2.compact_jsonl(det_out, rows)
    errors = sum(1 for r in rows if r.get("error"))
    pairs = [(len(r["peaks"]), r["gold_count"]) for r in rows
             if not r.get("error") and r.get("gold_count") is not None]
    corr = None
    if len(pairs) >= 3:
        import numpy as np

        x = np.array([p[0] for p in pairs], dtype=float)
        y = np.array([p[1] for p in pairs], dtype=float)
        if x.std() > 0 and y.std() > 0:
            corr = round(float(np.corrcoef(x, y)[0, 1]), 4)
    summary = {
        "n_questions": len(rows),
        "n_errors": errors,
        "mean_peaks": round(sum(len(r["peaks"]) for r in rows) / max(len(rows), 1), 3),
        "val_loss": state.get("val_loss"),
        "val_metrics": state.get("val_metrics"),
        "feature_version": state.get("feature_version"),
        "target": state.get("target"),
        "params": state.get("params"),
        "fps_feat": w2.FPS_FEAT,
        "stride": w2.STRIDE,
        "clip_len": w2.CLIP_LEN,
        "revision": w2.BENCH_REV,
        "hitcount_diagnostic": {
            "n": len(pairs),
            "pearson_peaks_vs_gold": corr,
            "mean_detected_peaks": round(sum(p[0] for p in pairs) / len(pairs), 3) if pairs else None,
            "mean_gold_count": round(sum(p[1] for p in pairs) / len(pairs), 3) if pairs else None,
        },
    }
    (out / "detector_manifest.json").write_text(json.dumps(summary, indent=2))
    w2.log(f"detector summary: {json.dumps(summary)}")
    w2.log("stage detector-check done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
