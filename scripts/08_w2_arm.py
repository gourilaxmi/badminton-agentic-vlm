#!/usr/bin/env python3
"""W2 stage 3 -- run the hit-centric VLM arm from saved detector outputs.

Reads ``detector_outputs.jsonl`` and the trained detector metadata from the
detector-check stage, plus ``fbbench/`` annotations. Decodes each clip at
~15 fps only to write the selected frames, then queries the VLM.

Writes, under ``--out``:
  hc_frames/<clip_id>/*.jpg
  results/hit_centric_arm.jsonl
  results/hit_centric_arm_scores.json
  run.log (appended)
"""
from __future__ import annotations

import argparse
import gc
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from bavlm.eval.fbbench import load_questions, score  # noqa: E402
from bavlm.models.backend import build_backend  # noqa: E402
from bavlm.sampling.hit_centric import hit_centric_indices  # noqa: E402
import w2_common as w2  # noqa: E402


def load_kq_map(out: pathlib.Path, e06_arg) -> dict[str, int]:
    """K_q per clip: frame count from the uniform 2 FPS baseline (e06)."""
    import urllib.request

    candidates = []
    if e06_arg is not None:
        candidates.append(pathlib.Path(e06_arg))
    candidates.append(out / "e06.jsonl")
    ep = next((p for p in candidates if p.exists()), None)
    if ep is None:
        try:
            ep = out / "e06.jsonl"
            urllib.request.urlretrieve(w2.E06_URL, ep)
        except Exception as e:
            w2.log(f"K_q download failed: {e}")
            return {}
    kq_map = {r["clip_id"]: r["n_frames"] for r in w2.read_jsonl(ep) if "clip_id" in r}
    w2.log(f"loaded K_q for {len(kq_map)} clips from {ep}")
    return kq_map


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("/kaggle/working/w2"))
    ap.add_argument("--e06", type=pathlib.Path, default=None,
                    help="local e06 JSONL for K_q (default: <out>/e06.jsonl or fetch)")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    w2.set_logfile(out / "run.log")

    det_out = out / "detector_outputs.jsonl"
    if not det_out.exists():
        raise SystemExit(f"missing {det_out}; run scripts/08_w2_detector.py first")
    det_rows = list(w2.latest_by_qid(det_out).values())
    if a.limit is not None:
        det_rows = det_rows[:a.limit]
    w2.log(f"stage=arm detector rows={len(det_rows)}")

    bench_dir = w2.download_fbbench(out)
    questions = load_questions(bench_dir)
    q_by_id = {q.qid: q for q in questions}
    missing = [r["qid"] for r in det_rows if r["qid"] not in q_by_id]
    if missing:
        raise SystemExit(f"{len(missing)} detector rows have no matching question, e.g. {missing[0]}")

    kq_map = load_kq_map(out, a.e06)

    results_dir = out / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    hc_frames_root = out / "hc_frames"
    hc_frames_root.mkdir(parents=True, exist_ok=True)
    results_path = results_dir / "hit_centric_arm.jsonl"
    existing = w2.latest_by_qid(results_path)
    done = {qid for qid, row in existing.items() if not row.get("error")}
    w2.log(f"resuming: {len(done)} done, {len(existing) - len(done)} failed will retry")

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    w2.log(f"device={device}")

    from huggingface_hub import hf_hub_download
    from PIL import Image

    backend = build_backend({
        "hf_id": w2.MODEL_ID,
        "dtype": "float16",
        "max_frames": 100,
        "short_side": 448,
        "max_memory": {0: "10GiB", 1: "11GiB"},
    })

    with results_path.open("a") as fh:
        for qi, det in enumerate(det_rows, 1):
            q = q_by_id[det["qid"]]
            if q.qid in done:
                continue
            t0 = time.time()
            try:
                local = hf_hub_download(
                    w2.BENCH_REPO,
                    filename=f"hf_video_clips_qa/{q.clip_id}.mp4",
                    repo_type="dataset",
                    revision=w2.BENCH_REV,
                    local_dir=str(bench_dir),
                )
            except Exception as e:
                w2.log(f"download failed {q.clip_id}: {e}")
                continue

            try:
                vr = w2.FrameReader(local)
                native_fps = float(vr.get_avg_fps()) or det.get("native_fps") or 30.0
                total = len(vr)
                uniq, _ = w2.indices_15fps(0, total - 1, native_fps)
                n_frames_15 = len(uniq)
            except Exception as e:
                w2.log(f"decode failed {q.clip_id}: {e}")
                try:
                    pathlib.Path(local).unlink()
                except OSError:
                    pass
                continue

            peaks = det.get("peaks") or []
            n_steps = int(det.get("n_steps") or len(det.get("probs") or []) or 0)
            if n_steps:
                Tfeat = max(1, n_steps)
            else:
                Tfeat = max(1, (n_frames_15 + w2.STRIDE - 1) // w2.STRIDE)

            K = kq_map.get(q.clip_id)
            if K is None:
                K = max(1, min(25, int(round(n_frames_15 / w2.FPS_FEAT * 2.0))))
            K = max(1, min(K, n_frames_15))

            selected_frame_indices = []
            for c in hit_centric_indices(Tfeat, w2.FPS_FEAT / w2.STRIDE, peaks, K):
                fi = min(n_frames_15 - 1, max(0, c * w2.STRIDE))
                if fi not in selected_frame_indices:
                    selected_frame_indices.append(fi)
            for i in range(n_frames_15):
                if len(selected_frame_indices) >= K:
                    break
                if i not in selected_frame_indices:
                    selected_frame_indices.append(i)
            selected_frame_indices = selected_frame_indices[:K]

            # Decode only the selected frames; the clip is never held in RAM.
            try:
                batch = vr.get_batch([uniq[fi] for fi in selected_frame_indices])
                del vr
            except Exception as e:
                w2.log(f"decode failed {q.clip_id}: {e}")
                try:
                    pathlib.Path(local).unlink()
                except OSError:
                    pass
                continue

            clip_dir = hc_frames_root / q.clip_id
            clip_dir.mkdir(parents=True, exist_ok=True)
            for old in clip_dir.glob("*.jpg"):
                old.unlink()
            selected_paths = []
            for i, (fi, frame) in enumerate(zip(selected_frame_indices, batch)):
                ms = int(round(fi / w2.FPS_FEAT * 1000))
                p = clip_dir / f"{i:03d}_{ms:07d}.jpg"
                Image.fromarray(frame).save(p, quality=88)
                selected_paths.append(str(p))
            del batch

            letters = "".join(chr(ord("A") + k) for k in range(q.n_options))
            try:
                pred = backend.generate(selected_paths, q.prompt, choices=letters)
                err = backend.last_stats.get("error")
            except Exception as e:
                pred, err = None, f"exc:{type(e).__name__}"
            s = backend.last_stats or {}
            row = {
                "qid": q.qid,
                "clip_id": q.clip_id,
                "domain": q.domain,
                "subtask": q.subtask,
                "gold": q.answer,
                "pred": pred,
                "seconds": round(time.time() - t0, 3),
                "n_frames": s.get("n_frames"),
                "input_tokens": s.get("input_tokens"),
                "visual_tokens": s.get("visual_tokens"),
                "fps": s.get("fps"),
                "choice_logprobs": None if err else s.get("choice_logprobs"),
                "error": err,
                "K_q": K,
                "peaks": peaks,
            }
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            done.add(q.qid)
            if qi <= 5 or qi % 25 == 0 or err:
                w2.log(
                    f"{qi}/{len(det_rows)} {q.qid} gold {q.answer} pred {pred} "
                    f"{s.get('n_frames')} frames {s.get('input_tokens')} tok"
                    + (f" ERROR {err}" if err else "")
                )
            try:
                pathlib.Path(local).unlink()
            except OSError:
                pass
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    w2.log("fbbench hit-centric arm done")

    # ---- score ----
    rows = list(w2.latest_by_qid(results_path).values())
    w2.compact_jsonl(results_path, rows)
    sc = score(rows)
    w2.log("scores:")
    for d, m in sc["by_domain"].items():
        w2.log(f"  {d}: n={m['n']} acc={m['accuracy']:.4f}")
    w2.log(f"  overall: n={sc['n']} acc={sc['overall']:.4f}")
    (results_dir / "hit_centric_arm_scores.json").write_text(json.dumps(sc, indent=2))
    w2.log("stage arm done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
