#!/usr/bin/env python3
"""W4 -- harness-equivalence check: uniform-K inside the new agent harness.

Runs the agent harness's scored answer step (`answer_prompt` with no evidence,
`short_side=448`, `crop="full"`, explicit timestamps, log-prob letter scoring)
on uniformly sampled frames for the same 500-question subset as e06.

The frames mirror the e06 baseline: 2 FPS from the clip's native fps, the
uniform 25-frame cap applied by `backend.load_frames`, and K_q = e06 n_frames
frames selected per question (rule 4).

Two frame sources:
  pool   decode from the clip at native fps (same `decode_pool` as the W3/W4
         agent arm), then pick the uniform 2 FPS frames and cap at K_q.
  cache  read the committed e06 frame cache (`gourilakshmi05/finebadminton-
         frame-cache`, 2 FPS, short side 448), the exact JPEGs e06 saw, capped
         at K_q. Removes the decode/re-encode/resize path, so the only
         difference from e06 left is the harness answer step itself (prompt
         assembly, explicit timestamps).

The gate passes when uniform-K matches e06 within +-2 pts overall and +-3 pts
per domain.

Writes under --out:
  results/uniform_k_arm.jsonl         pool rows (resumable, appended)
  results/uniform_k_arm_scores.json
  results/uniform_k_cache_arm.jsonl   cache rows (resumable, appended)
  results/uniform_k_cache_arm_scores.json
  run.log
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import pathlib
import shutil
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from bavlm.agent import observer  # noqa: E402
from bavlm.agent.loop import ANSWER_SHORT_SIDE, answer_prompt  # noqa: E402
from bavlm.eval.fbbench import load_questions, score  # noqa: E402
from bavlm.models.backend import build_backend  # noqa: E402
import w2_common as w2  # noqa: E402


def _load_w3():
    """Import scripts/09_w3_agent.py (not a valid module name) by path."""
    spec = importlib.util.spec_from_file_location(
        "w3_agent", ROOT / "scripts" / "09_w3_agent.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


W3 = _load_w3()


def uniform_positions(times: list[float], native_fps: float, k: int) -> list[int]:
    """Positions in the decoded pool that match the uniform 2 FPS baseline.

    Mirrors `scripts/extract_frames.py` (step = round(native_fps / 2), frames
    0, step, 2*step, ...) and `backend.load_frames` (uniform pick when the
    count exceeds the cap k). Pool frames are decoded at native fps; when the
    pool was subsampled (native > POOL_MAX) the nearest pool frame is used.
    """
    if not times:
        return []
    if len(times) == 1:
        return [0]
    n_native = int(round(times[-1] * native_fps)) + 1
    step = max(1, int(round(native_fps / 2.0)))
    targets = [j * step / native_fps
               for j in range((n_native + step - 1) // step)]
    targets = [t for t in targets if t <= times[-1] + 1e-6] or [0.0]
    if len(targets) > k:
        m = len(targets)
        targets = [targets[int(i * m / k)] for i in range(k)]
    out: list[int] = []
    for t in targets:
        pos = min(range(len(times)), key=lambda i: abs(times[i] - t))
        if pos not in out:
            out.append(pos)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path,
                    default=pathlib.Path("/kaggle/working/w4u"))
    ap.add_argument("--cache-dir", type=pathlib.Path,
                    default=pathlib.Path("/kaggle/temp/w4u_cache"),
                    help="decode/clip cache (kept out of kernel output)")
    ap.add_argument("--e06", type=pathlib.Path, default=None,
                    help="local e06 JSONL for K_q (default: <out>/e06.jsonl or fetch)")
    ap.add_argument("--frames-source", choices=("pool", "cache"), default="pool",
                    help="pool = fresh native-fps decode; cache = committed e06 frames")
    ap.add_argument("--frame-cache", type=pathlib.Path,
                    default=pathlib.Path("/tmp/frame-cache/frames"),
                    help="extracted e06 frame cache: <clip_id>/*.jpg (cache mode)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--k", type=int, default=None,
                    help="K-sweep cap: per-question budget = min(K, e06 n_frames)")
    a = ap.parse_args()
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    cache = a.cache_dir
    cache.mkdir(parents=True, exist_ok=True)
    w2.set_logfile(out / "run.log")
    cache_mode = a.frames_source == "cache"
    tag = "uniform_k_cache" if cache_mode else "uniform_k"
    if a.k is not None:
        tag = f"{tag}_k{a.k}"
    w2.log(f"stage={tag} source={a.frames_source} limit={a.limit} k={a.k} "
           f"pool_max={W3.POOL_MAX} pool_side={W3.POOL_SHORT_SIDE} "
           f"answer_side={ANSWER_SHORT_SIDE}" +
           (f" frame_cache={a.frame_cache}" if cache_mode else ""))

    bench_dir = w2.download_fbbench(out)
    all_questions = load_questions(bench_dir)
    selected_qs = w2.select_questions(all_questions)
    if a.limit is not None:
        selected_qs = selected_qs[:a.limit]
    w2.log(f"fbbench questions={len(all_questions)} selected={len(selected_qs)}")

    kq_map = W3.load_kq_map(out, a.e06)

    results_dir = out / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    arm_path = results_dir / f"{tag}_arm.jsonl"

    existing = w2.latest_by_qid(arm_path)
    done = {qid for qid, row in existing.items() if not row.get("error")}
    w2.log(f"resuming: {len(done)} done, {len(existing) - len(done)} failed/missing will retry")

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    w2.log(f"device={device}")
    from huggingface_hub import hf_hub_download

    backend = build_backend({
        "hf_id": w2.MODEL_ID,
        "dtype": "float16",
        "max_frames": 64,
        "short_side": 448,
        "max_memory": {0: "10GiB", 1: "11GiB"},
    })

    with arm_path.open("a", encoding="utf-8") as arm_fh:
        for qi, q in enumerate(selected_qs, 1):
            if q.qid in done:
                continue
            t0 = time.time()
            clip_tmp = cache / "clips" / q.clip_id
            clip_dir = cache / "dense" / q.clip_id
            row: dict = {
                "frames_source": a.frames_source,
                "k_cap": a.k,
                "qid": q.qid, "clip_id": q.clip_id, "domain": q.domain,
                "subtask": q.subtask, "gold": q.answer, "pred": None,
                "seconds": None, "K_q": None, "unique_frames": None,
                "frame_touches": None, "answer_frames": None, "answer_tokens": None,
                "n_frames": None, "input_tokens": None, "visual_tokens": None,
                "rounds": 1, "rounds_meta": [], "choice_logprobs": None,
                "json_calls": 0, "parse_failures": 0, "repairs": 0,
                "budget_violation": False, "error": None,
            }
            try:
                if cache_mode:
                    # E06 frame cache: already 2 FPS, short side 448, in order.
                    # Cap at K_q the same way backend.load_frames does (uniform
                    # pick), so the frame set equals what e06 saw.
                    cdir = a.frame_cache / q.clip_id
                    paths = [str(p) for p in sorted(cdir.glob("*.jpg"))]
                    if not paths:
                        raise FileNotFoundError(f"no cached frames in {cdir}")
                    times = [observer._frame_time(p, i, 2.0)
                             for i, p in enumerate(paths)]
                    K = kq_map.get(q.clip_id)
                    if K is None:
                        K = min(25, len(paths))   # same cap as the e06 baseline
                    if a.k is not None:
                        K = min(int(K), a.k)   # equal budget with agent-K at K
                    K = max(1, min(int(K), len(paths)))
                    # uniform pick identical to backend.load_frames
                    step = len(paths) / K
                    idx = [int(i * step) for i in range(K)]
                    frames = [paths[i] for i in idx]
                    ts = [times[i] for i in idx]
                else:
                    local = hf_hub_download(
                        w2.BENCH_REPO,
                        filename=f"hf_video_clips_qa/{q.clip_id}.mp4",
                        repo_type="dataset",
                        revision=w2.BENCH_REV,
                        local_dir=str(clip_tmp),
                    )
                    paths, times, native_fps, duration = W3.decode_pool(
                        pathlib.Path(local), clip_dir)
                    K = kq_map.get(q.clip_id)
                    if K is None:
                        K = max(1, min(25, int(round(duration * 2.0))))
                    if a.k is not None:
                        K = min(int(K), a.k)
                    K = max(1, min(int(K), len(paths)))
                    pos = uniform_positions(times, native_fps, K)
                    frames = [paths[i] for i in pos]
                    ts = [times[i] for i in pos]
                letters = "".join(chr(ord("A") + i) for i in range(q.n_options))
                prompt = answer_prompt(q.question, q.options, [])
                ans = backend.generate(
                    frames, prompt, qid=q.qid, choices=letters,
                    short_side=ANSWER_SHORT_SIDE, crop="full", timestamps=ts,
                )
                stats = backend.last_stats or {}
                pred = ans if ans in letters else None
                row.update({
                    "pred": pred,
                    "seconds": round(time.time() - t0, 3),
                    "K_q": K,
                    "unique_frames": len(frames),
                    "frame_touches": len(frames),
                    "answer_frames": len(frames),
                    "answer_tokens": int(stats.get("input_tokens") or 0),
                    "n_frames": len(frames),
                    "input_tokens": int(stats.get("input_tokens") or 0),
                    "visual_tokens": int(stats.get("visual_tokens") or 0),
                    "choice_logprobs": stats.get("choice_logprobs"),
                    "budget_violation": bool(len(frames) > K),
                    "error": None if pred is not None else (
                        "nonfinite" if stats.get("error") else "unparsed"),
                })
            except Exception as e:  # noqa: BLE001 - one bad clip must not stop the arm
                row["error"] = f"{type(e).__name__}: {e}"
                row["seconds"] = round(time.time() - t0, 3)
            finally:
                if not cache_mode:
                    shutil.rmtree(clip_tmp, ignore_errors=True)
                    shutil.rmtree(clip_dir, ignore_errors=True)

            arm_fh.write(json.dumps(row) + "\n")
            arm_fh.flush()
            done.add(q.qid)
            if qi <= 5 or qi % 10 == 0 or row["error"]:
                w2.log(
                    f"{qi}/{len(selected_qs)} {q.qid} gold {q.answer} pred {row['pred']} "
                    f"K={row['K_q']} shown={row['n_frames']} tok={row['input_tokens']} "
                    f"{row['seconds']}s" + (f" ERROR {row['error']}" if row["error"] else "")
                )
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    rows = list(w2.latest_by_qid(arm_path).values())
    w2.compact_jsonl(arm_path, rows)
    sc = score(rows)
    n = max(len(rows), 1)
    sc["summary"] = {
        "frames": {
            "K_q_mean": round(sum(r.get("K_q") or 0 for r in rows) / n, 3),
            "shown_mean": round(sum(r.get("n_frames") or 0 for r in rows) / n, 3),
        },
        "tokens": {
            "input_tokens_mean": round(sum(r.get("input_tokens") or 0 for r in rows) / n, 3),
            "visual_tokens_mean": round(sum(r.get("visual_tokens") or 0 for r in rows) / n, 3),
        },
        "errors": int(sum(1 for r in rows if r.get("error"))),
        "budget_violations": int(sum(1 for r in rows if r.get("budget_violation"))),
        "frame_count_mismatches": int(sum(
            1 for r in rows if r.get("n_frames") != r.get("K_q"))),
    }
    w2.log("scores:")
    for d, m in sc["by_domain"].items():
        w2.log(f"  {d}: n={m['n']} acc={m['accuracy']:.4f}")
    w2.log(f"  overall: n={sc['n']} acc={sc['overall']:.4f} unparsed={sc['unparsed']}")
    w2.log(f"summary: {json.dumps(sc['summary'])}")
    (results_dir / f"{tag}_arm_scores.json").write_text(json.dumps(sc, indent=2))
    w2.log(f"stage {tag} done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
