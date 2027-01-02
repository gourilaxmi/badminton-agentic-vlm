#!/usr/bin/env python3
"""W3 -- the agent arm on FBBench with the real Qwen3-VL-8B model.

Runs the real planner/observer/reflector loop with one deterministic JSON
repair retry per role (W3 task 1), the plan's resolution/crop and explicit
per-frame timestamps in the observer (W3 task 2), and a scored answer step
(P4). Each question is capped at K_q unique frames, where K_q is the frame
count that uniform 2 FPS e06 recorded for that question (P1).

Candidate pool: frames decoded from the FBBench clip at its native fps into a
temporary cache on first use, evicted after the question. Very long clips
(native frames > POOL_MAX) are uniformly subsampled to POOL_MAX candidate
frames; POOL_MAX = 300 is still >= 12x K_q (K_q <= 25), so a long clip never
decodes tens of thousands of images.

Questions: the same deterministic 500-question screening subset used by the W2
hit-centric arm and e06 (round-robin over the 12 sub-tasks, first 500).

Writes under --out:
  results/agent_arm.jsonl        one row per question (resumable, appended)
  results/agent_traces.jsonl     one full Trace per question
  results/agent_arm_scores.json  score() + summary (frames, tokens, parse)
  run.log
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import pathlib
import shutil
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from bavlm.agent.loop import AgentLoop, MAX_ROUNDS  # noqa: E402
from bavlm.eval.fbbench import load_questions, score  # noqa: E402
from bavlm.models.backend import build_backend  # noqa: E402
import w2_common as w2  # noqa: E402

POOL_MAX = 300          # candidate frames per clip (native fps when <= POOL_MAX)
POOL_SHORT_SIDE = 720   # dense decode size; high-res plan calls use 720, low 448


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
        except Exception as e:  # noqa: BLE001
            w2.log(f"K_q download failed: {e}")
            return {}
    kq_map = {r["clip_id"]: r["n_frames"] for r in w2.read_jsonl(ep) if "clip_id" in r}
    w2.log(f"loaded K_q for {len(kq_map)} clips from {ep}")
    return kq_map


def decode_pool(video_path: pathlib.Path, clip_dir: pathlib.Path,
                max_frames: int = POOL_MAX, short_side: int = POOL_SHORT_SIDE):
    """Decode up to `max_frames` native frames into `clip_dir` as JPEGs.

    Returns (frame paths, frame times in seconds, native fps, clip duration).
    Frame names follow the `{index:03d}_{t_ms:07d}.jpg` contract, so
    `observer._frame_time` and `frames_fps` read exact timestamps.
    """
    import numpy as np
    from PIL import Image

    vr = w2.FrameReader(video_path)
    native_fps = float(vr.get_avg_fps()) or 30.0
    n_native = len(vr)
    duration = n_native / native_fps
    if n_native <= 0:
        raise RuntimeError(f"no frames decoded from {video_path}")
    if n_native <= max_frames:
        idx = list(range(n_native))
    else:
        idx = sorted(set(int(round(x)) for x in np.linspace(0, n_native - 1, max_frames)))
    clip_dir.mkdir(parents=True, exist_ok=True)
    for old in clip_dir.glob("*.jpg"):
        old.unlink()
    paths: list[str] = []
    times: list[float] = []
    for start in range(0, len(idx), 32):
        chunk = idx[start:start + 32]
        batch = vr.get_batch(chunk)
        for j, frame in enumerate(batch):
            native_i = chunk[j]
            ms = int(round(native_i / native_fps * 1000))
            im = Image.fromarray(np.asarray(frame))
            w, h = im.size
            if min(w, h) > short_side:
                s = short_side / min(w, h)
                im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
            p = clip_dir / f"{start + j:03d}_{ms:07d}.jpg"
            im.save(p, quality=88)
            paths.append(str(p))
            times.append(ms / 1000.0)
    del vr
    return paths, times, native_fps, duration


def summarize(rows: list[dict], traces: list[dict]) -> dict:
    """Frames, tokens, rounds and parse-failure summary for the arm."""
    n = max(len(rows), 1)

    def mean(vals) -> float:
        return round(float(sum(vals)) / n, 3)

    roles = ("planner", "observer", "reflector", "answer")
    role_tokens = {r: [] for r in roles}
    role_calls = {r: 0 for r in roles}
    for t in traces:
        per = {r: 0 for r in roles}
        for c in t.get("calls") or []:
            base = str(c.get("role", "")).split("_")[0]
            if base in per:
                role_calls[base] += 1
                per[base] += int(c.get("input_tokens") or 0)
        for r in roles:
            role_tokens[r].append(per[r])

    def hist(vals: dict) -> dict:
        return {str(k): vals[k] for k in sorted(vals)}

    round_hist: dict[int, int] = {}
    for r in rows:
        k = int(r.get("rounds") or 0)
        round_hist[k] = round_hist.get(k, 0) + 1

    res_hist: dict[str, int] = {}
    crop_hist: dict[str, int] = {}
    for t in traces:
        for rd in t.get("rounds") or []:
            plan = rd.get("plan") or {}
            res_hist[plan.get("resolution", "?")] = res_hist.get(plan.get("resolution", "?"), 0) + 1
            crop_hist[plan.get("crop", "?")] = crop_hist.get(plan.get("crop", "?"), 0) + 1

    json_calls = sum(int(t.get("json_calls") or 0) for t in traces)
    parse_failures = sum(int(t.get("parse_failures") or 0) for t in traces)
    repairs = sum(int(t.get("repairs") or 0) for t in traces)
    summary = {
        "frames": {
            "K_q_mean": mean([r.get("K_q") or 0 for r in rows]),
            "unique_frames_mean": mean([r.get("unique_frames") or 0 for r in rows]),
            "frame_touches_mean": mean([r.get("frame_touches") or 0 for r in rows]),
            "answer_frames_mean": mean([r.get("answer_frames") or 0 for r in rows]),
        },
        "tokens": {
            "input_tokens_mean": mean([r.get("input_tokens") or 0 for r in rows]),
            "visual_tokens_mean": mean([r.get("visual_tokens") or 0 for r in rows]),
            "planner_tokens_mean": mean(role_tokens["planner"]),
            "observer_tokens_mean": mean(role_tokens["observer"]),
            "reflector_tokens_mean": mean(role_tokens["reflector"]),
            "answer_tokens_mean": mean(role_tokens["answer"]),
        },
        "calls": role_calls,
        "rounds": {
            "mean": mean([r.get("rounds") or 0 for r in rows]),
            "histogram": hist(round_hist),
        },
        "parse": {
            "json_calls": json_calls,
            "parse_failures": parse_failures,
            "repairs": repairs,
            "unrepaired_failures": parse_failures - repairs,
            "parse_failure_rate": round(parse_failures / max(json_calls, 1), 4),
        },
        "resolutions": hist(res_hist),
        "crops": hist(crop_hist),
        "errors": int(sum(1 for r in rows if r.get("error"))),
        "budget_violations": int(sum(1 for r in rows if r.get("budget_violation"))),
    }
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("/kaggle/working/w3"))
    ap.add_argument("--cache-dir", type=pathlib.Path,
                    default=pathlib.Path("/kaggle/temp/w3_cache"),
                    help="decode/clip cache (kept out of kernel output)")
    ap.add_argument("--e06", type=pathlib.Path, default=None,
                    help="local e06 JSONL for K_q (default: <out>/e06.jsonl or fetch)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--k", type=int, default=None,
                    help="K-sweep cap: per-question budget = min(K, e06 n_frames)")
    a = ap.parse_args()
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    cache = a.cache_dir
    cache.mkdir(parents=True, exist_ok=True)
    w2.set_logfile(out / "run.log")
    tag = f"agent_k{a.k}" if a.k is not None else "agent"
    w2.log(f"stage={tag} limit={a.limit} k={a.k} pool_max={POOL_MAX} "
           f"pool_side={POOL_SHORT_SIDE}")

    bench_dir = w2.download_fbbench(out)
    all_questions = load_questions(bench_dir)
    selected_qs = w2.select_questions(all_questions)
    if a.limit is not None:
        selected_qs = selected_qs[:a.limit]
    w2.log(f"fbbench questions={len(all_questions)} selected={len(selected_qs)}")

    kq_map = load_kq_map(out, a.e06)

    results_dir = out / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    arm_path = results_dir / f"{tag}_arm.jsonl"
    traces_path = results_dir / f"{tag}_traces.jsonl"

    existing = w2.latest_by_qid(arm_path)
    trace_qids: set[str] = set()
    if traces_path.exists():
        for line in traces_path.open(encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                trace_qids.add(json.loads(line)["question_id"])
            except (ValueError, KeyError, json.JSONDecodeError):
                continue
    done = {qid for qid, row in existing.items()
            if not row.get("error") and qid in trace_qids}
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

    with arm_path.open("a", encoding="utf-8") as arm_fh, \
            traces_path.open("a", encoding="utf-8") as trace_fh:
        for qi, q in enumerate(selected_qs, 1):
            if q.qid in done:
                continue
            t0 = time.time()
            clip_tmp = cache / "clips" / q.clip_id
            clip_dir = cache / "dense" / q.clip_id
            row: dict = {
                "k_cap": a.k,
                "qid": q.qid, "clip_id": q.clip_id, "domain": q.domain,
                "subtask": q.subtask, "gold": q.answer, "pred": None,
                "seconds": None, "K_q": None, "unique_frames": None,
                "frame_touches": None, "answer_frames": None, "answer_tokens": None,
                "n_frames": None, "input_tokens": None, "visual_tokens": None,
                "rounds": None, "rounds_meta": [], "choice_logprobs": None,
                "json_calls": None, "parse_failures": None, "repairs": None,
                "budget_violation": False, "error": None,
            }
            trace = None
            try:
                local = hf_hub_download(
                    w2.BENCH_REPO,
                    filename=f"hf_video_clips_qa/{q.clip_id}.mp4",
                    repo_type="dataset",
                    revision=w2.BENCH_REV,
                    local_dir=str(clip_tmp),
                )
                paths, times, native_fps, duration = decode_pool(
                    pathlib.Path(local), clip_dir)
                cache_fps = ((len(paths) - 1) / (times[-1] - times[0])
                             if len(paths) > 1 and times[-1] > times[0] else native_fps)
                K = kq_map.get(q.clip_id)
                if K is None:
                    K = max(1, min(25, int(round(duration * 2.0))))
                if a.k is not None:
                    K = min(int(K), a.k)   # equal budget with uniform-K at K
                K = max(1, min(int(K), len(paths)))
                # half of K_q per round: a coarse locating pass and a re-look
                loop = AgentLoop(
                    backend, budget=max(1, math.ceil(K / 2)), max_rounds=MAX_ROUNDS,
                    clip_fps=cache_fps, budget_total=K, answer_mode="scored",
                )
                trace = loop.run(
                    qid=q.qid, clip_id=q.clip_id, question=q.question,
                    frames=paths, domain=q.domain, duration=duration,
                    options=q.options,
                )
                letters = "".join(chr(ord("A") + i) for i in range(q.n_options))
                pred = trace.answer if trace.answer in letters else None
                calls = trace.calls
                row.update({
                    "pred": pred,
                    "seconds": round(time.time() - t0, 3),
                    "K_q": K,
                    "unique_frames": trace.unique_frames,
                    "frame_touches": trace.frame_touches,
                    "answer_frames": trace.answer_frames,
                    "answer_tokens": trace.answer_tokens,
                    "n_frames": trace.unique_frames,
                    "input_tokens": trace.input_tokens,
                    "visual_tokens": sum(int(c.get("visual_tokens") or 0) for c in calls),
                    "rounds": len(trace.rounds),
                    "rounds_meta": [
                        {
                            "round": rd["round"],
                            "what": rd["plan"]["what"],
                            "spans": rd["plan"]["spans"],
                            "fps": rd["plan"]["fps"],
                            "resolution": rd["plan"]["resolution"],
                            "crop": rd["plan"]["crop"],
                            "frames_this_round": rd["frames_this_round"],
                            "new_frames": rd["new_frames"],
                            "sufficient": rd["sufficient"],
                            "confidence": rd["confidence"],
                            "observer_parse_ok": rd.get("observer_parse_ok"),
                            "reflector_parse_ok": rd.get("reflector_parse_ok"),
                        }
                        for rd in trace.rounds
                    ],
                    "choice_logprobs": trace.choice_logprobs,
                    "json_calls": trace.json_calls,
                    "parse_failures": trace.parse_failures,
                    "repairs": trace.repairs,
                    "budget_violation": bool(trace.unique_frames > K),
                    "error": None if pred is not None else (
                        "nonfinite" if (backend.last_stats or {}).get("error") else "unparsed"),
                })
            except Exception as e:  # noqa: BLE001 - one bad clip must not stop the arm
                row["error"] = f"{type(e).__name__}: {e}"
                row["seconds"] = round(time.time() - t0, 3)
            finally:
                shutil.rmtree(clip_tmp, ignore_errors=True)
                shutil.rmtree(clip_dir, ignore_errors=True)

            if trace is not None:
                trace_fh.write(json.dumps(json.loads(trace.to_json())) + "\n")
                trace_fh.flush()
            arm_fh.write(json.dumps(row) + "\n")
            arm_fh.flush()
            done.add(q.qid)
            if qi <= 5 or qi % 10 == 0 or row["error"]:
                w2.log(
                    f"{qi}/{len(selected_qs)} {q.qid} gold {q.answer} pred {row['pred']} "
                    f"K={row['K_q']} uniq={row['unique_frames']} rounds={row['rounds']} "
                    f"tok={row['input_tokens']} parse_fail={row['parse_failures']} "
                    f"{row['seconds']}s" + (f" ERROR {row['error']}" if row["error"] else "")
                )
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # ---- compact traces (latest per question_id) and score ----
    latest_traces: dict[str, dict] = {}
    if traces_path.exists():
        for line in traces_path.open(encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                t = json.loads(line)
            except json.JSONDecodeError:
                continue
            latest_traces[t["question_id"]] = t
    tmp = traces_path.with_suffix(traces_path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for t in latest_traces.values():
            fh.write(json.dumps(t) + "\n")
    tmp.replace(traces_path)

    rows = list(w2.latest_by_qid(arm_path).values())
    w2.compact_jsonl(arm_path, rows)
    traces = [latest_traces.get(r["qid"], {}) for r in rows]
    sc = score(rows)
    sc["summary"] = summarize(rows, traces)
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
