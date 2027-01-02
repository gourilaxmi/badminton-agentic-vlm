#!/usr/bin/env python3
"""W5 task 1 -- text-level necessity on 150 stratified questions, replayed
from the saved W4 agent traces.

For each of the 150 traces (`w4_agent_traces.jsonl`, stratified round-robin
over the 12 subtasks) the answer call is rebuilt exactly as the loop made it:
the frozen lockstep prompt plus the trace's evidence lines, shown with the
same unique frames (the union of the frames the trace says each round showed,
re-decoded from the clip at native fps) and the same scored letter path.
No loop re-run and no planner/observer/reflector call: only the answer step.

Four text conditions on the evidence block (protocol P6, P5):
  reprompt        the same prompt again: the decoding floor
  cited           delete every evidence item the reflector cited
  random_matched  delete the same number of uncited items, seeded, with the
                  total text length closest to the cited lines
  filler          replace each cited line with a length-matched content-free
                  line (same character length)

Every outcome is coded same / flip / abstain / malformed. The scored MCQ path
returns a letter or nothing, so abstain is always 0 and reported as 0.

Writes under --out:
  results/w5_faithfulness_rows.jsonl  one row per question (resumable)
  results/w5_faithfulness_summary.json  small run summary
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

from bavlm.agent.loop import ANSWER_SHORT_SIDE, answer_prompt  # noqa: E402
from bavlm.eval.faithfulness import (  # noqa: E402
    CONDITIONS, code_outcome, evidence_lines, interventions,
    stratified_sample, trace_subtask,
)
from bavlm.eval.fbbench import load_questions  # noqa: E402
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

N_SELECTED = 150


def find_traces(arg: pathlib.Path | None, search_roots: list[pathlib.Path]) -> pathlib.Path:
    """Locate w4_agent_traces.jsonl (`--traces` or an attached Kaggle input)."""
    if arg is not None:
        if not arg.exists():
            raise FileNotFoundError(arg)
        return arg
    for root in search_roots:
        hits = sorted(root.rglob("w4_agent_traces.jsonl"))
        if hits:
            return hits[0]
    raise FileNotFoundError("w4_agent_traces.jsonl not found; pass --traces")


def trace_answer_frames(trace: dict, pool_paths: list[str],
                        answer_frames: int | None) -> tuple[list[str], list[float], str]:
    """The unique frames the trace showed at answer time, from the pool.

    The trace records every round's shown timestamps (`shown_times`), and the
    loop's answer call re-shows the union of those frames in time order. Pool
    filenames carry the exact millisecond timestamp, so the union maps back to
    the same JPEGs. `answer_frames` on the trace is the count check.
    """
    by_ms: dict[int, str] = {}
    for p in pool_paths:
        stem = pathlib.Path(p).stem
        try:
            ms = int(stem.split("_")[1])
        except (IndexError, ValueError):
            continue
        by_ms[ms] = p
    times: set[float] = set()
    for rd in trace.get("rounds") or []:
        for t in rd.get("shown_times") or []:
            times.add(round(float(t), 3))
    frames: list[str] = []
    out_times: list[float] = []
    mode = "exact"
    for t in sorted(times):
        ms = int(round(t * 1000))
        key = ms
        if key not in by_ms:
            if not by_ms:
                raise RuntimeError("empty decode pool")
            key = min(by_ms, key=lambda k: abs(k - ms))
            mode = "nearest"
        frames.append(by_ms[key])
        out_times.append(key / 1000.0)
    if answer_frames is not None and len(frames) != int(answer_frames):
        mode = "count_mismatch"
    return frames, out_times, mode


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path,
                    default=pathlib.Path("/kaggle/working/w5f"))
    ap.add_argument("--cache-dir", type=pathlib.Path,
                    default=pathlib.Path("/kaggle/temp/w5f_cache"),
                    help="decode/clip cache (kept out of kernel output)")
    ap.add_argument("--traces", type=pathlib.Path, default=None,
                    help="path to w4_agent_traces.jsonl")
    ap.add_argument("--n", type=int, default=N_SELECTED,
                    help="number of stratified questions (default 150)")
    ap.add_argument("--limit", type=int, default=None,
                    help="smoke run: only the first N of the selected questions")
    ap.add_argument("--seed", type=int, default=0,
                    help="seed for the random-matched control")
    a = ap.parse_args()
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    cache = a.cache_dir
    cache.mkdir(parents=True, exist_ok=True)
    w2.set_logfile(out / "run.log")
    w2.log(f"stage=w5_faithfulness n={a.n} limit={a.limit} seed={a.seed} "
           f"conditions={','.join(CONDITIONS)}")

    traces_path = find_traces(a.traces, [pathlib.Path("/kaggle/input"), out])
    traces = w2.read_jsonl(traces_path)
    w2.log(f"traces loaded: {len(traces)} from {traces_path}")
    selected = stratified_sample(traces, a.n)
    if a.limit is not None:
        selected = selected[:a.limit]
    w2.log(f"selected: {len(selected)} stratified questions")

    bench_dir = w2.download_fbbench(out)
    qs = {q.qid: q for q in load_questions(bench_dir)}
    missing = [t["question_id"] for t in selected if t["question_id"] not in qs]
    if missing:
        raise RuntimeError(f"traces with no FBBench question: {missing[:3]}")

    results_dir = out / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    rows_path = results_dir / "w5_faithfulness_rows.jsonl"
    existing = w2.latest_by_qid(rows_path)
    done = {qid for qid, row in existing.items()
            if not row.get("error")
            and all(c in (row.get("conditions") or {}) for c in CONDITIONS)}
    w2.log(f"resuming: {len(done)} done")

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

    with rows_path.open("a", encoding="utf-8") as fh:
        for qi, trace in enumerate(selected, 1):
            qid = trace["question_id"]
            if qid in done:
                continue
            q = qs[qid]
            t0 = time.time()
            clip_tmp = cache / "clips" / q.clip_id
            clip_dir = cache / "dense" / q.clip_id
            row: dict = {
                "qid": qid, "clip_id": q.clip_id, "domain": q.domain,
                "subtask": trace_subtask(trace), "gold": q.answer,
                "base_answer": trace.get("answer"),
                "n_evidence": len(trace.get("evidence") or []),
                "n_cited": len(trace.get("cited") or []),
                "cited": list(trace.get("cited") or []),
                "answer_frames_trace": trace.get("answer_frames"),
                "answer_frames": None, "frame_replay": None,
                "prompt_match": None, "conditions": {}, "seconds": None,
                "error": None,
            }
            try:
                local = hf_hub_download(
                    w2.BENCH_REPO,
                    filename=f"hf_video_clips_qa/{q.clip_id}.mp4",
                    repo_type="dataset",
                    revision=w2.BENCH_REV,
                    local_dir=str(clip_tmp),
                )
                pool_paths, _pool_times, _fps, _dur = W3.decode_pool(
                    pathlib.Path(local), clip_dir)
                frames, a_times, replay_mode = trace_answer_frames(
                    trace, pool_paths, trace.get("answer_frames"))
                row["answer_frames"] = len(frames)
                row["frame_replay"] = replay_mode

                base_prompt = answer_prompt(
                    q.question, q.options, evidence_lines(trace))
                row["prompt_match"] = bool(
                    base_prompt == trace.get("answer_prompt"))

                letters = "".join(
                    chr(ord("A") + i) for i in range(q.n_options))
                conds = interventions(trace, seed=a.seed)
                for cond in CONDITIONS:
                    spec = conds[cond]
                    prompt = answer_prompt(q.question, q.options, spec["lines"])
                    c0 = time.time()
                    ans = backend.generate(
                        frames, prompt, qid=qid, choices=letters,
                        short_side=ANSWER_SHORT_SIDE, crop="full",
                        timestamps=a_times,
                    )
                    stats = backend.last_stats or {}
                    ans = ans if ans in letters else None
                    row["conditions"][cond] = {
                        "answer": ans,
                        "outcome": code_outcome(str(trace.get("answer") or ""), ans),
                        "removed": spec["removed"],
                        "replaced": spec["replaced"],
                        "n_lines": len(spec["lines"]),
                        "line_char_diff": spec["line_char_diff"],
                        "prompt_chars": len(prompt),
                        "input_tokens": int(stats.get("input_tokens") or 0),
                        "visual_tokens": int(stats.get("visual_tokens") or 0),
                        "seconds": round(time.time() - c0, 3),
                        "error": stats.get("error"),
                    }
                row["seconds"] = round(time.time() - t0, 3)
            except Exception as e:  # noqa: BLE001 - one bad clip must not stop the run
                row["error"] = f"{type(e).__name__}: {e}"
                row["seconds"] = round(time.time() - t0, 3)
            finally:
                shutil.rmtree(clip_tmp, ignore_errors=True)
                shutil.rmtree(clip_dir, ignore_errors=True)

            fh.write(json.dumps(row) + "\n")
            fh.flush()
            done.add(qid)
            if qi <= 5 or qi % 10 == 0 or row["error"]:
                oc = {c: (row["conditions"].get(c) or {}).get("outcome", "-")
                      for c in CONDITIONS}
                w2.log(
                    f"{qi}/{len(selected)} {qid} base {row['base_answer']} "
                    f"cited {row['n_cited']}/{row['n_evidence']} "
                    f"frames {row['answer_frames']} ({row['frame_replay']}) "
                    f"{oc} {row['seconds']}s"
                    + (f" ERROR {row['error']}" if row["error"] else "")
                )
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    rows = list(w2.latest_by_qid(rows_path).values())
    w2.compact_jsonl(rows_path, rows)
    summary = {
        "n_rows": len(rows),
        "errors": int(sum(1 for r in rows if r.get("error"))),
        "prompt_mismatches": int(sum(1 for r in rows if r.get("prompt_match") is False)),
        "frame_replay": {
            m: int(sum(1 for r in rows if r.get("frame_replay") == m))
            for m in ("exact", "nearest", "count_mismatch")
        },
        "n_with_cited": int(sum(1 for r in rows if (r.get("n_cited") or 0) > 0)),
        "n_without_cited": int(sum(1 for r in rows if not (r.get("n_cited") or 0))),
        "outcomes": {
            c: {
                o: int(sum(1 for r in rows
                           if ((r.get("conditions") or {}).get(c) or {}).get("outcome") == o))
                for o in ("same", "flip", "abstain", "malformed")
            } for c in CONDITIONS
        },
    }
    (results_dir / "w5_faithfulness_summary.json").write_text(
        json.dumps(summary, indent=2))
    w2.log(f"summary: {json.dumps(summary)}")
    w2.log("stage w5_faithfulness done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
