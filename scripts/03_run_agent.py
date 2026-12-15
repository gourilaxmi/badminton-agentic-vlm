#!/usr/bin/env python3
"""Phase 3 -- the agentic loop, evaluated training-free.

Training-free deliberately: any gain is then attributable to observation
strategy rather than to having fitted the dataset. LoRA comes later, as an
ablation (phase 7).

Report per-domain. The prediction is large gains on Count and Cognition, near
parity on Action.

Usage:
    python scripts/03_run_agent.py --mock oracle
    python scripts/03_run_agent.py --mock random --limit 200
    python scripts/03_run_agent.py --mock refuse
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bavlm.agent.loop import AgentLoop, MAX_ROUNDS  # noqa: E402
from bavlm.agent.mock import MockAgentBackend  # noqa: E402
from bavlm.eval.fbbench import extract_choice, load_questions, score  # noqa: E402

DEFAULT_FBBENCH = ROOT / "data" / "fbbench"


def _kq_for(q, e06_map: dict[str, int]) -> int:
    # K_q := n_frames recorded for that question in e06 (2 FPS, cap 25).
    if q.qid in e06_map:
        return max(1, int(e06_map[q.qid]))
    # fall back to the on-disk cache size, then to the 25-frame cap
    frames = q.load_frames(None)
    return max(1, len(frames)) if frames else 25


def _load_e06(root: pathlib.Path) -> dict[str, int]:
    out: dict[str, int] = {}
    p = root / "results" / "e06_full_Qwen3-VL-8B-Instruct.jsonl"
    if not p.exists():
        # also check repo results dir
        p = ROOT / "results" / "e06_full_Qwen3-VL-8B-Instruct.jsonl"
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "qid" in r and "n_frames" in r:
            out[r["qid"]] = r["n_frames"]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", choices=["oracle", "random", "refuse"], default="oracle")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fbbench", type=pathlib.Path, default=DEFAULT_FBBENCH)
    ap.add_argument("--frames", type=pathlib.Path, default=None,
                    help="frame cache root (optional; mock ignores frames)")
    ap.add_argument("--out", type=pathlib.Path, default=None)
    a = ap.parse_args()

    if not a.fbbench.exists():
        print(f"missing fbbench root: {a.fbbench}", file=sys.stderr)
        return 1

    questions = load_questions(a.fbbench)
    if a.limit:
        questions = questions[:a.limit]
    print(f"loaded {len(questions)} questions")

    e06_map = _load_e06(ROOT)
    answer_key = {q.qid: q.answer for q in questions}
    backend = MockAgentBackend(answer_key=answer_key, seed=a.seed, mode=a.mock)

    records = []
    traces_out = []
    for i, q in enumerate(questions, 1):
        frames = q.load_frames(a.frames) if a.frames else []
        kq = _kq_for(q, e06_map)
        loop = AgentLoop(backend, budget=kq, max_rounds=MAX_ROUNDS,
                         clip_fps=2.0, budget_total=kq, answer_mode="reflect")
        trace = loop.run(qid=q.qid, clip_id=q.clip_id, question=q.question,
                         frames=frames, domain=q.domain)
        pred = extract_choice(trace.answer, q.n_options)
        records.append({"qid": q.qid, "domain": q.domain, "gold": q.answer,
                        "pred": pred, "seconds": trace.wall_seconds})
        traces_out.append(trace)
        if i % 50 == 0 or i == len(questions):
            print(f"  {i}/{len(questions)}")

    res = score(records)
    print()
    print(f"mode={a.mock}  n={res['n']}  overall={res['overall']:.3f}  unparsed={res['unparsed']}")
    for d, v in res["by_domain"].items():
        print(f"  {d:12} n={v['n']:4} acc={v['accuracy']:.3f}")

    # cap check: no trace may exceed its per-question K_q
    bad = []
    for t, q in zip(traces_out, questions):
        kq = _kq_for(q, e06_map)
        if t.unique_frames > kq:
            bad.append((t.question_id, t.unique_frames, kq))
    if bad:
        print(f"WARNING: {len(bad)} traces exceeded K_q, e.g. {bad[:3]}", file=sys.stderr)

    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with a.out.open("w", encoding="utf-8") as fh:
            for t in traces_out:
                fh.write(json.dumps(dataclasses.asdict(t), default=str) + "\n")
        print(f"wrote {len(traces_out)} traces to {a.out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
