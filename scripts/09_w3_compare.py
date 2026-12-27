#!/usr/bin/env python3
"""W3 -- paired comparison of the agent arm against uniform e06 on FBBench.

Reads the agent arm rows (``results/agent_arm.jsonl``) and the full e06 rows
(``results/e06_full_Qwen3-VL-8B-Instruct.jsonl``), matches by qid, checks that
every question was capped at its own K_q (= e06 n_frames) and reports accuracy
per domain and overall with paired McNemar (exact) and paired bootstrap CIs.

Usage:
    python scripts/09_w3_compare.py \
        --agent results/agent_arm.jsonl \
        --e06 results/e06_full_Qwen3-VL-8B-Instruct.jsonl \
        --out results/agent_arm_compare.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bavlm.eval.metrics import bootstrap_ci, mcnemar  # noqa: E402


def read_latest(path: pathlib.Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        out[r["qid"]] = r
    return out


def paired_stats(a_rows: list[dict], b_rows: list[dict], gold: list[str]) -> dict:
    """Accuracy of agent vs uniform on paired questions with CI and McNemar."""
    ca = [r.get("pred") == g for r, g in zip(a_rows, gold)]
    cb = [r.get("pred") == g for r, g in zip(b_rows, gold)]
    diff = np.array([int(x) - int(y) for x, y in zip(ca, cb)], dtype=float)
    lo, hi = bootstrap_ci(diff, n_resamples=2000, confidence=0.95, seed=0)
    b = int(sum((not x) and y for x, y in zip(ca, cb)))  # uniform right, agent wrong
    c = int(sum(x and (not y) for x, y in zip(ca, cb)))  # agent right, uniform wrong
    res = mcnemar(b, c, exact=True)
    n = max(len(ca), 1)
    return {
        "n": len(ca),
        "agent": round(sum(ca) / n, 4),
        "uniform": round(sum(cb) / n, 4),
        "delta_pt": round((sum(ca) - sum(cb)) / n * 100, 2),
        "ci95_low_pt": round(lo * 100, 2),
        "ci95_high_pt": round(hi * 100, 2),
        "b_uniform_only_correct": b,
        "c_agent_only_correct": c,
        "mcnemar_exact_p": round(float(res.pvalue), 4),
    }


def compare(agent_path: pathlib.Path, e06_path: pathlib.Path) -> dict:
    agent = read_latest(agent_path)
    e06 = read_latest(e06_path)
    qids = sorted(set(agent) & set(e06))
    a_rows = [agent[q] for q in qids]
    e_rows = [e06[q] for q in qids]
    gold = [r["gold"] for r in a_rows]

    frame_mismatches = sum(1 for a, e in zip(a_rows, e_rows)
                           if a.get("K_q") != e.get("n_frames"))
    budget_violations = sum(
        1 for a in a_rows
        if a.get("unique_frames") is not None and a.get("K_q") is not None
        and int(a["unique_frames"]) > int(a["K_q"])
    )

    out: dict = {
        "n_matched": len(qids),
        "n_agent_rows": len(agent),
        "frame_mismatches_K_q_vs_e06": frame_mismatches,
        "budget_violations": budget_violations,
        "unparsed_agent": int(sum(1 for r in a_rows if r.get("pred") is None)),
        "unparsed_e06": int(sum(1 for r in e_rows if r.get("pred") is None)),
        "errors_agent": int(sum(1 for r in a_rows if r.get("error"))),
        "overall": paired_stats(a_rows, e_rows, gold),
        "by_domain": {},
    }
    for d in sorted({r.get("domain") for r in a_rows}):
        idx = [i for i, r in enumerate(a_rows) if r.get("domain") == d]
        out["by_domain"][d] = paired_stats(
            [a_rows[i] for i in idx], [e_rows[i] for i in idx], [gold[i] for i in idx])

    n = max(len(a_rows), 1)

    def mean(vals) -> float:
        return round(float(sum(vals)) / n, 3)

    out["frames"] = {
        "K_q_mean": mean([r.get("K_q") or 0 for r in a_rows]),
        "agent_unique_frames_mean": mean([r.get("unique_frames") or 0 for r in a_rows]),
        "agent_frame_touches_mean": mean([r.get("frame_touches") or 0 for r in a_rows]),
        "agent_answer_frames_mean": mean([r.get("answer_frames") or 0 for r in a_rows]),
        "e06_n_frames_mean": mean([r.get("n_frames") or 0 for r in e_rows]),
    }
    out["tokens"] = {
        "agent_input_tokens_mean": mean([r.get("input_tokens") or 0 for r in a_rows]),
        "agent_visual_tokens_mean": mean([r.get("visual_tokens") or 0 for r in a_rows]),
        "e06_input_tokens_mean": mean([r.get("input_tokens") or 0 for r in e_rows]),
        "e06_visual_tokens_mean": mean([r.get("visual_tokens") or 0 for r in e_rows]),
    }
    round_hist: dict[str, int] = {}
    for r in a_rows:
        k = str(r.get("rounds"))
        round_hist[k] = round_hist.get(k, 0) + 1
    out["rounds"] = {
        "mean": mean([r.get("rounds") or 0 for r in a_rows]),
        "histogram": {k: round_hist[k] for k in sorted(round_hist)},
    }
    out["parse"] = {
        "json_calls": int(sum(r.get("json_calls") or 0 for r in a_rows)),
        "parse_failures": int(sum(r.get("parse_failures") or 0 for r in a_rows)),
        "repairs": int(sum(r.get("repairs") or 0 for r in a_rows)),
    }
    jc = max(out["parse"]["json_calls"], 1)
    out["parse"]["parse_failure_rate"] = round(out["parse"]["parse_failures"] / jc, 4)
    out["parse"]["unrepaired_failures"] = (
        out["parse"]["parse_failures"] - out["parse"]["repairs"])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--agent", type=pathlib.Path, default=ROOT / "results" / "agent_arm.jsonl")
    ap.add_argument("--e06", type=pathlib.Path,
                    default=ROOT / "results" / "e06_full_Qwen3-VL-8B-Instruct.jsonl")
    ap.add_argument("--out", type=pathlib.Path, default=ROOT / "results" / "agent_arm_compare.json")
    a = ap.parse_args()
    out = compare(a.agent, a.e06)
    print(json.dumps(out, indent=2))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(out, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
