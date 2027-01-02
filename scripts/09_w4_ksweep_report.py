#!/usr/bin/env python3
"""W4 task 3 -- K-sweep report: agent-K vs uniform-K at K in {8, 16, 25}.

Reads the paired arms on the same 500-question subset and writes one table
per K: per-domain and overall accuracy with paired McNemar, bootstrap CI,
frames and tokens for both arms.

Per-question budget at sweep point K: K_q(K) = min(K, e06 n_frames). The e06
frame count is the uniform baseline's own number (capped at 25); for short
clips with fewer than K uniform 2 FPS frames both arms get that count (rule 4).

Sources:
  K = 8, 16  results/w4_ksweep_agent_k{K}.jsonl, results/w4_ksweep_uniform_k{K}.jsonl
  K = 25     results/w4_agent_arm.jsonl, results/w4_uniform_cache_arm.jsonl
             (the committed W4 agent arm and harness-equivalent uniform-K arm;
              at K = 25, K_q(K) = e06 n_frames)

Usage:
    python scripts/09_w4_ksweep_report.py --out results/w4_ksweep_compare.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]

PAIRS = {
    8: (ROOT / "results" / "w4_ksweep_agent_k8.jsonl",
        ROOT / "results" / "w4_ksweep_uniform_k8.jsonl"),
    16: (ROOT / "results" / "w4_ksweep_agent_k16.jsonl",
         ROOT / "results" / "w4_ksweep_uniform_k16.jsonl"),
    25: (ROOT / "results" / "w4_agent_arm.jsonl",
         ROOT / "results" / "w4_uniform_cache_arm.jsonl"),
}


def _load_compare():
    """Import scripts/09_w3_compare.py for paired_stats/read_latest."""
    spec = importlib.util.spec_from_file_location(
        "w3_compare", ROOT / "scripts" / "09_w3_compare.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


CMP = _load_compare()


def one_k(k: int, agent_path: pathlib.Path, uniform_path: pathlib.Path) -> dict:
    """Paired agent-K vs uniform-K stats for one sweep point."""
    agent = CMP.read_latest(agent_path)
    uniform = CMP.read_latest(uniform_path)
    qids = sorted(set(agent) & set(uniform))
    a_rows = [agent[q] for q in qids]
    u_rows = [uniform[q] for q in qids]
    gold = [r["gold"] for r in a_rows]
    n = max(len(qids), 1)

    def mean(rows, key) -> float:
        return round(float(sum(r.get(key) or 0 for r in rows)) / n, 3)

    out = {
        "K": k,
        "n_matched": len(qids),
        "n_agent_rows": len(agent),
        "n_uniform_rows": len(uniform),
        "budget_mismatches_agent_vs_uniform": int(sum(
            1 for a, u in zip(a_rows, u_rows) if a.get("K_q") != u.get("K_q"))),
        "agent_budget_violations": int(sum(
            1 for a in a_rows if a.get("unique_frames") is not None
            and a.get("K_q") is not None
            and int(a["unique_frames"]) > int(a["K_q"]))),
        "uniform_frame_count_mismatches": int(sum(
            1 for u in u_rows if u.get("n_frames") != u.get("K_q"))),
        "errors_agent": int(sum(1 for r in a_rows if r.get("error"))),
        "errors_uniform": int(sum(1 for r in u_rows if r.get("error"))),
        "unparsed_agent": int(sum(1 for r in a_rows if r.get("pred") is None)),
        "unparsed_uniform": int(sum(1 for r in u_rows if r.get("pred") is None)),
        "K_cap_binding": int(sum(1 for a in a_rows if int(a.get("K_q") or 0) == k)),
        "overall": CMP.paired_stats(a_rows, u_rows, gold),
        "by_domain": {},
        "frames": {
            "K_q_mean": mean(a_rows, "K_q"),
            "agent_unique_frames_mean": mean(a_rows, "unique_frames"),
            "agent_frame_touches_mean": mean(a_rows, "frame_touches"),
            "agent_answer_frames_mean": mean(a_rows, "answer_frames"),
            "uniform_n_frames_mean": mean(u_rows, "n_frames"),
        },
        "tokens": {
            "agent_input_tokens_mean": mean(a_rows, "input_tokens"),
            "agent_visual_tokens_mean": mean(a_rows, "visual_tokens"),
            "uniform_input_tokens_mean": mean(u_rows, "input_tokens"),
            "uniform_visual_tokens_mean": mean(u_rows, "visual_tokens"),
        },
    }
    for d in sorted({r.get("domain") for r in a_rows}):
        idx = [i for i, r in enumerate(a_rows) if r.get("domain") == d]
        out["by_domain"][d] = CMP.paired_stats(
            [a_rows[i] for i in idx], [u_rows[i] for i in idx],
            [gold[i] for i in idx])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=pathlib.Path,
                    default=ROOT / "results" / "w4_ksweep_compare.json")
    a = ap.parse_args()
    out: dict = {"protocol_K_q": "min(K, e06 n_frames)", "by_K": {}}
    for k, (agent_path, uniform_path) in PAIRS.items():
        if not agent_path.exists() or not uniform_path.exists():
            print(f"K={k}: missing input, skipped "
                  f"({agent_path.name}, {uniform_path.name})", file=sys.stderr)
            continue
        out["by_K"][str(k)] = one_k(k, agent_path, uniform_path)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
