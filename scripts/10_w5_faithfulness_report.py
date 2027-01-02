#!/usr/bin/env python3
"""W5 task 1 report -- flip rates for the four text-level conditions.

Reads `results/w5_faithfulness_rows.jsonl` (written on Kaggle by
`scripts/10_w5_faithfulness.py`) and writes `results/w5_faithfulness_report.json`:

  overall rows          n, same, flip, abstain, malformed, flip rate
  by domain rows        protocol rule 5: never overall alone
  cited subset rows     only questions where the trace has >= 1 cited item
  gap cited - random    paired by question, 95% bootstrap CI (2,000 resamples)

A trace with no cited item is an exact no-op under cited / random-matched /
filler, so its outcome equals the reprompt floor; those rows are kept in the
n = 150 table and the restricted table shows the effect without them.

Usage:
  python scripts/10_w5_faithfulness_report.py \
      --rows results/w5_faithfulness_rows.jsonl \
      --out results/w5_faithfulness_report.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random

CONDITIONS = ("reprompt", "cited", "random_matched", "filler")
OUTCOMES = ("same", "flip", "abstain", "malformed")
N_BOOT = 2000
SEED = 0


def read_jsonl(path: pathlib.Path) -> list[dict]:
    rows = []
    for line in path.open(encoding="utf-8"):
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def condition_stats(rows: list[dict], cond: str) -> dict:
    """Outcome counts and flip rate for one condition."""
    counts = {o: 0 for o in OUTCOMES}
    n = 0
    n_cited = 0
    for r in rows:
        c = (r.get("conditions") or {}).get(cond)
        if not c:
            continue
        n += 1
        if (r.get("n_cited") or 0) > 0:
            n_cited += 1
        o = c.get("outcome", "malformed")
        counts[o if o in counts else "malformed"] += 1
    return {
        "n": n,
        "n_with_cited": n_cited,
        "same": counts["same"],
        "flip": counts["flip"],
        "abstain": counts["abstain"],
        "malformed": counts["malformed"],
        "flip_rate": round(counts["flip"] / n, 4) if n else None,
    }


def gap_stats(rows: list[dict], seed: int = SEED, n_boot: int = N_BOOT) -> dict:
    """cited minus random-matched flip rate, paired by question, with CI."""
    pairs = []
    for r in rows:
        c = (r.get("conditions") or {})
        if "cited" not in c or "random_matched" not in c:
            continue
        pairs.append((
            int(c["cited"].get("outcome") == "flip"),
            int(c["random_matched"].get("outcome") == "flip"),
        ))
    n = len(pairs)
    if n == 0:
        return {"n": 0, "cited_flip_rate": None, "random_flip_rate": None,
                "gap_pt": None, "ci95_low_pt": None, "ci95_high_pt": None}
    cited = sum(a for a, _ in pairs) / n
    rand = sum(b for _, b in pairs) / n
    rng = random.Random(seed)
    diffs = []
    for _ in range(n_boot):
        s = 0
        for _ in range(n):
            a, b = pairs[rng.randrange(n)]
            s += a - b
        diffs.append(100.0 * s / n)
    diffs.sort()
    lo = diffs[int(0.025 * n_boot)]
    hi = diffs[int(0.975 * n_boot) - 1]
    return {
        "n": n,
        "cited_flip_rate": round(cited, 4),
        "random_flip_rate": round(rand, 4),
        "gap_pt": round(100.0 * (cited - rand), 2),
        "ci95_low_pt": round(lo, 2),
        "ci95_high_pt": round(hi, 2),
    }


def table(rows: list[dict]) -> dict:
    """All four conditions overall and per domain, plus gap with CI."""
    domains = sorted({r.get("domain") for r in rows if r.get("domain")})
    out = {
        "n": len(rows),
        "conditions": {c: condition_stats(rows, c) for c in CONDITIONS},
        "by_domain": {
            d: {c: condition_stats([r for r in rows if r.get("domain") == d], c)
                for c in CONDITIONS}
            for d in domains
        },
        "gap_cited_minus_random": gap_stats(rows),
    }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=pathlib.Path,
                    default=pathlib.Path("results/w5_faithfulness_rows.jsonl"))
    ap.add_argument("--out", type=pathlib.Path,
                    default=pathlib.Path("results/w5_faithfulness_report.json"))
    a = ap.parse_args()
    rows = [r for r in read_jsonl(a.rows) if not r.get("error")]
    rows_cited = [r for r in rows if (r.get("n_cited") or 0) > 0]
    report = {
        "rows_file": str(a.rows),
        "n_rows": len(rows),
        "n_with_cited": len(rows_cited),
        "n_without_cited": len(rows) - len(rows_cited),
        "conditions": list(CONDITIONS),
        "outcome_codes": list(OUTCOMES),
        "all": table(rows),
        "cited_subset": table(rows_cited),
        "checks": {
            "prompt_mismatches": int(sum(
                1 for r in rows if r.get("prompt_match") is False)),
            "frame_replay": {
                m: int(sum(1 for r in rows if r.get("frame_replay") == m))
                for m in ("exact", "nearest", "count_mismatch")
            },
            "errors": int(sum(1 for r in read_jsonl(a.rows) if r.get("error"))),
            "flip_equals_reprompt_when_no_cited": all(
                (r["conditions"]["cited"]["outcome"]
                 == r["conditions"]["reprompt"]["outcome"])
                for r in rows if not (r.get("n_cited") or 0)),
        },
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2))
    print(json.dumps({
        "n_rows": report["n_rows"],
        "n_with_cited": report["n_with_cited"],
        "checks": report["checks"],
        "all": report["all"]["conditions"],
        "cited_subset": report["cited_subset"]["conditions"],
        "gap_all": report["all"]["gap_cited_minus_random"],
        "gap_cited": report["cited_subset"]["gap_cited_minus_random"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
