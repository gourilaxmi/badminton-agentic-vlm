#!/usr/bin/env python3
"""Run the agentic loop on ONE clip, against a fixed set of five questions.

    python scripts/07_demo_qa.py video_000851
    python scripts/07_demo_qa.py video_000851.mp4 --verbose     # per-round trace
    python scripts/07_demo_qa.py video_000999 --fetch           # download that clip
    python scripts/07_demo_qa.py --list                         # print the bank

The clip is looked up in `demo_clips/videos/` (the file name is enough, `.mp4`
optional); frames come from the 15 fps cache in `demo_clips/frames/`, built on
demand with `--fetch`.

Why a bank and not the clip's own questions: FBBench ships exactly ONE question
per clip (2,413 clips, 2,413 questions), so "the questions for this video" is one
question. The five in `demo_questions.json` are ours and identical for every
clip, which is what makes two clips comparable at a glance. Add `--fbbench` to
also ask the clip's own benchmark row, the only question here whose gold answer
is real.

QUALITATIVE, NOT A RESULT. Planner, observer and reflector are answered by
`src/bavlm/agent/mock.py`, so the letters below are deterministic placeholders
(seed + clip + question), not vision. What is real is the loop: budget, frame
selection, evidence ids, citation filtering, round cap. No accuracy may be
claimed from a run of this script (CLAUDE.md, HANDOVER step 5).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import pathlib
import sys
from dataclasses import dataclass

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bavlm.agent.loop import AgentLoop                    # noqa: E402
from bavlm.agent.mock import MockAgentBackend             # noqa: E402
from bavlm.eval.fbbench import extract_choice, load_questions  # noqa: E402

BANK_PATH = ROOT / "demo_questions.json"
VIDEOS = ROOT / "demo_clips" / "videos"
FRAMES = ROOT / "demo_clips" / "frames"
LETTERS = "ABCD"
DEFAULT_FPS = 15.0      # must match the cache; see 05_loop_demo.py for why 15
BUDGET = 25             # frames per round, same as the loop demo and the baseline
MAX_ROUNDS = 3


# ------------------------------------------------------------------ question bank

@dataclass
class BankQuestion:
    qid: str
    domain: str
    question: str
    options: dict[str, str]

    @property
    def n_options(self) -> int:
        return len(self.options)


def load_bank(path: pathlib.Path = BANK_PATH) -> list[BankQuestion]:
    """Load and validate the bank. Strict on purpose: a bank with three options
    would change what a letter means, and silently accepting it would make two
    runs incomparable."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: list[BankQuestion] = []
    for i, q in enumerate(raw.get("questions", []), 1):
        opts = {str(k).strip().upper(): str(v).strip() for k, v in dict(q["options"]).items()}
        if sorted(opts) != list(LETTERS):
            raise ValueError(f"{path.name}: question {i} ({q.get('id', '?')}) must have "
                             f"exactly options A-D, found {sorted(opts)}")
        text = str(q["question"]).strip()
        if not text:
            raise ValueError(f"{path.name}: question {i} has no text")
        out.append(BankQuestion(qid=str(q.get("id") or f"q{i:02d}"),
                                domain=str(q.get("domain") or "general"),
                                question=text, options=opts))
    if not out:
        raise ValueError(f"{path.name}: no questions")
    ids = [b.qid for b in out]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path.name}: duplicate question ids {ids}")
    return out


def seeded_answer(clip_id: str, qid: str, seed: int) -> str:
    """Deterministic placeholder answer: same (seed, clip, question) -> same letter.

    sha256 rather than `hash()` because Python salts string hashes per process;
    a demo that answers differently on every run is impossible to rehearse.
    """
    digest = hashlib.sha256(f"{seed}|{clip_id}|{qid}".encode()).digest()
    return LETTERS[digest[0] % len(LETTERS)]


# ------------------------------------------------------------------- clip + frames

def resolve_clip(name: str, videos_dir: pathlib.Path = VIDEOS,
                 fetch: bool = False, fps: float = DEFAULT_FPS) -> pathlib.Path:
    """`video_000851`, `video_000851.mp4` or a full path -> an existing file.

    With `fetch=True` a missing clip is downloaded first: `--fetch` has to work
    before the file exists, or it could never do its job.
    """
    p = pathlib.Path(name)
    if p.suffix.lower() != ".mp4":
        p = p.with_name(p.name + ".mp4")
    if not p.is_absolute():
        p = videos_dir / p.name
    if not p.exists() and fetch:
        _loop_demo().ensure_frames([p.stem], videos_dir.parent, fps, 448)
    if not p.exists():
        have = sorted(x.stem for x in videos_dir.glob("*.mp4"))
        raise FileNotFoundError(
            f"{p} not found.\n  available in demo_clips/videos: "
            + (", ".join(have) if have else "(none -- run once with --fetch)"))
    return p


def _loop_demo():
    """Import scripts/05_loop_demo.py (its name starts with a digit) to reuse
    `ensure_frames`, so both entry points build byte-identical caches."""
    spec = importlib.util.spec_from_file_location("loop_demo", ROOT / "scripts" / "05_loop_demo.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_frames(clip: pathlib.Path, fps: float, fetch: bool) -> list[str]:
    cache = FRAMES / clip.stem
    if not any(cache.glob("*.jpg")):
        if not fetch:
            raise FileNotFoundError(
                f"no frame cache for {clip.stem} at {cache}\n"
                f"  re-run with --fetch (downloads this one clip, ~0.4 MB)")
        _loop_demo().ensure_frames([clip.stem], ROOT / "demo_clips", fps, 448)
    frames = sorted(str(p) for p in cache.glob("*.jpg"))
    if not frames:
        raise FileNotFoundError(f"frame cache for {clip.stem} is empty: {cache}")
    return frames


# --------------------------------------------------------------------------- run

def ask_all(bank: list[BankQuestion], clip_id: str, frames: list[str],
            fps: float, seed: int) -> list[tuple[BankQuestion, object, str]]:
    """One loop run per bank question. Returns (question, trace, key answer)."""
    key = {b.question: seeded_answer(clip_id, b.qid, seed) for b in bank}
    backend = MockAgentBackend(answer_key=key, seed=seed)
    loop = AgentLoop(backend, budget=BUDGET, max_rounds=MAX_ROUNDS, clip_fps=fps)
    out = []
    for b in bank:
        trace = loop.run(qid=f"{b.qid}/{clip_id}", clip_id=clip_id,
                         question=b.question, frames=frames, domain=b.domain)
        out.append((b, trace, key[b.question]))
    return out


# ------------------------------------------------------------------------ printing

def _dash(width: int = 78) -> str:
    return "-" * width


def print_question(i: int, bq: BankQuestion, trace, key_answer: str,
                   verbose: bool = False) -> None:
    print(f"Q{i}  [{bq.domain}]  {bq.question}")
    for letter, text in bq.options.items():
        print(f"     {letter}. {text}")
    answer = extract_choice(trace.answer, bq.n_options) or "(no answer)"
    per_round = " + ".join(str(r["frames_this_round"]) for r in trace.rounds)
    cites = ", ".join(trace.cited) or "(none)"
    print(f"     -> answer: {answer}    [mock key: {key_answer}]")
    print(f"        rounds {len(trace.rounds)} | frames {per_round} = {trace.frames_used}"
          f" | cites {cites}")
    if trace.explanation:
        print(f"        why: {trace.explanation}")
    if verbose:
        evidence = {e.eid: e for e in trace.evidence}
        for r in trace.rounds:
            p = r["plan"]
            spans = ", ".join(f"{s['start']}-{s['end']}s" for s in p["spans"])
            verdict = "sufficient" if r["sufficient"] else f"insufficient ({r['confidence']})"
            print(f"        round {r['round']}: seek '{p['what']}' [{spans}] "
                  f"@ {p['fps']:g} fps | {r['frames_this_round']} frames | {verdict}")
            for eid in r["evidence_ids"]:
                print(f"           {eid} {evidence[eid].to_prompt_line()}")
    print()


def print_summary(rows) -> None:
    print(_dash())
    print(f"{'Q':<3}{'domain':<11}{'answer':<8}{'key':<5}{'rounds':<8}{'frames':<8}cites")
    for i, (bq, trace, key_answer) in enumerate(rows, 1):
        answer = extract_choice(trace.answer, bq.n_options) or "-"
        print(f"{i:<3}{bq.domain:<11}{answer:<8}{key_answer:<5}"
              f"{len(trace.rounds):<8}{trace.frames_used:<8}"
              f"{', '.join(trace.cited) or '-'}")


# ---------------------------------------------------------------------- fbbench row

def print_fbbench_row(clip_id: str, frames: list[str], fps: float) -> bool:
    """Ask the clip's own benchmark question -- the only real gold in this demo."""
    try:
        rows = [q for q in load_questions(ROOT / "data" / "fbbench") if q.clip_id == clip_id]
    except FileNotFoundError:
        print("(no data/fbbench on this machine: skipped the benchmark question)")
        return False
    if not rows:
        print(f"(no FBBench row for {clip_id}: skipped the benchmark question)")
        return False
    q = rows[0]
    backend = MockAgentBackend(answer_key={q.question: q.answer})
    loop = AgentLoop(backend, budget=BUDGET, max_rounds=MAX_ROUNDS, clip_fps=fps)
    trace = loop.run(qid=q.qid, clip_id=clip_id, question=q.question,
                     frames=frames, domain=q.domain)
    answer = extract_choice(trace.answer, q.n_options)
    print(f"Q6  [{q.domain}]  the clip's own FBBench question ({q.subtask})")
    print(f"     {q.question}")
    for i, text in enumerate(q.options):
        print(f"     {LETTERS[i]}. {text}")
    print(f"     -> answer: {answer or '(no answer)'}    gold {q.answer} "
          f"| rounds {len(trace.rounds)} | frames {trace.frames_used}")
    print()
    return True


# --------------------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("video", nargs="?", help="file name in demo_clips/videos (e.g. video_000851)")
    ap.add_argument("--list", action="store_true", help="print the question bank and exit")
    ap.add_argument("--questions", type=pathlib.Path, default=BANK_PATH,
                    help="question bank JSON (default demo_questions.json)")
    ap.add_argument("--fps", type=float, default=DEFAULT_FPS,
                    help=f"frame-cache fps, must match the cache (default {DEFAULT_FPS:g})")
    ap.add_argument("--fetch", action="store_true",
                    help="download this clip and build its frame cache if missing")
    ap.add_argument("--seed", type=int, default=7, help="seed for the mock answers (default 7)")
    ap.add_argument("--verbose", action="store_true", help="print each round of the loop")
    ap.add_argument("--fbbench", action="store_true",
                    help="also ask the clip's own FBBench question (real gold answer)")
    args = ap.parse_args(argv)

    bank = load_bank(args.questions)

    if args.list:
        print(f"{len(bank)} fixed questions from {args.questions.name}\n")
        for i, bq in enumerate(bank, 1):
            print(f"Q{i}  [{bq.domain}]  {bq.question}")
            for letter, text in bq.options.items():
                print(f"     {letter}. {text}")
            print()
        return 0

    if not args.video:
        ap.error("give a video file name (see --list for the question bank, or --help)")

    try:
        clip = resolve_clip(args.video, fetch=args.fetch, fps=args.fps)
    except FileNotFoundError as e:
        print(str(e), file=sys.stderr)
        return 2
    try:
        frames = load_frames(clip, args.fps, args.fetch)
    except FileNotFoundError as e:
        print(str(e), file=sys.stderr)
        return 2

    duration = len(frames) / args.fps
    print(_dash())
    print(f"{clip.name}   {duration:.2f} s | {len(frames)} frames cached @ {args.fps:g} fps")
    print(f"{len(bank)} fixed questions ({args.questions.name}) | backend: mock (seed {args.seed})")
    print("NO ACCURACY CLAIMED: judgement is mocked, the loop and citations are real")
    print(_dash())
    print()

    rows = ask_all(bank, clip.stem, frames, args.fps, args.seed)
    for i, (bq, trace, key_answer) in enumerate(rows, 1):
        print_question(i, bq, trace, key_answer, verbose=args.verbose)

    if args.fbbench:
        print_fbbench_row(clip.stem, frames, args.fps)

    print_summary(rows)
    print(_dash())
    print(f"{len(rows)} questions asked | "
          f"{sum(t.frames_used for _, t, _ in rows)} frames total | "
          f"clip {clip.stem}")
    print("budget is PER ROUND (cap 25): a 2-round total is not the 25-frame baseline "
          "(rule 4; equalising the total is phase 3)")
    print("mocked text: the 'why' line and the evidence spans are the mock's -- spans can "
          "run past the clip end. The loop, budget and citations are real")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
