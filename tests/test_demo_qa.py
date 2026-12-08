"""The single-clip demo's contract: bank shape, clip lookup, stable answers, loop.

`scripts/07_demo_qa.py` is what gets typed on stage, so the parts that can fail
silently are pinned here: a bank question without four options (a letter would
mean something different), a clip name that resolves to the wrong file, an answer
that changes between runs (impossible to rehearse), and a loop run that returns
no citations or no frames.

No clips, no GPU, no network: frames are synthetic file names, and the answers
come from the mock key by construction.

Run directly for readable output:  python tests/test_demo_qa.py
"""
import importlib.util
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import pytest                                              # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "07_demo_qa.py"
FPS = 15.0


def _demo():
    """Import scripts/07_demo_qa.py (its name starts with a digit)."""
    spec = importlib.util.spec_from_file_location("demo_qa", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    # register first: `@dataclass` with `from __future__ import annotations`
    # looks its own module up in sys.modules to resolve the string annotations
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# frames named like the real cache, 15 fps, 3 s
FRAMES = [f"clip/{i:03d}_{round(i / FPS * 1000):07d}.jpg" for i in range(int(3 * FPS))]


def test_bank_is_five_questions_with_four_options_each():
    bank = _demo().load_bank()
    assert len(bank) == 5
    assert len({b.qid for b in bank}) == 5
    assert {b.domain for b in bank} >= {"count", "action", "position", "cognition"}
    for b in bank:
        assert sorted(b.options) == list("ABCD")
        assert all(b.options.values())
        assert b.question.endswith("?")


def test_bank_rejects_a_question_without_four_options(tmp_path):
    demo = _demo()
    bad = tmp_path / "bank.json"
    bad.write_text(json.dumps({"questions": [
        {"id": "q", "question": "How many?", "options": {"A": "1", "B": "2", "C": "3"}}]}),
        encoding="utf-8")
    with pytest.raises(ValueError, match="exactly options A-D"):
        demo.load_bank(bad)


def test_clip_name_resolves_with_or_without_extension(tmp_path):
    demo = _demo()
    (tmp_path / "video_000851.mp4").write_bytes(b"")
    assert demo.resolve_clip("video_000851", tmp_path).name == "video_000851.mp4"
    assert demo.resolve_clip("video_000851.mp4", tmp_path).name == "video_000851.mp4"


def test_fetch_downloads_a_clip_that_is_not_on_disk(tmp_path, monkeypatch):
    """--fetch has to act before the file exists, or it can never do its job."""
    demo = _demo()
    videos = tmp_path / "demo_clips" / "videos"
    videos.mkdir(parents=True)

    class FakeLoopDemo:
        calls = []

        @staticmethod
        def ensure_frames(clip_ids, clips_dir, fps, size):
            FakeLoopDemo.calls.append((list(clip_ids), fps))
            (clips_dir / "videos").mkdir(parents=True, exist_ok=True)
            (clips_dir / "videos" / f"{clip_ids[0]}.mp4").write_bytes(b"")
            return clips_dir / "frames", [], ""

    monkeypatch.setattr(demo, "_loop_demo", lambda: FakeLoopDemo)
    clip = demo.resolve_clip("video_000002", videos, fetch=True)
    assert clip.exists() and clip.stem == "video_000002"
    assert FakeLoopDemo.calls == [(["video_000002"], demo.DEFAULT_FPS)]


def test_missing_clip_lists_what_is_available(tmp_path):
    demo = _demo()
    (tmp_path / "video_000001.mp4").write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="video_000001"):
        demo.resolve_clip("video_999999", tmp_path)


def test_answers_are_stable_per_clip_and_vary_across_clips():
    demo = _demo()
    a = demo.seeded_answer("video_000851", "count.strokes", 7)
    assert a == demo.seeded_answer("video_000851", "count.strokes", 7)   # rehearsable
    # the seed matters, but one pair can collide (1 in 4) -- compare a batch
    batch = [(f"video_{i:06d}", "count.strokes") for i in range(20)]
    assert ([demo.seeded_answer(c, q, 7) for c, q in batch]
            != [demo.seeded_answer(c, q, 8) for c, q in batch])
    letters = {demo.seeded_answer(f"video_{i:06d}", "count.strokes", 7) for i in range(200)}
    assert letters == set("ABCD")                                       # no constant answer


def test_five_questions_run_the_loop_and_cite_real_evidence():
    demo = _demo()
    rows = demo.ask_all(demo.load_bank(), "video_000851", FRAMES, FPS, seed=7)
    assert len(rows) == 5
    for bq, trace, key_answer in rows:
        assert trace.frames_used > 0
        assert len(trace.rounds) >= 1
        assert key_answer in "ABCD"
        assert trace.cited and set(trace.cited) <= {e.eid for e in trace.evidence}
        assert demo.extract_choice(trace.answer, bq.n_options) == key_answer


def test_missing_frame_cache_says_use_fetch(tmp_path, monkeypatch):
    demo = _demo()
    monkeypatch.setattr(demo, "FRAMES", tmp_path / "frames")
    clip = tmp_path / "video_000851.mp4"
    clip.write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="--fetch"):
        demo.load_frames(clip, FPS, fetch=False)


def test_main_reports_a_missing_clip_without_a_traceback(capsys):
    demo = _demo()
    assert demo.main(["video_000999"]) == 2
    err = capsys.readouterr().err
    assert "not found" in err


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"ok   {fn.__name__}")
    print(f"{len(fns)} passed")
