"""The demo artifact's contract: the contact sheet shows the run that happened.

`results/loop_demo_sheet.png` is what the presentation points at, so it has to
be re-derivable from the trace rather than decorated by hand: one row per round,
the frames chosen by the REAL selector, and borders exactly on the frames the
answer cited. These tests run the sheet builder against a synthetic frame cache,
so they need no clips, no GPU and no network.

Run directly for readable output:  python tests/test_loop_sheet.py
"""
import importlib.util
import pathlib
import sys
from dataclasses import asdict

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import pytest                                              # noqa: E402

from bavlm.data.schema import Evidence, Plan, Span, Trace   # noqa: E402

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "05_loop_demo.py"


def _demo():
    """Import scripts/05_loop_demo.py (its name starts with a digit)."""
    spec = importlib.util.spec_from_file_location("loop_demo", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


FPS = 6.0
FRAMES = [f"{i:03d}_{round(i / FPS * 1000):07d}.jpg" for i in range(30)]  # 0 .. 4.83 s


@pytest.fixture()
def cache(tmp_path):
    """A frame cache with the real filename contract, 30 frames at 6 fps."""
    pytest.importorskip("PIL")
    from PIL import Image

    d = tmp_path / "frames" / "clip_1"
    d.mkdir(parents=True)
    for name in FRAMES:
        Image.new("RGB", (64, 36), (30, 90, 40)).save(d / name)
    return tmp_path / "frames"


def _trace(cache) -> Trace:
    """Two rounds: coarse whole clip, then a narrow window (the demo's shape)."""
    r1 = Plan(what="every contact", spans=[Span(0.0, 4.8)], fps=2.0, budget=25)
    r2 = Plan(what="the contact moment", spans=[Span(2.0, 3.0)], fps=25.0, budget=25)
    ev = [
        Evidence(Span(0.0, 4.8), "coarse pass", eid="e1"),
        Evidence(Span(2.0, 2.4), "contact A", eid="e2"),
        Evidence(Span(2.5, 2.9), "contact B", eid="e3"),
    ]
    t = Trace(question_id="q1", clip_id="clip_1", question="How many strokes?",
              domain="count", evidence=ev, cited=["e2"], answer="B")
    shown1 = _demo().observer.select_frames(
        [str(cache / "clip_1" / n) for n in FRAMES], r1, cache_fps=FPS)
    shown2 = _demo().observer.select_frames(
        [str(cache / "clip_1" / n) for n in FRAMES], r2, cache_fps=FPS)
    t.rounds = [
        {"round": 1, "plan": asdict(r1), "frames_this_round": len(shown1),
         "evidence_ids": ["e1"], "sufficient": False, "confidence": 0.55, "missing": "x"},
        {"round": 2, "plan": asdict(r2), "frames_this_round": len(shown2),
         "evidence_ids": ["e2", "e3"], "sufficient": True, "confidence": 0.82, "missing": ""},
    ]
    t.frames_used = len(shown1) + len(shown2)
    return t


def test_sheet_rows_match_the_trace_and_stay_in_their_spans(cache):
    demo, t = _demo(), _trace(cache)
    rows = demo.sheet_rows(t, cache, FPS)
    assert [len(p) for _, p in rows] == [r["frames_this_round"] for r in t.rounds]
    for r, picks in rows:
        (lo, hi), = [(s["start"], s["end"]) for s in r["plan"]["spans"]]
        for p in picks:
            assert lo <= demo.frame_time(p) < hi
    # the narrow second look is the denser one -- the point of the figure
    assert len(rows[1][1]) / 1.0 > len(rows[0][1]) / 4.8


def test_density_label_separates_a_rate_from_a_count():
    """25 fps is not "more frames" than 8 fps: the rate is per second."""
    demo = _demo()
    wide = {"spans": [{"start": 0.0, "end": 2.8}], "fps": 8.93}
    narrow = {"spans": [{"start": 1.12, "end": 1.96}], "fps": 25.0}
    assert demo.density_label(wide, 21) == "@ 8.93 fps asked / 7.5 shown"
    assert demo.density_label(narrow, 13) == "@ 25 fps asked / 15.5 shown"
    # the less dense round still has MORE frames, which is the whole point
    assert 21 > 13
    # an honoured request prints no suffix
    assert demo.density_label(narrow, 21) == "@ 25 fps"
    assert demo.density_label(wide, 25) == "@ 8.93 fps"


def test_new_frames_count_what_the_second_look_actually_bought(cache):
    """A re-plan whose frames round 1 already saw bought nothing -- say so."""
    demo, t = _demo(), _trace(cache)
    rows = demo.sheet_rows(t, cache, FPS)
    fresh = demo.new_frames_by_round(rows)
    assert len(fresh) == len(rows)
    assert len(fresh[0]) == len(rows[0][1])          # nothing seen before round 1
    assert fresh[1] <= {demo.frame_time(p) for p in rows[1][1]}
    # round 2's window (2.0-3.0 s) sits inside round 1's (0.0-4.8 s), but round 1
    # was thinned to 2 fps, so half of round 2's frames are genuinely new
    assert len(fresh[1]) == 4
    assert all(2.0 <= t < 3.0 for t in fresh[1])


def test_selection_is_capped_by_the_budget(cache):
    demo = _demo()
    t = _trace(cache)
    t.rounds[0]["plan"]["budget"] = 4
    rows = demo.sheet_rows(t, cache, FPS)
    assert len(rows[0][1]) <= 4


def test_border_marks_only_cited_evidence(cache):
    demo, t = _demo(), _trace(cache)
    cited = demo.cited_frame_times(t, cache)
    # e2 covers 2.0-2.4 s: frames at 2.0, 2.167, 2.333 (6 fps)
    assert cited == [pytest.approx(2.0, abs=1e-6), pytest.approx(2.166, abs=1e-3),
                     pytest.approx(2.333, abs=1e-3)]
    assert all(2.0 <= c < 2.4 for c in cited)


def test_contact_sheet_writes_a_png_with_one_row_per_round(cache, tmp_path):
    pytest.importorskip("PIL")
    from PIL import Image

    demo, t = _demo(), _trace(cache)
    out = demo.contact_sheet(t, cache, FPS, tmp_path / "sheet.png", cols=9, thumb_w=150)
    assert out.exists() and out.stat().st_size > 1000
    im = Image.open(out)
    # the legend must actually be on the figure: green border swatch + blue tick
    px = im.convert("RGB").load()
    bottom = range(im.size[1] - demo.SHEET_LEGEND, im.size[1])
    assert any(px[x, y] == demo.BORDER for y in bottom for x in range(im.size[0]))
    assert any(px[x, y] == demo.NEW_TICK for y in bottom for x in range(im.size[0]))
    rows = demo.sheet_rows(t, cache, FPS)
    thumb_h = round(150 * 9 / 16)
    want_h = (demo.SHEET_PAD
              + sum(demo.SHEET_HEADER + demo.SHEET_TIMELINE
                    + (-(-len(p) // 9)) * (thumb_h + 18 + demo.SHEET_GAP) for _, p in rows)
              + demo.SHEET_LEGEND + demo.SHEET_PAD)
    assert im.size == (demo.SHEET_PAD * 2 + 9 * 150 + 8 * demo.SHEET_GAP, want_h)
