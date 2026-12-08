# Agent loop demonstration -- qualitative, mock agent, no accuracy claimed

**Question (cognition):** For the last shot of the bottom player in this rally, which of the following evaluations best matches the actual performance?  
**qid** `hitting_comment2_updated/video_000851` | **clip** `video_000851` | **frames used** 34 | **rounds** 2

**Frames per round:** 21 + 13 = 34. The 25-frame cap is *per round*; equalising the TOTAL against the baseline is a phase-3 decision (rule 4), recorded on the trace.

*frame cache: demo_clips\frames at 15 fps*

| Round | Plan | Evidence returned | Reflection |
|---|---|---|---|
| 1 | Scan 0s-2.8s @ 8.93 fps asked / 7.5 shown, low res, full crop<br>21 frames (21 new) | `e1` 0.00-3.17s <no stroke>: rally ends with the shuttle landing in court | Insufficient (0.55): evidence covers only the opening; seek the later part of the rally at... |
| 2 | Inspect 1.12s-1.96s @ 25 fps asked / 15.5 shown, high res, full crop<br>13 frames (7 new) | `e2` 1.26-1.66s <net shot>: racket meets the shuttle, contact 1 visible<br>`e3` 1.58-1.98s <drop>: racket meets the shuttle, contact 2 visible<br>`e4` 1.91-2.31s <smash>: racket meets the shuttle, contact 3 visible | Sufficient (0.82): answer **B**, citing `e3`, `e4` |

**What the demo shows**

- The loop ran end to end: 2 rounds, 34 frames total; the 25-frame per-round cap and the 3-round cap were both respected.
- Every id the answer cites (`e3, e4`) is evidence the observer actually returned; 0 unknown id(s) were filtered out before the slide.
- The re-plan changed the allocation: 0s-2.8s -> 1.12s-1.96s, and 7 of round 2's 13 frames were never seen in round 1.

**Protocol issues it exposes**

- The plan asked for 25 fps but the cache holds 15 fps, so density was capped by what was extracted, not by what the agent requested -- the clamp is visible only in the frame count. A denser cache is needed before the density claim can be tested.
- Budget is counted **per round**: 34 frames over 2 rounds against a 25-frame single-shot baseline. Equalising the TOTAL is a phase-3 decision (rule 4), and the trace records the number either way.

---

## The same run, in full

### Round 1
**Plan** -- seek `the stroke played, coarse, across the rally`  
spans [0.0-2.8] @ 8.93 fps · resolution low · crop full · budget 25 frames

**Observer** -- 21 frames shown, evidence:
- `e1` [0.00-3.17s] (right back court) rally ends with the shuttle landing in court

**Reflection** -- **insufficient** (confidence 0.55): evidence covers only the opening; seek the later part of the rally at higher density

### Round 2
**Plan** -- seek `the racket-shuttle contact moment`  
spans [1.12-1.96] @ 25.0 fps · resolution high · crop full · budget 25 frames

**Observer** -- 13 frames shown, evidence:
- `e2` [1.26-1.66s] (right mid court) <net shot> racket meets the shuttle, contact 1 visible
- `e3` [1.58-1.98s] (right front court) <drop> racket meets the shuttle, contact 2 visible
- `e4` [1.91-2.31s] (mid back court) <smash> racket meets the shuttle, contact 3 visible

**Reflection** -- sufficient (confidence 0.82)

### Answer -- B
- cites: `e3`, `e4`
- explanation: The answer follows from e3, e4: the round-2 observations cover the window the first round missed.
