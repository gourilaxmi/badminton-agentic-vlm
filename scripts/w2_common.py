"""Shared constants and helpers for the three W2 hit-centric stages.

Stages (each reads the artifacts of the one before it):
  1. scripts/08_w2_features.py  -- VideoMAE features for 20K train/val rallies
  2. scripts/08_w2_detector.py  -- train HitHead, run it on FBBench clips
  3. scripts/08_w2_arm.py       -- hit-centric frame selection + VLM answers

Artifacts live under one root (``--out``):
  features/<rally_id>.pt         per-rally features + soft labels
  feature_manifest.json          list of feature files with split/video/rally_id
  hit_detector.pt                trained HitHead state dict + metadata
  detector_outputs.jsonl         per-clip steps/peaks (one JSON row each)
  detector_manifest.json         detector run summary and diagnostics
  fbbench/                       cached FBBench question JSONs
  hc_frames/<clip_id>/*.jpg      selected frames for the arm run
  results/hit_centric_arm.jsonl  one result row per question
  results/hit_centric_arm_scores.json
"""
from __future__ import annotations

import itertools
import json
import pathlib
import time

VAL_MATCHES = 5
FPS_FEAT = 15.0
CLIP_LEN = 16
STRIDE = 2
FRAME_BATCH = 32
CLIP_BATCH = 16
EPOCHS = 20
PATIENCE = 4
LR = 1e-3
# Feature layout version. v1 = 16-frame clip mean pooled to one vector (no
# temporal signal left: within-rally std ~0.007). v2 = mean over the spatial
# tokens of every 2-frame tubelet group, so each feature step is 0.13 s wide.
FEATURE_VERSION = 2
# Head layout version. 1 = transformer encoder (did not fit the train rallies),
# 2 = residual temporal conv encoder.
HEAD_VERSION = 2
# Soft target around each hit contact: triangle of +/-0.4 s in feature steps.
TARGET_RADIUS_S = 0.4
TARGET_RADIUS_STEPS = int(round(TARGET_RADIUS_S * FPS_FEAT / STRIDE))
N_QUESTIONS = 500
SEED = 0
MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
BENCH_REPO = "Moujuruo/FineBadmintonBenchmark"
BENCH_REV = "ff86093a51efdf9a243a0635704952d404e99e52"
VIDEO_REPO = "Moujuruo/FineBadminton-20K"
E06_URL = (
    "https://raw.githubusercontent.com/gourilaxmi/badminton-agentic-vlm/main/"
    "results/e06_full_Qwen3-VL-8B-Instruct.jsonl"
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
INPUT_SIZE = 224

LOGFILE = None


def set_logfile(path) -> None:
    global LOGFILE
    LOGFILE = path


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    try:
        if LOGFILE is not None:
            with open(LOGFILE, "a") as fh:
                fh.write(line + "\n")
                fh.flush()
    except Exception:
        pass


def read_jsonl(path) -> list[dict]:
    """Read JSONL, skipping blank and truncated lines after a crash."""
    path = pathlib.Path(path)
    rows: list[dict] = []
    if not path.exists():
        return rows
    for line in path.open():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            log(f"skipping malformed JSONL line in {path.name}")
    return rows


def latest_by_qid(path) -> dict[str, dict]:
    """Latest row for each qid; an appended retry replaces the old row."""
    return {r["qid"]: r for r in read_jsonl(path) if isinstance(r, dict) and "qid" in r}


def compact_jsonl(path, rows) -> None:
    """Rewrite a JSONL file without duplicate qids or bad lines."""
    path = pathlib.Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    tmp.replace(path)


def find_model_dir():
    for p in pathlib.Path("/kaggle/input").rglob("config.json"):
        if "videomae" in str(p).lower():
            return p.parent
    return None


def download_20k(out: pathlib.Path) -> pathlib.Path:
    from huggingface_hub import snapshot_download

    ann = out / "fb20k"
    if not any(ann.rglob("finebadminton-20K/*.json")):
        log("downloading 20K annotations")
        snapshot_download(
            VIDEO_REPO,
            repo_type="dataset",
            local_dir=str(ann),
            allow_patterns=["finebadminton-20K/*.json", "benchmark_source_videos.txt", "README.md"],
        )
    return ann


def ensure_video(video: str, videos_dir: pathlib.Path) -> pathlib.Path:
    from huggingface_hub import hf_hub_download

    local = videos_dir / video
    if local.exists() and local.stat().st_size > 0:
        return local
    videos_dir.mkdir(parents=True, exist_ok=True)
    hf_hub_download(
        VIDEO_REPO,
        filename=f"videos/{video}",
        repo_type="dataset",
        local_dir=str(videos_dir.parent),
    )
    return local


def download_fbbench(out: pathlib.Path) -> pathlib.Path:
    from huggingface_hub import snapshot_download

    bench_dir = out / "fbbench"
    if not any(bench_dir.rglob("benchmark_*.json")):
        log("downloading fbbench annotations")
        snapshot_download(
            BENCH_REPO,
            repo_type="dataset",
            revision=BENCH_REV,
            local_dir=str(bench_dir),
            allow_patterns=["finebadmintonbenchmark/*.json"],
        )
    return bench_dir


def indices_15fps(start: int, end: int, native_fps: float):
    """Return unique native frame indices at ~15 fps, plus the nominal count."""
    n15 = max(1, int(round((end - start + 1) / native_fps * FPS_FEAT)))
    idxs = []
    for i in range(n15):
        ni = start + int(round(i * native_fps / FPS_FEAT))
        idxs.append(min(end, max(start, ni)))
    return list(dict.fromkeys(idxs)), n15


class FrameReader:
    """Read native frame indices with decord; fall back to OpenCV on failure.

    decord 0.6.0 fails to seek in some long 20K match videos (0032, 0040) with
    DECORDError from get_batch, while OpenCV decodes the same files correctly.
    """

    def __init__(self, path) -> None:
        self.path = str(path)
        self._vr = None
        self._cap = None
        try:
            from decord import VideoReader

            self._vr = VideoReader(self.path)
            self.fps = float(self._vr.get_avg_fps()) or 25.0
            self.n_frames = len(self._vr)
        except Exception as e:
            log(f"decord open failed for {path}: {e}; using OpenCV")
            self._open_cv2()

    def _open_cv2(self) -> None:
        import cv2

        cap = cv2.VideoCapture(self.path)
        if not cap.isOpened():
            raise RuntimeError(f"cannot open video {self.path}")
        self._cap = cap
        self.fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
        self.n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def get_avg_fps(self) -> float:
        return self.fps

    def __len__(self) -> int:
        return self.n_frames

    def get_batch(self, idxs):
        """Return uint8 [k, H, W, 3] frames for the requested native indices."""
        idxs = [int(i) for i in idxs]
        if self._vr is not None:
            try:
                return self._vr.get_batch(idxs).asnumpy()
            except Exception as e:
                log(f"decord decode failed for {self.path}: {e}; switching to OpenCV")
                self._vr = None
                self._open_cv2()
        return self._read_cv2(idxs)

    def _read_cv2(self, idxs: list[int]):
        import cv2
        import numpy as np

        order = sorted(set(idxs))
        wanted = {i: k for k, i in enumerate(order)}
        out = [None] * len(order)
        cap = self._cap
        cap.set(cv2.CAP_PROP_POS_FRAMES, order[0])
        i = order[0]
        last = order[-1]
        while i <= last:
            ok, frame = cap.read()
            if not ok:
                break
            if i in wanted:
                out[wanted[i]] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            i += 1
        if any(f is None for f in out):
            raise RuntimeError(f"OpenCV could not read frames {order[0]}..{last}")
        by_idx = {i: f for i, f in zip(order, out)}
        return np.stack([by_idx[i] for i in idxs], axis=0)


def preprocess_window(arr, device: str):
    """Resize + centre-crop + ImageNet-normalize uint8 HWC frames on device (fp16).

    Doing this on the GPU replaces the slow PIL/AutoProcessor path that made
    stage 1 take ~30 s per rally on T4.
    """
    import torch
    import torch.nn.functional as F

    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    out = []
    n = arr.shape[0]
    for c in range(0, n, 8):
        x = torch.from_numpy(arr[c:c + 8]).to(device).permute(0, 3, 1, 2)
        x = x.to(torch.float32).mul_(1.0 / 255.0)
        h, w = int(x.shape[-2]), int(x.shape[-1])
        scale = INPUT_SIZE / min(h, w)
        nh = max(INPUT_SIZE, int(round(h * scale)))
        nw = max(INPUT_SIZE, int(round(w * scale)))
        x = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False)
        top = (nh - INPUT_SIZE) // 2
        left = (nw - INPUT_SIZE) // 2
        x = x[:, :, top:top + INPUT_SIZE, left:left + INPUT_SIZE]
        x = (x - mean) / std
        out.append(x.to(torch.float16))
    return torch.cat(out, dim=0)


def _slice_features(hidden, take: int, t_slices: int):
    """Pool one VideoMAE output into per-tubelet features [take, k, D]."""
    if hidden.dim() == 3 and hidden.shape[1] % t_slices == 0:
        # (B, T*H*W, D): average the spatial tokens of every temporal tubelet
        return hidden.view(take, t_slices, -1, hidden.shape[-1]).mean(dim=2)
    # Fallback for models without a tubelet grid: one pooled vector per clip.
    if hidden.dim() == 3:
        vec = hidden.mean(dim=1)
    elif hidden.dim() == 2:
        vec = hidden
    else:
        vec = hidden.reshape(take, 1, -1).mean(dim=1)
    return vec.unsqueeze(1)


def extract_features_gpu(read_batch, uniq: list[int], n_steps: int, vm, device: str):
    """Decode frames at ``uniq`` in small windows and return [T, D] features.

    ``read_batch(indices)`` returns a uint8 [k, H, W, 3] array. Each sliding
    16-frame clip is split into its 8 temporal tubelets (2 frames each at
    15 fps) and each tubelet is pooled over its 196 spatial tokens. Tubelet k
    of the clip starting at step j belongs to feature step j + k, so every
    step averages the 8 tubelets that cover it. Mean-pooling the whole clip
    erased the hit motion; per-tubelet pooling keeps a 0.13 s resolution.

    Decode windows and accumulation stay bounded, so a long clip never needs
    all of its frames in device memory at once.
    """
    import torch

    n = len(uniq)
    t_slices = max(1, CLIP_LEN // 2)
    use_amp = str(device).startswith("cuda")
    batch = CLIP_BATCH
    acc = None
    cnt = torch.zeros(n_steps, dtype=torch.float64)
    for w in range(0, n, FRAME_BATCH):
        span_end = min(n, w + FRAME_BATCH + CLIP_LEN - STRIDE)
        arr = read_batch(uniq[w:span_end])
        frames = preprocess_window(arr, device)
        del arr
        j_local = list(range(0, min(n - w, FRAME_BATCH), STRIDE))
        j = 0
        with torch.inference_mode():
            while j < len(j_local):
                take = min(batch, len(j_local) - j)
                idx = []
                for k in range(take):
                    s = j_local[j + k]
                    ids = list(range(s, min(int(frames.shape[0]), s + CLIP_LEN)))
                    if len(ids) < CLIP_LEN:
                        ids += [ids[-1] if ids else int(frames.shape[0]) - 1] * (CLIP_LEN - len(ids))
                    idx.append(ids)
                clips = frames[torch.tensor(idx, device=device)].to(torch.float32)
                try:
                    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                        out = vm(pixel_values=clips)
                except RuntimeError as e:
                    if "out of memory" in str(e).lower() and take > 1:
                        batch = max(1, take // 2)
                        if use_amp:
                            torch.cuda.empty_cache()
                        continue
                    raise
                hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out.pooler_output
                sl = _slice_features(hidden, take, t_slices).detach().float().cpu()
                if acc is None:
                    acc = torch.zeros(n_steps, int(sl.shape[-1]), dtype=torch.float64)
                for bi in range(take):
                    g = w // STRIDE + j_local[j + bi] // STRIDE
                    for k in range(int(sl.shape[1])):
                        p = g + k
                        if p < n_steps:
                            acc[p] += sl[bi, k]
                            cnt[p] += 1.0
                j += take
                del clips, out, hidden, sl
        del frames
    return (acc / cnt.clamp_min(1.0).unsqueeze(1)).float()


def select_questions(questions, n_questions: int = N_QUESTIONS):
    """The deterministic 500-question screening subset (round-robin by subtask)."""
    by_sub = {}
    for q in questions:
        by_sub.setdefault(q.subtask, []).append(q)
    return [
        q for grp in itertools.zip_longest(*by_sub.values()) for q in grp if q
    ][:n_questions]
