"""VLM backend with mock modes.

Mock mode exists so the ENTIRE pipeline -- frame loading, prompting, answer
extraction, scoring, per-domain breakdown, the manifest, later the agentic loop
and the faithfulness ablation -- can be developed and tested on a laptop with no
GPU, no model download and no Kaggle quota spent.

The two modes that matter most:

    oracle  -> always returns the correct answer. The scorer MUST report 100%.
               Anything less means the plumbing is broken: question IDs not
               matching the answer key, a shuffled option order, an off-by-one.
               This catches more bugs than any other single check.

    random  -> uniform random option. The scorer MUST report ~25% on 4-option
               questions. Much higher means the scorer is marking wrong answers
               correct. Much lower means it is marking correct ones wrong.

Run both before you ever touch a GPU. If oracle is not 100% and random is not
near chance, your numbers would have been wrong and you would not have known.
"""
from __future__ import annotations

import random
import re
from typing import Protocol, Sequence, runtime_checkable


@runtime_checkable
class VLMBackend(Protocol):
    """One interface, so experiments compare observation strategies rather than
    plumbing. Every backend -- mock, HuggingFace, vLLM, an API model -- answers
    to this."""

    name: str

    def generate(self, frames: Sequence, prompt: str, **kw) -> str:
        """frames may be paths, arrays or PIL images; mock backends ignore them."""
        ...


# --------------------------------------------------------------------------- mock

class MockBackend:
    """No model, no GPU. Returns a plausibly-shaped answer immediately.

    mode:
      oracle        correct answer every time              -> expect 100%
      random        uniform over the options               -> expect ~1/n
      noisy         correct with probability `accuracy`    -> expect ~accuracy
      always_a      always the first option                -> reveals key skew
      malformed     verbose prose around the answer        -> tests extraction
      refuse        unhelpful text, no option letter       -> tests the fallback
    """

    def __init__(self, mode: str = "random", answer_key: dict[str, str] | None = None,
                 accuracy: float = 0.4, seed: int = 0, n_options: int = 4) -> None:
        self.name = f"mock:{mode}"
        self.mode = mode
        self.key = answer_key or {}
        self.accuracy = accuracy
        self.n_options = n_options
        self.rng = random.Random(seed)
        self.calls = 0

        if mode in ("oracle", "noisy") and not self.key:
            raise ValueError(f"mode '{mode}' needs answer_key={{qid: letter}}")

    # -- helpers ----------------------------------------------------------
    def _letters(self) -> list[str]:
        return [chr(ord("A") + i) for i in range(self.n_options)]

    def _wrong(self, correct: str) -> str:
        pool = [l for l in self._letters() if l != correct]
        return self.rng.choice(pool) if pool else correct

    # -- the interface ----------------------------------------------------
    def generate(self, frames: Sequence, prompt: str, qid: str | None = None, **kw) -> str:
        self.calls += 1

        if self.mode == "always_a":
            return "A"

        if self.mode == "refuse":
            return "I cannot determine this from the frames provided."

        if self.mode == "random":
            return self.rng.choice(self._letters())

        correct = self.key.get(qid or "", "A")

        if self.mode == "oracle":
            return correct

        if self.mode == "noisy":
            return correct if self.rng.random() < self.accuracy else self._wrong(correct)

        if self.mode == "malformed":
            # the shape a real VLM actually produces when not constrained
            return (f"Looking at the sequence of frames, the player appears to "
                    f"execute the stroke in question. The answer is "
                    f"({correct}) based on the racket position.")

        raise ValueError(f"unknown mock mode: {self.mode}")


# --------------------------------------------------------------------------- real

_TS_MS = re.compile(r"_(\d+)\.jpe?g$", re.IGNORECASE)


def frames_fps(paths: Sequence, default: float) -> float:
    """Sampling rate of a frame list, from the `<i>_<ms>.jpg` cache names.

    Qwen2.5-VL puts absolute time into its position encoding, so the processor
    must be told the real rate. Left unset, transformers assumes 24 fps and a
    5 s clip at 2 FPS reads to the model as 0.4 s.
    """
    ts = [int(m.group(1)) for p in paths if (m := _TS_MS.search(str(p)))]
    if len(ts) == len(paths) and len(ts) > 1 and ts[-1] > ts[0]:
        return (len(ts) - 1) / ((ts[-1] - ts[0]) / 1000)
    return default


def avoid_gqa_math_fallback(capability: tuple[int, int] | None) -> bool:
    """On pre-Ampere GPUs, stop transformers passing `enable_gqa=True` to SDPA.

    With no attention mask (batch 1, no padding) transformers lets SDPA handle
    grouped-query attention itself. On a T4 (sm_75) the only kernel that accepts
    `enable_gqa` is the math one, which materialises the full attention matrix:
    measured +5.8 GiB at 4.8k tokens and an OOM at 14.4k for Qwen2.5-VL-7B's
    shape (28 query heads, 4 kv heads). Repeating the kv heads first lets the
    memory-efficient kernel run instead: +0.1 GiB at 14.4k. Same arithmetic,
    same outputs; only the kernel changes. Returns whether the patch applied.
    """
    if capability is None or capability >= (8, 0):
        return False
    from transformers.integrations import sdpa_attention

    sdpa_attention.use_gqa_in_sdpa = lambda *a, **k: False
    return True


# Fixed crop boxes (x0, y0, x1, y1 as fractions of the frame). The FBBench clips
# use a fixed overhead-behind camera; without a player tracker these boxes are
# the W3 approximation of the planner's `crop` choice and are recorded in the
# plan and the trace. They are observation choices of the agent, not a claim.
CROP_BOXES = {
    "full": (0.0, 0.0, 1.0, 1.0),
    "player": (0.15, 0.30, 0.85, 1.0),
    "net": (0.0, 0.25, 1.0, 0.75),
    "rear": (0.0, 0.0, 1.0, 0.55),
}


def load_frames(frames: Sequence, max_frames: int, short_side: int | None,
                crop: str | None = None) -> tuple[list, list]:
    """Load paths to RGB images; cap the count uniformly, never silently.

    Shared by every real backend, so an API model sees exactly the frames and
    resolution a local model does (rule 4).

    `crop` (W3): "full" keeps the frame and only downscales, as before. The
    other boxes crop the region first and then fit it to `short_side` (up or
    down), so the planned resolution is the token budget of the cropped view.
    """
    from PIL import Image

    if len(frames) > max_frames:
        step = len(frames) / max_frames
        frames = [frames[int(i * step)] for i in range(max_frames)]
    box = CROP_BOXES.get(crop or "full", (0.0, 0.0, 1.0, 1.0))
    cropped = box != (0.0, 0.0, 1.0, 1.0)
    imgs = []
    for f in frames:
        im = Image.open(f).convert("RGB") if isinstance(f, (str, bytes)) or hasattr(f, "__fspath__") else f
        if cropped:
            w, h = im.size
            im = im.crop((round(box[0] * w), round(box[1] * h),
                          round(box[2] * w), round(box[3] * h)))
        if short_side and (cropped or min(im.size) > short_side):
            s = short_side / min(im.size)
            im = im.resize((max(1, round(im.size[0] * s)), max(1, round(im.size[1] * s))),
                           Image.BICUBIC)
        imgs.append(im)
    return list(frames), imgs



class HFBackend:
    """Real model via transformers. Loaded lazily so importing this costs nothing.

    Tested with Qwen2.5-VL on transformers 5.19.0; the Kaggle notebook pins that
    version, because video-processor defaults (fps, pixel caps) have changed
    between releases and silently change what the model sees.

    MCQ answers are scored, not parsed: one forward pass, then the highest
    next-token logit among the option letters. That is guided decoding at its
    simplest -- deterministic (rule 9), never unparseable, no extra library.
    Free-form generation is kept for open-ended questions.

    Every call records `last_stats` (input and visual tokens, frames used) so
    efficiency is reported in tokens and frames, not wall-clock (rule 6).
    """

    def __init__(self, hf_id: str, dtype: str = "float16", max_frames: int = 64,
                 fps: float = 2.0, short_side: int | None = None,
                 device_map: str = "auto", attn_implementation: str = "sdpa",
                 max_memory: dict | None = None) -> None:
        self.name = hf_id
        self.hf_id = hf_id
        self.dtype = dtype          # T4 is sm_75: float16. bf16 needs sm_80+
        self.max_frames = max_frames
        self.fps = fps              # fallback when frame names carry no timestamps
        self.short_side = short_side  # resolution sweep: downscale at load, never upscale
        self.device_map = device_map
        self.attn_implementation = attn_implementation
        # "auto" fills cuda:0 first, leaving no room there for attention on a long
        # clip; a per-GPU cap spreads the weights so each card keeps headroom
        self.max_memory = max_memory
        self._model = None
        self._proc = None
        self.last_stats: dict = {}

    def _load(self) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        if torch.cuda.is_available():
            avoid_gqa_math_fallback(torch.cuda.get_device_capability(0))
        self._proc = AutoProcessor.from_pretrained(self.hf_id)
        self._model = AutoModelForImageTextToText.from_pretrained(
            self.hf_id,
            dtype=getattr(torch, self.dtype),
            device_map=self.device_map,
            attn_implementation=self.attn_implementation,
            **({"max_memory": self.max_memory} if self.max_memory else {}),
        ).eval()
        tok = self._proc.tokenizer
        self._video_pad = tok.convert_tokens_to_ids("<|video_pad|>")

    def _letter_ids(self, letters: Sequence[str]) -> list[int]:
        ids = []
        for L in letters:
            enc = self._proc.tokenizer.encode(L, add_special_tokens=False)
            if len(enc) != 1:
                raise ValueError(f"option letter {L!r} is not a single token: {enc}")
            ids.append(enc[0])
        return ids

    def _frames(self, frames: Sequence, short_side: int | None = None,
                crop: str | None = None) -> tuple[list, list]:
        side = self.short_side if short_side is None else short_side
        return load_frames(frames, self.max_frames, side, crop=crop)

    def _inputs(self, frames: Sequence, prompt: str, short_side: int | None = None,
                crop: str | None = None, timestamps: Sequence[float] | None = None):
        used, imgs = self._frames(frames, short_side=short_side, crop=crop)
        n_shown = len(imgs)
        if len(imgs) == 1:
            # the Qwen3-VL video path needs t > temporal_factor (2); a single
            # selected frame is sent twice with the same timestamp
            imgs = [imgs[0], imgs[0]]
            used = list(used) * 2
            if timestamps is not None and len(timestamps) == 1:
                timestamps = [timestamps[0], timestamps[0]]
            elif timestamps is None:
                timestamps = [0.0, 0.0]
        content = ([{"type": "video"}] if imgs else []) + [{"type": "text", "text": prompt}]
        text = self._proc.apply_chat_template([{"role": "user", "content": content}],
                                              tokenize=False, add_generation_prompt=True)
        kw: dict = {}
        if imgs:
            fps = frames_fps(used, self.fps)
            if timestamps is not None and len(timestamps) == len(used):
                # Qwen3-VL's prompt markers are computed as frame_index / fps.
                # Passing the true times as millisecond indices at 1000 fps
                # makes every <t seconds> marker carry the real frame time,
                # even when the agent chose irregular (non-uniform) frames.
                indices = [int(round(float(t) * 1000.0)) for t in timestamps]
                meta_fps = 1000.0
            else:
                indices = list(range(len(imgs)))
                meta_fps = fps
            kw = {"videos": [imgs], "do_sample_frames": False, "cap_pixels_per_frame": True,
                  "video_metadata": [{"total_num_frames": len(imgs), "fps": meta_fps,
                                      "frames_indices": indices}]}
        inputs = self._proc(text=[text], return_tensors="pt", **kw).to(self._model.device)
        ids = inputs["input_ids"]
        self.last_stats = {
            "n_frames_in": len(frames),
            "n_frames": n_shown,
            "input_tokens": int(ids.shape[1]),
            "visual_tokens": int((ids == self._video_pad).sum()),
            "frame_wh": list(imgs[0].size) if imgs else None,
            "short_side": short_side,
            "crop": crop or "full",
            "explicit_timestamps": timestamps is not None,
            "padded_single_frame": n_shown == 1,
        }
        if imgs:
            # report the cache's sampling rate, not the internal marker rate
            self.last_stats["fps"] = round(fps, 3)
        return inputs

    def generate(self, frames: Sequence, prompt: str, choices: Sequence[str] | None = None,
                 max_new_tokens: int = 64, short_side: int | None = None,
                 crop: str | None = None, timestamps: Sequence[float] | None = None,
                 **kw) -> str:
        """With `choices` (e.g. "ABCD"), return the best-scoring letter.
        Without, greedy free-form generation.

        `short_side`, `crop` and `timestamps` are per-call overrides used by the
        agent observer and answer step; without them the behaviour is the
        uniform baseline's (fixed short side, full frame, fps from cache names).
        """
        import torch

        if self._model is None:
            self._load()
        inputs = self._inputs(frames, prompt, short_side=short_side, crop=crop,
                              timestamps=timestamps)

        with torch.inference_mode():
            if choices:
                ids = self._letter_ids(choices)
                logits = self._model(**inputs, logits_to_keep=1).logits[0, -1].float()
                lp = torch.log_softmax(logits, dim=-1)[ids]
                if not torch.isfinite(lp).all():
                    # fp16 overflow (bf16-trained weights on a T4): argmax over NaN
                    # would silently answer "A", so return no answer instead
                    self.last_stats["error"] = "nonfinite"
                    return None
                self.last_stats["choice_logprobs"] = {c: round(float(v), 4) for c, v in zip(choices, lp)}
                return choices[int(lp.argmax())]

            out = self._model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens)
            new = out[0, inputs["input_ids"].shape[1]:]
            self.last_stats["output_tokens"] = int(new.shape[0])
            return self._proc.tokenizer.decode(new, skip_special_tokens=True)


class GeminiBackend:
    """Gemini through the google-genai SDK: a closed-model reference point.

    It cannot be fine-tuned or opened up for the faithfulness study, so it is a
    ceiling to compare against, not a backbone candidate. To keep the comparison
    fair it gets the same capped, resized frames as HFBackend (`load_frames`),
    sent as JPEG images, each preceded by its timestamp (as Qwen3-VL's
    `<t seconds>` markers do), then the unchanged prompt.

    The API exposes no letter logits, so MCQ answers are constrained instead:
    an enum response schema (`text/x.enum`) means the reply can only be one of
    the option letters -- guided decoding, never hand-parsing. temperature 0
    and a fixed seed (rule 9). Token counts come from the API's own usage
    metadata (rule 6); `visual_tokens` is the IMAGE share of the prompt.

    Transient errors (429 rate limits, 5xx) are retried with backoff; anything
    left is recorded in `last_stats["error"]` and returns None, scored wrong.
    """

    def __init__(self, model: str, max_frames: int = 64, fps: float = 2.0,
                 short_side: int | None = None, seed: int = 0, thinking_budget: int | None = None,
                 api_key: str | None = None, client=None, retries: int = 6) -> None:
        self.name = model
        self.model = model
        self.max_frames = max_frames
        self.fps = fps
        self.short_side = short_side
        self.seed = seed
        self.thinking_budget = thinking_budget   # None = model default; Pro cannot turn it off
        self.api_key = api_key
        self.retries = retries
        self._client = client                    # injected in tests
        self.last_stats: dict = {}

    def _parts(self, frames: Sequence, prompt: str) -> list:
        import io

        from google.genai import types

        used, imgs = load_frames(frames, self.max_frames, self.short_side)
        fps = frames_fps(used, self.fps)
        ts = [int(m.group(1)) / 1000 if (m := _TS_MS.search(str(f))) else i / fps
              for i, f in enumerate(used)]
        parts = []
        for t, im in zip(ts, imgs):
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=90)
            parts += [types.Part.from_text(text=f"<{t:.1f} seconds>"),
                      types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg")]
        parts.append(types.Part.from_text(text=prompt))
        self.last_stats = {"n_frames_in": len(frames), "n_frames": len(imgs),
                           "frame_wh": list(imgs[0].size) if imgs else None,
                           "fps": round(fps, 3) if imgs else None}
        return parts

    def _call(self, parts: list, config):
        import random as _r
        import time

        if self._client is None:
            from google import genai
            self._client = genai.Client(api_key=self.api_key) if self.api_key else genai.Client()
        for attempt in range(self.retries + 1):
            try:
                return self._client.models.generate_content(model=self.model, contents=parts, config=config)
            except Exception as e:                                   # noqa: BLE001
                if attempt == self.retries or getattr(e, "code", None) not in (429, 500, 502, 503, 504):
                    raise
                time.sleep(min(60, 2 ** attempt) + _r.random())

    def generate(self, frames: Sequence, prompt: str, choices: Sequence[str] | None = None,
                 max_new_tokens: int = 64, **kw) -> str | None:
        """With `choices`, the reply is constrained to one option letter.
        Without, temperature-0 free-form generation."""
        from google.genai import types

        parts = self._parts(frames, prompt)
        cfg: dict = {"temperature": 0, "seed": self.seed}
        if self.thinking_budget is not None:
            cfg["thinking_config"] = types.ThinkingConfig(thinking_budget=self.thinking_budget)
        if choices:
            cfg |= {"response_mime_type": "text/x.enum",
                    "response_schema": types.Schema(type=types.Type.STRING, enum=list(choices))}
        else:
            cfg["max_output_tokens"] = max_new_tokens
        try:
            resp = self._call(parts, types.GenerateContentConfig(**cfg))
        except Exception as e:                                       # noqa: BLE001
            self.last_stats |= {"error": f"api:{getattr(e, 'code', None) or type(e).__name__}",
                                "input_tokens": None, "visual_tokens": None}
            return None

        u = resp.usage_metadata
        image = sum(d.token_count or 0 for d in (u.prompt_tokens_details or [])
                    if "IMAGE" in str(d.modality))
        self.last_stats |= {"input_tokens": u.prompt_token_count, "visual_tokens": image,
                            "output_tokens": u.candidates_token_count,
                            "thinking_tokens": u.thoughts_token_count}
        text = (resp.text or "").strip()
        if not choices:
            return text
        if text in list(choices):            # list: "" is a substring of "ABCD"
            return text
        self.last_stats["error"] = "unparsed"   # blocked or empty reply: wrong, never "A"
        return None


# --------------------------------------------------------------------------- factory

def build_backend(cfg: dict, answer_key: dict[str, str] | None = None) -> VLMBackend:
    """One switch between mock and real, so no caller needs to know which it has.

        backend = build_backend({"mock": "oracle"}, answer_key=key)
        backend = build_backend({"hf_id": "Qwen/Qwen2.5-VL-7B-Instruct"})
        backend = build_backend({"hf_id": "gemini-2.5-flash"})   # API model, by name
    """
    if cfg.get("mock"):
        return MockBackend(
            mode=cfg["mock"],
            answer_key=answer_key,
            accuracy=cfg.get("mock_accuracy", 0.4),
            seed=cfg.get("seed", 0),
            n_options=cfg.get("n_options", 4),
        )
    if cfg["hf_id"].startswith("gemini-"):
        return GeminiBackend(
            model=cfg["hf_id"],
            max_frames=cfg.get("max_frames", 64),
            fps=cfg.get("fps", 2.0),
            short_side=cfg.get("short_side"),
            seed=cfg.get("seed", 0),
            thinking_budget=cfg.get("thinking_budget"),
            api_key=cfg.get("api_key"),
        )
    return HFBackend(
        hf_id=cfg["hf_id"],
        dtype=cfg.get("dtype", "float16"),
        max_frames=cfg.get("max_frames", 64),
        fps=cfg.get("fps", 2.0),
        short_side=cfg.get("short_side"),
        device_map=cfg.get("device_map", "auto"),
        attn_implementation=cfg.get("attn_implementation", "sdpa"),
        max_memory=cfg.get("max_memory"),
    )


# --------------------------------------------------------------------------- extraction

_LETTER = re.compile(r"\b([A-H])\b")

def extract_choice(text: str, n_options: int = 4) -> str | None:
    """Pull an option letter out of free-form model output.

    Guided decoding makes this unnecessary for the real runs -- which is the
    point of using it. Keep this for the open-ended questions, for API models
    that ignore constraints, and so `mock=malformed` has something to exercise.

    Returns None when no option is present, so a refusal scores as wrong rather
    than silently defaulting to 'A' and inflating the number.
    """
    valid = {chr(ord("A") + i) for i in range(n_options)}

    stripped = text.strip()
    if stripped[:1].upper() in valid and len(stripped) <= 2:
        return stripped[:1].upper()

    for pat in (r"answer\s*(?:is|:)\s*\(?([A-H])\)?",
                r"^\s*\(?([A-H])\)?[\.\):]"):
        m = re.search(pat, text, re.IGNORECASE | re.MULTILINE)
        if m and m.group(1).upper() in valid:
            return m.group(1).upper()

    hits = [m.group(1).upper() for m in _LETTER.finditer(text.upper())
            if m.group(1).upper() in valid]
    return hits[-1] if hits else None
