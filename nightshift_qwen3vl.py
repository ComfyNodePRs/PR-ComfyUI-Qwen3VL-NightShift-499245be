from __future__ import annotations  # Must be first — prevents annotation evaluation crash when PIL is absent

import os
import gc
import time
import traceback
import json
import importlib
import hashlib
from typing import Any, Dict, List, Optional, Tuple

import torch

try:
    from PIL import Image
except Exception:
    Image = None

try:
    import numpy as np
except Exception:
    np = None

from transformers import AutoTokenizer, AutoProcessor

# Load system prompt presets from JSON in the node folder
_PRESET_NONE = "— Custom —"
_SYSPROMPT_PRESETS: Dict[str, str] = {_PRESET_NONE: ""}

try:
    _presets_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sysprompt_presets.json")
    with open(_presets_path, "r", encoding="utf-8") as _f:
        _presets_data = json.load(_f)
    for _item in _presets_data.get("presets", []):
        _name = _item.get("name", "")
        _val = _item.get("system_prompt", "")
        if isinstance(_name, str) and _name and isinstance(_val, str) and _val:
            _SYSPROMPT_PRESETS[_name] = _val
    del _presets_path, _presets_data, _f
except Exception as _e:
    print(f"[NightShift][WARN] Could not load sysprompt_presets.json: {_e}", flush=True)

_PRESET_CHOICES = list(_SYSPROMPT_PRESETS.keys())

try:
    import comfy.model_management as _comfy_mm
except Exception:
    _comfy_mm = None

try:
    import folder_paths as _folder_paths
    MODEL_ROOT = os.path.join(_folder_paths.models_dir, "llm", "Qwen-VL")
except Exception:
    raise RuntimeError("folder_paths not available — this node must run inside ComfyUI.")

# Cached at import time — no repeated try/import per run
_FLASH_ATTN_AVAILABLE: Optional[bool] = None

# ============================================================
# NightShift — Qwen3VL Chat (CUDA13 + torch 2.9.1 friendly)
# ============================================================

_MODEL_CACHE: Dict[Tuple[str, str, bool, str], Any] = {}
_PROC_CACHE: Dict[str, Any] = {}
_TOK_CACHE: Dict[str, Any] = {}

# Vision tensor keys that are safe to cast to bf16 on CUDA.
# All other tensors are moved to device without dtype change; autocast covers them during generation.
_BF16_CAST_KEYS = frozenset({
    "pixel_values",
    "image_embeds",
    "video_pixel_values",
    "pixel_values_videos",
})

# -----------------------------
# Helpers
# -----------------------------

def _print(msg: str):
    print(msg, flush=True)

def _now() -> float:
    return time.perf_counter()

def _fmt_s(x: float) -> str:
    return f"{x:.3f}s"

def _debug_enabled() -> bool:
    """Return True when NIGHTSHIFT_DEBUG=1 is set in the environment."""
    return os.environ.get("NIGHTSHIFT_DEBUG", "0") == "1"

def _print_cuda_memory_summary():
    """Print CUDA memory summary only when debug mode is enabled and CUDA is available."""
    if _debug_enabled() and torch.cuda.is_available():
        _print(torch.cuda.memory_summary())

def _torch_device(device_choice: str) -> torch.device:
    # Keep UI values exactly as before to avoid breaking saved workflows
    if (device_choice or "").lower() in ("nvidia_gpu", "cuda", "gpu"):
        return torch.device("cuda")
    return torch.device("cpu")

def _set_tf32(enable: bool):
    if not torch.cuda.is_available():
        return
    torch.backends.cuda.matmul.allow_tf32 = bool(enable)
    torch.backends.cudnn.allow_tf32 = bool(enable)

def _cuda_peak_reset():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

def _cuda_peak_mb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)

def _maybe_empty_cache():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def _safe_import_flash_attn() -> bool:
    global _FLASH_ATTN_AVAILABLE
    if _FLASH_ATTN_AVAILABLE is None:
        try:
            import flash_attn  # noqa: F401
            _FLASH_ATTN_AVAILABLE = True
        except Exception:
            _FLASH_ATTN_AVAILABLE = False
    return _FLASH_ATTN_AVAILABLE

def _get_interrupt_exception():
    """Return the ComfyUI interrupt exception class, or None if unavailable."""
    if _comfy_mm is None:
        return None
    return getattr(_comfy_mm, "InterruptProcessingException", None)

def _resolve_attention_mode(attention_mode) -> str:
    m = str(attention_mode or "Auto").strip().lower()
    if m in ("auto", "best"):
        if _safe_import_flash_attn():
            return "flash_attention_2"
        return "sdpa"
    if m in ("flash_attention_2", "flash", "fa2"):
        if _safe_import_flash_attn():
            return "flash_attention_2"
        _print("[NightShift][WARN] flash_attention_2 requested but flash_attn is unavailable. Falling back to sdpa.")
        return "sdpa"
    if m in ("sdpa", "scaled_dot_product_attention"):
        return "sdpa"
    if m in ("eager", "torch", "vanilla"):
        return "eager"
    return "sdpa"

def _list_models(model_root: str) -> List[str]:
    root = os.path.normpath(model_root)
    if not os.path.isdir(root):
        return []
    items = []
    for name in os.listdir(root):
        p = os.path.join(root, name)
        if os.path.isdir(p) and os.path.exists(os.path.join(p, "config.json")):
            items.append(name)
    items.sort(key=lambda s: s.lower())
    return items

MODEL_CHOICES = _list_models(MODEL_ROOT) or ["<no models found>"]

def _resolve_model_dir(model_root: str, model_name: str) -> str:
    if model_name == "<no models found>":
        raise FileNotFoundError(f"No models found under: {model_root}")
    p = os.path.normpath(os.path.join(model_root, model_name))
    if not os.path.isdir(p):
        raise FileNotFoundError(f"Model folder not found: {p}")
    if not os.path.exists(os.path.join(p, "config.json")):
        raise FileNotFoundError(f"config.json not found in: {p}")
    return p

def _get_processor(model_dir: str):
    if model_dir in _PROC_CACHE:
        return _PROC_CACHE[model_dir]
    proc = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
    _PROC_CACHE[model_dir] = proc
    return proc

def _get_tokenizer(model_dir: str):
    if model_dir in _TOK_CACHE:
        return _TOK_CACHE[model_dir]
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True, use_fast=True, local_files_only=True)
    _TOK_CACHE[model_dir] = tok
    return tok

def _compile_model_if_needed(model, enable: bool):
    if not enable:
        return model
    try:
        return torch.compile(model, mode="reduce-overhead", fullgraph=False)
    except Exception as e:
        _print(f"[NightShift][WARN] torch.compile failed, continuing without compile: {e}")
        return model

def _resolve_arch_model_class(model_dir: str):
    cfg_path = os.path.join(model_dir, "config.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    archs = cfg.get("architectures") or []
    if not archs:
        raise RuntimeError("config.json has no 'architectures' field; can't select generation class.")
    class_name = archs[0]
    _print(f"[NightShift][load] config.architectures[0]={class_name}")

    candidates = [
        "transformers",
        "transformers.models.qwen3_vl.modeling_qwen3_vl",
        "transformers.models.qwen2_vl.modeling_qwen2_vl",
        "transformers.models.auto.modeling_auto",
    ]
    for modname in candidates:
        try:
            mod = importlib.import_module(modname)
            if hasattr(mod, class_name):
                _print(f"[NightShift][load] resolved class from {modname}")
                return getattr(mod, class_name)
        except Exception:
            pass

    # Fallback: AutoModelForVision2Seq handles many vision-language architectures
    try:
        from transformers import AutoModelForVision2Seq
        _print(f"[NightShift][load] class '{class_name}' not found by name, falling back to AutoModelForVision2Seq")
        return AutoModelForVision2Seq
    except Exception:
        pass

    raise RuntimeError(
        f"Could not resolve model class '{class_name}' from transformers. "
        f"Model dir: {model_dir}. Tried: {candidates}"
    )

def _clear_model_caches(model_dir: str):
    """Remove model, processor, and tokenizer from all caches for model_dir."""
    for k in list(_MODEL_CACHE.keys()):
        if k[0] == model_dir:
            _MODEL_CACHE.pop(k, None)
    _PROC_CACHE.pop(model_dir, None)
    _TOK_CACHE.pop(model_dir, None)
    _maybe_empty_cache()
    gc.collect()

# --- generation progress (token-count)
class _TokenCounterStreamer:
    def __init__(self, max_new_tokens: int, label: str = "[NightShift][gen]", print_every_s: float = 2.0):
        self.max_new_tokens = max(1, int(max_new_tokens or 1))
        self.label = label
        self.print_every_s = float(print_every_s)
        self.seen = 0
        self._t0 = None
        self._t_last = None

    def put(self, value):
        self.seen += 1
        # Cancel check: every 5 tokens avoids hammering the RLock on every single token
        # while still being responsive (< 5 tokens lag at any generation speed)
        if self.seen % 5 == 0 and _comfy_mm is not None:
            _comfy_mm.throw_exception_if_processing_interrupted()

        now = time.perf_counter()
        if self._t0 is None:
            self._t0 = now
            self._t_last = now
        if now - self._t_last >= self.print_every_s:
            tok_s = self.seen / max(now - self._t0, 1e-6)
            pct = (self.seen / self.max_new_tokens) * 100.0
            bar_n = int(min(24, (pct / 100.0) * 24))
            bar = "█" * bar_n + " " * (24 - bar_n)
            _print(f"{self.label} [{bar}] {pct:5.1f}%  {self.seen}/{self.max_new_tokens} tok  {tok_s:6.2f} tok/s")
            self._t_last = now

    def end(self):
        return

def _generate_with_progress(model, model_inputs, gen_kwargs, max_new_tokens: int, label: str = "[NightShift][gen]"):
    # Streamers are incompatible with beam search — skip progress tracking when num_beams > 1
    if int(gen_kwargs.get("num_beams", 1)) > 1:
        return model.generate(**model_inputs, **gen_kwargs)
    streamer = _TokenCounterStreamer(max_new_tokens=max_new_tokens, label=label, print_every_s=2.0)
    return model.generate(**model_inputs, **gen_kwargs, streamer=streamer)

def _load_model(model_dir: str, attention_mode: str, torch_compile: bool, device: torch.device):
    attn_impl = _resolve_attention_mode(attention_mode)
    dev_key = "cuda" if device.type == "cuda" else "cpu"
    cache_key = (model_dir, attn_impl, bool(torch_compile), dev_key)

    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key], attn_impl

    flash_ok = _safe_import_flash_attn()
    _print(f"[NightShift] attn_mode={attention_mode} -> attn_implementation={attn_impl} | flash_attn_ok={flash_ok} | torch={torch.__version__}")

    load_kwargs = dict(
        trust_remote_code=True,
        local_files_only=True,
        low_cpu_mem_usage=True,
        attn_implementation=attn_impl,
    )

    if device.type == "cuda":
        load_kwargs["torch_dtype"] = torch.bfloat16
        load_kwargs["device_map"] = "cuda"
    else:
        load_kwargs["torch_dtype"] = torch.float32
        load_kwargs["device_map"] = "cpu"

    t0 = _now()
    _print(f"[NightShift][load] start from_pretrained | dir={model_dir}")
    _print(f"[NightShift][load] kwargs keys={list(load_kwargs.keys())} attn={attn_impl} device={device.type}")

    try:
        t_a = _now()
        ModelCls = _resolve_arch_model_class(model_dir)
        model = ModelCls.from_pretrained(model_dir, **load_kwargs)
        t_b = _now()
        _print(f"[NightShift][load] from_pretrained done in {_fmt_s(t_b - t_a)}")
    except Exception:
        _print("[NightShift][load][ERROR] from_pretrained crashed:")
        _print(traceback.format_exc())
        _print_cuda_memory_summary()
        raise

    model.eval()

    if torch_compile:
        model = _compile_model_if_needed(model, True)

    t1 = _now()
    # Only write to cache after model is fully ready (eval'd + optionally compiled)
    _MODEL_CACHE[cache_key] = model
    _print(f"[NightShift] model_loaded in {_fmt_s(t1 - t0)} | model={os.path.basename(model_dir)} | attn={attn_impl} | compile={torch_compile}")
    return model, attn_impl

def _build_messages(system_prompt: str, user_prompt: str) -> List[Dict[str, str]]:
    sys_txt = (system_prompt or "").strip()
    usr_txt = (user_prompt or "").strip()
    msgs = []
    if sys_txt:
        msgs.append({"role": "system", "content": sys_txt})
    msgs.append({"role": "user", "content": usr_txt})
    return msgs

def _resize_pil_longer_edge(img: Image.Image, max_longer_edge: int, label: str = "") -> Image.Image:
    """Resize image so the longer edge equals max_longer_edge, preserving aspect ratio."""
    w, h = img.size
    longer = max(w, h)
    if longer <= max_longer_edge:
        return img
    scale = max_longer_edge / longer
    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))
    resized = img.resize((new_w, new_h), Image.LANCZOS)
    _print(f"[NightShift] resize{' ' + label if label else ''}: ({w}x{h}) -> ({new_w}x{new_h}) longer_edge={max_longer_edge}")
    return resized

def _tensor_to_pil(img_tensor: torch.Tensor) -> Image.Image:
    if Image is None or np is None:
        raise RuntimeError("PIL and numpy are required for image inputs.")

    t = img_tensor.detach().cpu()
    if t.ndim != 3:
        raise ValueError(f"Expected (H,W,C) tensor, got shape {tuple(t.shape)}")

    arr = t.numpy()
    arr = np.clip(arr, 0.0, 1.0)
    arr = (arr * 255.0).round().astype(np.uint8)

    if arr.shape[2] == 4:
        rgb = arr[:, :, :3]
        a = arr[:, :, 3:4].astype(np.float32) / 255.0
        bg = np.ones_like(rgb, dtype=np.float32) * 255.0
        out = rgb.astype(np.float32) * a + bg * (1.0 - a)
        arr = out.round().astype(np.uint8)
    elif arr.shape[2] != 3:
        raise ValueError(f"Expected 3 or 4 channels, got {arr.shape[2]}")

    return Image.fromarray(arr, mode="RGB")

def _select_video_frames(video, frame_count: int) -> List[Image.Image]:
    """
    QwenVL-Mod compatible video handling.
    Samples frame indices FIRST, then converts only those frames to PIL —
    avoids converting the full video when only a small subset is needed.
    """
    if frame_count is None:
        frame_count = 0
    frame_count = int(frame_count)

    if video is None or frame_count <= 0:
        return []

    # Unwrap common containers (best-effort)
    if isinstance(video, dict):
        for key in ("images", "frames", "video", "tensor", "batch"):
            if key in video:
                video = video[key]
                break

    # Collect frame tensors (cheap — just references, no conversion yet)
    try:
        if isinstance(video, torch.Tensor):
            if video.ndim == 4:
                frame_tensors = video  # keep as tensor batch, index lazily below
                total = int(video.shape[0])
            elif video.ndim == 3:
                frame_tensors = [video]
                total = 1
            else:
                raise ValueError(f"Unsupported video tensor shape: {tuple(video.shape)}")
        elif isinstance(video, (list, tuple)):
            frame_tensors = video
            total = len(video)
        else:
            frame_tensors = list(video)
            total = len(frame_tensors)
    except TypeError:
        raise ValueError("Video input is not iterable and not a torch.Tensor.")

    if total == 0:
        return []

    # Compute sample indices BEFORE any PIL conversion
    if total <= frame_count:
        indices = list(range(total))
    elif np is not None:
        indices = np.linspace(0, total - 1, frame_count, dtype=int).tolist()
    else:
        step = max(1, total // frame_count)
        indices = list(range(0, total, step))[:frame_count]

    # Convert only the sampled frames with shape validation
    pil_frames = []
    for i in indices:
        fr = frame_tensors[i]
        if fr is None:
            _print(f"[NightShift][WARN] Video frame {i} is None; skipping.")
            continue
        if not isinstance(fr, torch.Tensor):
            raise ValueError(f"Video frame {i} is not a tensor: type={type(fr).__name__}")
        if fr.ndim == 4:
            fr = fr[0]
        if fr.ndim != 3:
            raise ValueError(f"Video frame {i} has unexpected shape {tuple(fr.shape)}, expected (H, W, C)")
        if fr.shape[2] not in (3, 4):
            raise ValueError(f"Video frame {i} has {fr.shape[2]} channels, expected 3 or 4")
        pil_frames.append(_tensor_to_pil(fr))

    _print(f"[NightShift] video_total={total} sampled={len(pil_frames)} frame_count={frame_count}")
    return pil_frames


def _decode_output(
    out_ids,
    tokenizer,
    in_len: Optional[int],
) -> Tuple[str, int, int]:
    """Safely decode generation output. Returns (text, total_tokens, new_tokens)."""
    # Unwrap list/tuple outputs from non-standard backends
    if isinstance(out_ids, (list, tuple)):
        if len(out_ids) == 0:
            return "", 0, 0
        out_ids = out_ids[0]

    if not isinstance(out_ids, torch.Tensor):
        _print(f"[NightShift][WARN] Unsupported generation output type for decode: {type(out_ids).__name__}")
        return "", 0, 0

    # Normalize tensor rank
    if out_ids.ndim == 1:
        # Single sequence without batch dim — add batch dim
        out_ids = out_ids.unsqueeze(0)
    elif out_ids.ndim > 2:
        # Unexpected high rank — warn and return empty rather than decoding garbage
        _print(f"[NightShift][WARN] Unsupported output tensor rank for decode: shape={tuple(out_ids.shape)}")
        return "", 0, 0
    # ndim == 2 is the normal path — use as-is

    if out_ids.shape[0] == 0 or out_ids.shape[-1] == 0:
        return "", 0, 0

    total_tokens = int(out_ids.shape[-1])

    try:
        if in_len is not None and out_ids.shape[-1] >= in_len:
            new_ids = out_ids[0, in_len:]
            text = tokenizer.decode(new_ids, skip_special_tokens=True)
            new_tokens = int(new_ids.shape[-1])
        else:
            text = tokenizer.decode(out_ids[0], skip_special_tokens=True)
            new_tokens = max(0, total_tokens - (in_len or 0))
    except Exception as e:
        _print(f"[NightShift][WARN] Decode failed: {e}")
        return "", total_tokens, max(0, total_tokens - (in_len or 0))

    return text, total_tokens, new_tokens


def _generate_with_stats(
    model,
    processor,
    tokenizer,
    messages: List[Dict[str, str]],
    pil_images: List[Image.Image],
    pil_video_frames: List[Image.Image],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    num_beams: int,
    repetition_penalty: float,
    seed: int,
    device: torch.device,
    tf32: bool,
) -> Tuple[str, Dict[str, Any]]:
    if seed >= 0:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    # Capture current TF32 state before modifying so it can be restored afterward
    if torch.cuda.is_available():
        prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
        prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    else:
        prev_matmul_tf32 = None
        prev_cudnn_tf32 = None

    _set_tf32(tf32)

    try:
        if pil_images or pil_video_frames:
            # Build multimodal conversation using proper image+video types.
            # Images are sent as {"type":"image","image": PIL}, video as {"type":"video","video":[PIL...]}.
            # We still pass images/videos arrays to the processor, which is the most compatible path.
            conversation = [{"role": "user", "content": []}]
            if pil_images:
                for im in pil_images:
                    conversation[0]["content"].append({"type": "image", "image": im})
            if pil_video_frames:
                # Treat these frames as one video (chronological)
                conversation[0]["content"].append({"type": "video", "video": list(pil_video_frames)})

            # Put user text last (model sees media first, then instruction)
            conversation[0]["content"].append({"type": "text", "text": messages[-1]["content"] if messages else ""})

            # If a system prompt exists, keep it as a separate message for models that support it.
            if messages and messages[0].get("role") == "system" and messages[0].get("content"):
                conversation = [{"role": "system", "content": [{"type": "text", "text": messages[0]["content"]}]}] + conversation

            # Three-step fallback for multimodal chat template:
            # 1) processor.apply_chat_template — preferred, handles vision tokens natively
            # 2) tokenizer.apply_chat_template — fallback for processors without the method
            # 3) plain-text construction — last resort; preserves all system/user text content
            prompt_text = None
            try:
                prompt_text = processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
            except Exception as e1:
                _print(f"[NightShift][WARN] processor.apply_chat_template failed: {e1}. Trying tokenizer fallback.")
                try:
                    prompt_text = tokenizer.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
                except Exception as e2:
                    _print(f"[NightShift][WARN] tokenizer.apply_chat_template also failed: {e2}. Using plain-text fallback.")
                    # Build from messages list to avoid losing system/user text content
                    parts = []
                    for m in messages:
                        role = m.get("role", "user")
                        content = m.get("content", "")
                        if content:
                            parts.append(f"{role.upper()}: {content}")
                    parts.append("ASSISTANT:")
                    prompt_text = "\n".join(parts)

            # Pass originals directly — no need to re-extract from the conversation dict
            proc_t0 = _now()
            videos = [pil_video_frames] if pil_video_frames else None
            model_inputs = processor(text=prompt_text, images=pil_images or None, videos=videos, return_tensors="pt")
            proc_t1 = _now()

        else:
            try:
                prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            except Exception:
                prompt_text = "\n".join([f"{m['role'].upper()}: {m['content']}" for m in messages]) + "\nASSISTANT:"

            proc_t0 = _now()
            model_inputs = processor(text=prompt_text, return_tensors="pt")
            proc_t1 = _now()

        # Debug grid / pixel shapes
        try:
            grid = model_inputs.get("image_grid_thw", None)
            pix = model_inputs.get("pixel_values", None)
            if isinstance(grid, torch.Tensor):
                g = grid.detach().cpu()
                if g.ndim == 2 and g.shape[-1] == 3:
                    per_item = (g[:, 1] * g[:, 2]).to(torch.int64)
                    est_tokens = int(per_item.sum().item())
                    _print(f"[NightShift] image_grid_thw={g.tolist()} | est_vision_tokens~{est_tokens}")
            if isinstance(pix, torch.Tensor):
                _print(f"[NightShift] pixel_values.shape={tuple(pix.shape)} dtype={pix.dtype}")
        except Exception as e:
            _print(f"[NightShift][WARN] vision grid debug failed: {e}")

        # Move inputs to device. Cast known vision tensors to bf16 on CUDA;
        # all other tensors move to device without dtype change (autocast covers generation).
        mov_t0 = _now()
        if device.type == "cuda":
            model_inputs = {
                k: (v.to(device=device, dtype=torch.bfloat16, non_blocking=True)
                    if isinstance(v, torch.Tensor) and v.is_floating_point() and k in _BF16_CAST_KEYS
                    else v.to(device=device, non_blocking=True) if isinstance(v, torch.Tensor)
                    else v)
                for k, v in model_inputs.items()
            }
            _print("[NightShift] moved inputs to CUDA (bf16 for vision tensors) in one pass")
        else:
            model_inputs = {
                k: v.to(device) if isinstance(v, torch.Tensor) else v
                for k, v in model_inputs.items()
            }
        mov_t1 = _now()

        _cuda_peak_reset()

        gen_kwargs = dict(
            max_new_tokens=int(max_new_tokens),
            repetition_penalty=float(repetition_penalty),
            num_beams=int(num_beams),
            use_cache=True,
        )

        # Stop tokens (eos + eot when available)
        stop_tokens = []
        if tokenizer.eos_token_id is not None:
            stop_tokens.append(tokenizer.eos_token_id)
        eot_id = getattr(tokenizer, "eot_id", None)
        if eot_id is not None:
            stop_tokens.append(eot_id)
        if stop_tokens:
            gen_kwargs["eos_token_id"] = stop_tokens

        # pad_token_id: fall back to eos_token_id if not set; omit entirely if still unavailable
        pad_id = tokenizer.pad_token_id
        if pad_id is None and stop_tokens:
            pad_id = stop_tokens[0]
        if pad_id is not None:
            gen_kwargs["pad_token_id"] = pad_id

        # Sampling rules: temperature/top_p only apply when num_beams == 1 AND do_sample=True
        if int(num_beams) == 1:
            do_sample = float(temperature) > 0.0
            gen_kwargs["do_sample"] = do_sample
            if do_sample:
                gen_kwargs["temperature"] = float(temperature)
                gen_kwargs["top_p"] = float(top_p)
        else:
            gen_kwargs["do_sample"] = False

        in_len = None
        try:
            in_ids = model_inputs.get("input_ids", None)
            if isinstance(in_ids, torch.Tensor):
                in_len = int(in_ids.shape[-1])
        except Exception:
            pass

        _print(f"[NightShift] input_text_tokens={in_len} max_new_tokens={max_new_tokens} do_sample={gen_kwargs['do_sample']}")

        # Check for cancel before starting the (potentially long) generation
        if _comfy_mm is not None:
            _comfy_mm.throw_exception_if_processing_interrupted()

        inf_t0 = _now()
        try:
            with torch.inference_mode():
                if device.type == "cuda":
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        out_ids = _generate_with_progress(model, model_inputs, gen_kwargs, int(gen_kwargs.get("max_new_tokens", 0) or 0), label="[NightShift][gen]")
                else:
                    out_ids = _generate_with_progress(model, model_inputs, gen_kwargs, int(gen_kwargs.get("max_new_tokens", 0) or 0), label="[NightShift][gen]")
        except Exception as e:
            interrupt_exc = _get_interrupt_exception()
            if interrupt_exc is not None and isinstance(e, interrupt_exc):
                _print("[NightShift] Generation cancelled by user.")
                raise
            _print("[NightShift][ERROR] Exception during generate():")
            _print(traceback.format_exc())
            _print_cuda_memory_summary()
            raise
        inf_t1 = _now()

        # Decode output safely
        dec_t0 = _now()
        text, total_tokens, new_tokens = _decode_output(out_ids, tokenizer, in_len)
        dec_t1 = _now()

        peak_mb = _cuda_peak_mb()
        dt_inf = inf_t1 - inf_t0
        tok_s = (new_tokens / dt_inf) if dt_inf > 0 and new_tokens > 0 else 0.0

        stats = {
            "processor_time_s": proc_t1 - proc_t0,
            "device_transfer_time_s": mov_t1 - mov_t0,
            "inference_time_s": dt_inf,
            "decode_time_s": dec_t1 - dec_t0,
            "input_tokens": in_len,
            "output_total_tokens": total_tokens,
            "output_new_tokens": new_tokens,
            "tok_s": tok_s,
            "peak_vram_mb": peak_mb,
            "keys": list(model_inputs.keys()),
        }
        return text.strip(), stats

    finally:
        # Restore TF32 backend state to avoid affecting other nodes in the pipeline
        if prev_matmul_tf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32

# ============================================================
# ComfyUI Node (single)
# ============================================================

class NightShift_Qwen3VL_Chat:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "max_longer_edge": ("INT", {"default": 768, "min": 0, "max": 4096, "step": 32}),
                "model_name": (MODEL_CHOICES, {"default": MODEL_CHOICES[0]}),
                "preset_system_prompt": (_PRESET_CHOICES, {"default": _PRESET_NONE}),

                "user_prompt": ("STRING", {"multiline": True, "default": ""}),
                "system_prompt": ("STRING", {"multiline": True, "default": "You are a helpful assistant."}),

                "max_length": ("INT", {"default": 256, "min": 1, "max": 4096}),
                "temperature": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 2.0, "step": 0.01}),
                "top_p": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0, "step": 0.01}),
                "num_beams": ("INT", {"default": 1, "min": 1, "max": 8}),
                "repetition_penalty": ("FLOAT", {"default": 1.2, "min": 0.5, "max": 2.0, "step": 0.01}),
                "seed": ("INT", {"default": 666, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),

                "tf32": ("BOOLEAN", {"default": True}),
                "attention": (["Auto", "flash_attention_2", "sdpa", "eager"], {"default": "Auto"}),
                "torch_compile": ("BOOLEAN", {"default": False}),
                "keep_model_loaded": ("BOOLEAN", {"default": True}),
                "video_frames": ("INT", {"default": 2, "min": 2, "max": 256}),
                "device": (["nvidia_gpu", "cpu"], {"default": "nvidia_gpu"}),
            },
            "optional": {
                "🖼️ Image 1": ("IMAGE",),
                "🖼️ Image 2": ("IMAGE",),
                "🖼️ Image 3": ("IMAGE",),
                "🖼️ Image 4": ("IMAGE",),
                "🎥 Video": ("IMAGE",),  # IMAGE batch (B,H,W,C)
            }
        }

    @classmethod
    def IS_CHANGED(cls, **kw):
        # Hash all inputs so ComfyUI skips re-execution when nothing changed
        h = hashlib.md5()
        for key in sorted(kw.keys()):
            val = kw[key]
            if isinstance(val, torch.Tensor):
                h.update(val.cpu().numpy().tobytes())
            else:
                h.update(str(val).encode())
        return h.hexdigest()

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("Response",)
    FUNCTION = "chat"
    CATEGORY = "NightShift/Qwen3VL"
    DESCRIPTION = (
        "Qwen3VL multimodal chat node. Accepts text, up to 4 images, and a video (image batch). "
        "Returns the model response as a string. "
        "Note: the 'max_length' widget controls max_new_tokens internally (name kept for saved workflow compatibility)."
    )

    def chat(self, **kw):
        # Safe getter: falls back to default if key is absent OR value is an empty string.
        # Needed because ComfyUI can pass '' for widgets missing from a saved workflow.
        def _get(key, default):
            v = kw.get(key, default)
            if v == "" or v is None:
                return default
            return v

        max_longer_edge = int(_get("max_longer_edge", 768))
        model_name = _get("model_name", MODEL_CHOICES[0])
        preset_system_prompt = _get("preset_system_prompt", _PRESET_NONE)


        user_prompt = kw.get("user_prompt", "")
        system_prompt_widget = _get("system_prompt", "You are a helpful assistant.")
        if preset_system_prompt != _PRESET_NONE:
            system_prompt = _SYSPROMPT_PRESETS.get(preset_system_prompt, system_prompt_widget)
            _print(f"[NightShift] using preset system prompt: {preset_system_prompt}")
        else:
            system_prompt = system_prompt_widget

        # Widget is named "max_length" for saved workflow compatibility,
        # but is intentionally used as max_new_tokens internally.
        # Clamped defensively to guard against malformed values from saved workflows or API calls.
        max_new_tokens = max(1, min(4096, int(_get("max_length", 256))))
        temperature = float(_get("temperature", 0.7))
        top_p = float(_get("top_p", 0.9))
        num_beams = int(_get("num_beams", 1))
        repetition_penalty = float(_get("repetition_penalty", 1.2))
        seed = int(_get("seed", 666))
        enable_tf32 = bool(_get("tf32", True))
        attention_mode = str(_get("attention", "Auto"))
        torch_compile = bool(_get("torch_compile", False))
        keep_model_loaded = bool(_get("keep_model_loaded", True))
        video_frames = int(_get("video_frames", 0))
        device = str(_get("device", "nvidia_gpu"))

        _print("[NightShift] ===== chat run start =====")
        _print(f"[NightShift] model={model_name} seed={seed} tf32={enable_tf32} attn_mode={attention_mode} compile={torch_compile}")

        d = _torch_device(device)
        model_dir = _resolve_model_dir(MODEL_ROOT, model_name)

        # --- Validate and convert image/video inputs BEFORE loading processor/tokenizer/model ---
        # Bad inputs fail fast here, before any expensive model work.
        pil_images: List[Image.Image] = []
        pil_video_frames: List[Image.Image] = []

        for k in ("🖼️ Image 1", "🖼️ Image 2", "🖼️ Image 3", "🖼️ Image 4"):
            img = kw.get(k, None)
            if img is None:
                continue
            if isinstance(img, torch.Tensor) and img.ndim == 4:
                if img.shape[0] > 1:
                    _print(f"[NightShift][WARN] Image input {k} received batch size {img.shape[0]}; using first image only.")
                pil_images.append(_tensor_to_pil(img[0]))
            elif isinstance(img, torch.Tensor) and img.ndim == 3:
                pil_images.append(_tensor_to_pil(img))
            else:
                raise ValueError(
                    f"Invalid IMAGE input for {k}: type={type(img).__name__}"
                    + (f", ndim={img.ndim}, shape={tuple(img.shape)}" if isinstance(img, torch.Tensor) else "")
                )

        video = kw.get("🎥 Video", None)
        if video is not None:
            # QwenVL-Mod compatible: accept iterable/tensor and sample uniformly.
            pil_video_frames = _select_video_frames(video, int(video_frames))

        # --- Load processor, tokenizer, and model after input validation succeeds ---
        proc = _get_processor(model_dir)
        tok = _get_tokenizer(model_dir)

        # Initialize model to None before load so the finally block can guard on it safely.
        # model_loaded tracks whether _load_model() fully completed so that keep_model_loaded=False
        # cleanup only runs when load succeeded (not on a partial/failed load).
        model = None
        model_loaded = False
        try:
            model, attn_impl = _load_model(model_dir, attention_mode, torch_compile, d)
            model_loaded = True

            if max_longer_edge > 0:
                pil_images = [_resize_pil_longer_edge(img, max_longer_edge, label=f"img{i+1}") for i, img in enumerate(pil_images)]
                pil_video_frames = [_resize_pil_longer_edge(fr, max_longer_edge, label=f"frame{i+1}") for i, fr in enumerate(pil_video_frames)]

            _print(f"[NightShift] images={len(pil_images)} video_frames={len(pil_video_frames)} attn_impl={attn_impl}")

            messages = _build_messages(system_prompt, user_prompt)

            t0 = _now()
            text, stats = _generate_with_stats(
                model=model,
                processor=proc,
                tokenizer=tok,
                messages=messages,
                pil_images=pil_images,
                pil_video_frames=pil_video_frames,
                max_new_tokens=max_new_tokens,
                temperature=float(temperature),
                top_p=float(top_p),
                num_beams=int(num_beams),
                repetition_penalty=float(repetition_penalty),
                seed=int(seed),
                device=d,
                tf32=bool(enable_tf32),
            )
            t1 = _now()

            _print(
                "[NightShift] ⏱️ stats | "
                f"proc={_fmt_s(stats['processor_time_s'])} "
                f"move={_fmt_s(stats['device_transfer_time_s'])} "
                f"infer={_fmt_s(stats['inference_time_s'])} "
                f"decode={_fmt_s(stats['decode_time_s'])} "
                f"total={_fmt_s(t1 - t0)} | "
                f"in_tokens={stats['input_tokens']} "
                f"new_tokens={stats['output_new_tokens']} tok/s={stats['tok_s']:.2f} "
                f"peak_vram={stats['peak_vram_mb']:.0f}MB "
                f"keys={stats['keys']}"
            )

            return (text,)

        finally:
            # Cleanup runs even on generation failure; guarded by model_loaded so we never
            # clear caches for a model that never finished loading.
            if not keep_model_loaded and model_loaded:
                _print("[NightShift] keep_model_loaded=False -> clearing model/proc/tok caches")
                if model is not None:
                    del model
                _clear_model_caches(model_dir)

NODE_CLASS_MAPPINGS = {
    "ComfyUI-Qwen3VL-NightShift": NightShift_Qwen3VL_Chat,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ComfyUI-Qwen3VL-NightShift": "Qwen3VL 🖤 NightShift",
}
