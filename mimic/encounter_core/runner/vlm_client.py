"""Vision reader for read_echo / read_cxr: an OpenAI-compatible vision endpoint.

The open models run on vLLM; the same served model reads the study for the physician
(--vlm openai). Echo clips are sent as ECHO_FRAMES stills (default 24) made with ffmpeg;
CXR DICOMs as up to four PNGs. --vlm stub gives no visual read (ECG always uses the
NeuroKit2 + ECGFounder readout in tools/imaging/ecg_hybrid.py, not this module).
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Callable, Literal

VlmResponder = Callable[[str, dict[str, Any]], str]
VlmBackend = Literal["openai", "stub"]
DEFAULT_OPENAI_VLM_MODEL = os.environ.get("QWEN38_SERVER_MODEL", "Qwen/Qwen3.8-27B")


def slug_model_id(model_id: str) -> str:
    """Filesystem-safe short name from a HuggingFace model id."""
    base = model_id.rsplit("/", 1)[-1]
    return re.sub(r"[^a-zA-Z0-9]+", "_", base).strip("_").lower()


def resolve_vlm_model_id(backend: str, model_id: str | None = None) -> str | None:
    backend = backend.lower()
    if backend == "stub":
        return None
    if model_id:
        return model_id
    if os.environ.get("ECHO_VLM_MODEL"):
        return os.environ["ECHO_VLM_MODEL"]
    return DEFAULT_OPENAI_VLM_MODEL


def build_vlm_responder(
    backend: str = "stub",
    model_id: str | None = None,
    chat_options: dict[str, Any] | None = None,
) -> tuple[VlmResponder | None, str | None, str]:
    """backend: openai | stub. Returns (responder, model_id, resolved_backend);
    responder is None for stub."""
    backend = backend.lower()
    if backend == "stub":
        return None, None, "stub"
    if backend == "openai":
        resolved_model = resolve_vlm_model_id(backend, model_id)
        return _make_openai_runner(resolved_model, chat_options=chat_options), resolved_model, "openai"
    raise ValueError(f"Unknown VLM backend: {backend!r}")


def _absorb_client_usage(sink: dict[str, int] | None, client: Any) -> None:
    """Keep the vision client's usage. The reply text alone used to drop it."""
    if sink is None:
        return
    extra = getattr(client, "token_usage", None) or {}
    for key in (
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "cached_tokens",
        "calls",
        "calls_missing_usage",
        "cache_write_tokens",
        "reasoning_tokens",
    ):
        if key in extra or key in sink:
            sink[key] = int(sink.get(key) or 0) + int(extra.get(key) or 0)


def _make_openai_runner(
    model_id: str,
    chat_options: dict[str, Any] | None = None,
) -> VlmResponder:
    from encounter_core.runner.llm_client import empty_token_usage

    usage = empty_token_usage()

    def _respond(video_path: str, meta: dict[str, Any]) -> str:
        return _run_openai_vlm(
            video_path,
            meta,
            model_id=model_id,
            chat_options=chat_options,
            usage=usage,
        )

    _respond.token_usage = usage  # type: ignore[attr-defined]
    return _respond


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return float(raw)


def _echo_prompt(meta: dict[str, Any]) -> str:
    view = meta.get("view", "unknown")
    structure = meta.get("structure")
    if not structure:
        # --echo-structure exclude: no hint about which structure is scored.
        return (
            "You are a cardiologist reviewing an echocardiogram clip.\n"
            f"View: {view}.\n"
            "Describe the findings clearly visible in this clip: chamber size and "
            "function, valves, wall motion, pericardium and great vessels as far as "
            "this view shows them. "
            "If image quality is limited or a finding is uncertain, say so and prefer "
            "absence over inventing vegetation, masses, thrombus, dissection, or effusion. "
            "Do not invent numeric measurements (such as ejection fraction) unless clearly shown."
        )
    return (
        f"You are a cardiologist reviewing an echocardiogram clip.\n"
        f"View: {view}. Focus structure: {structure}.\n"
        "Describe only findings clearly visible for that structure. "
        "If image quality is limited or a finding is uncertain, say so and prefer "
        "absence over inventing vegetation, masses, thrombus, dissection, or effusion. "
        "Do not invent numeric measurements (such as ejection fraction) unless clearly shown."
    )


def _cxr_prompt(meta: dict[str, Any]) -> str:
    views = meta.get("view_positions") or []
    view_txt = ", ".join(str(v) for v in views if v) or "unknown"
    n = meta.get("n_dicoms") or len(meta.get("dicom_paths") or []) or 1
    return (
        "You are a radiologist reviewing chest radiograph image(s).\n"
        f"Views: {view_txt}. Number of images: {n}.\n"
        "Describe only visible radiographic findings (lungs, pleura, mediastinum, "
        "heart size, bones). Do not give an ICD code. "
        "Do not copy a radiology report you have not been shown."
    )


def _vision_prompt(meta: dict[str, Any]) -> str:
    mod = (meta.get("modality") or "").lower()
    if mod == "cxr":
        return _cxr_prompt(meta)
    return _echo_prompt(meta)

def _dicom_to_png(dicom_path: str) -> str:
    """Write a windowed PNG for the vision model; cache by source path mtime."""
    import hashlib

    import numpy as np
    import pydicom
    from PIL import Image

    src = Path(dicom_path)
    key = hashlib.sha1(f"{src.resolve()}:{src.stat().st_mtime_ns}".encode()).hexdigest()[:16]
    cache_dir = Path(os.environ.get("CXR_VLM_CACHE", "/tmp/encounter_cxr_vlm"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = cache_dir / f"{key}.png"
    if out.exists():
        return str(out)

    ds = pydicom.dcmread(str(src))
    arr = ds.pixel_array.astype(np.float32)
    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
        arr = arr.max() - arr
    arr -= arr.min()
    peak = float(arr.max())
    if peak > 0:
        arr = arr / peak * 255.0
    img = Image.fromarray(arr.astype(np.uint8)).convert("L")
    img.thumbnail((1024, 1024))
    img.save(out)
    return str(out)


def _prepare_cxr_images(meta: dict[str, Any], fallback_path: str) -> list[str]:
    paths = [p for p in (meta.get("dicom_paths") or []) if p]
    if not paths and fallback_path:
        paths = [fallback_path]
    pngs: list[str] = []
    for path in paths[:4]:
        if not Path(path).exists():
            continue
        if path.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
            pngs.append(path)
        else:
            pngs.append(_dicom_to_png(path))
    return pngs


def _file_data_url(path: str, mime: str) -> str:
    import base64

    payload = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return f"data:{mime};base64,{payload}"


def _png_data_url(path: str) -> str:
    suffix = Path(path).suffix.lower().lstrip(".") or "png"
    image_mime = "jpeg" if suffix in {"jpg", "jpeg"} else suffix
    return _file_data_url(path, f"image/{image_mime}")


def _video_data_url(path: str) -> str:
    suffix = Path(path).suffix.lower().lstrip(".") or "mp4"
    mime = {"mp4": "video/mp4", "webm": "video/webm", "avi": "video/avi"}.get(
        suffix, f"video/{suffix}"
    )
    return _file_data_url(path, mime)


def _uniform_frame_indices(n_available: int, n_frames: int) -> list[int]:
    """Frame indices spread from the first frame to the last, inclusive."""
    if n_available < 1 or n_frames < 1:
        return []
    if n_available <= n_frames:
        return list(range(n_available))
    if n_frames == 1:
        return [0]
    chosen: list[int] = []
    for step in range(n_frames):
        index = round(step * (n_available - 1) / (n_frames - 1))
        if not chosen or chosen[-1] != index:
            chosen.append(index)
    return chosen


def _probe_video(src: Path) -> tuple[int | None, float | None]:
    """Frame count and duration in seconds. Either value may be missing."""
    import json
    import subprocess

    command = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=nb_frames,duration:format=duration",
        "-of", "json", str(src),
    ]
    try:
        completed = subprocess.run(command, check=True, capture_output=True, text=True, timeout=30)
        data = json.loads(completed.stdout or "{}")
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        return None, None
    stream = (data.get("streams") or [{}])[0]
    raw_count = stream.get("nb_frames")
    count = int(raw_count) if isinstance(raw_count, str) and raw_count.isdigit() else None
    raw_duration = stream.get("duration") or (data.get("format") or {}).get("duration")
    try:
        duration = float(raw_duration) if raw_duration else None
    except (TypeError, ValueError):
        duration = None
    if duration is not None and duration <= 0:
        duration = None
    return count, duration


class EchoFramesUnavailable(RuntimeError):
    """Echo stills could not be produced, so the model would see no echo at all."""


def require_echo_frame_tools() -> None:
    """Fail loudly when ffmpeg/ffprobe are missing instead of running blind."""
    import shutil

    missing = [tool for tool in ("ffmpeg", "ffprobe") if shutil.which(tool) is None]
    if missing:
        raise EchoFramesUnavailable(
            f"Cannot read echo frames: {' and '.join(missing)} not found on PATH. "
            "Echo clips are turned into still frames with ffmpeg before they reach the "
            "model, so without it the model would receive no echo image. "
            "Install it (for example: conda install -c conda-forge ffmpeg) and rerun."
        )



def preflight_echo_frames(backend: str, model_id: str | None) -> None:
    """Call before an echo run starts. Raises EchoFramesUnavailable if it would run blind."""
    backend = (backend or "").lower()
    if backend == "openai" and _echo_openai_mode() == "frames":
        # Without ffmpeg the model would fall back to native video (or fail per case)
        # and see different input from the other models. Stop before the run instead.
        require_echo_frame_tools()


def _echo_frame_count(*legacy_names: str) -> int:
    """How many stills to sample per echo clip.

    ECHO_FRAMES applies to every model; the older name QWEN_ECHO_FRAMES still works.
    Default 24.
    """
    for name in ("ECHO_FRAMES", *legacy_names):
        raw = (os.environ.get(name) or "").strip()
        if raw:
            try:
                return int(raw)
            except ValueError:
                raise ValueError(f"{name} must be an integer, got {raw!r}") from None
    return 24


def _echo_frame_size() -> int:
    """Longest side in pixels for each still (ECHO_FRAME_SIZE, default 512)."""
    raw = (os.environ.get("ECHO_FRAME_SIZE") or "").strip()
    try:
        size = int(raw) if raw else 512
    except ValueError:
        raise ValueError(f"ECHO_FRAME_SIZE must be an integer, got {raw!r}") from None
    return max(64, min(size, 2048))


def _extract_echo_frames(video_path: str, n_frames: int = 24) -> list[str]:
    """Sample stills uniformly across the whole clip.

    The old filter sampled at n/3 frames per second and then stopped, so a clip
    longer than about 3 seconds contributed only its opening. Indices now run
    from the first frame to the last. Stills are 512px by default (ECHO_FRAME_SIZE).
    """
    import hashlib
    import subprocess

    src = Path(video_path)
    if not src.exists():
        return []
    n_frames = max(2, min(n_frames, 64))
    size = _echo_frame_size()
    cache_dir = Path(os.environ.get("ECHO_VLM_CACHE", "/tmp/encounter_echo_vlm"))
    key = hashlib.sha1(
        f"{src.resolve()}:{src.stat().st_mtime_ns}:{n_frames}:{size}:uniform".encode()
    ).hexdigest()[:16]
    out_dir = cache_dir / key
    existing = sorted(out_dir.glob("frame_*.png"))
    if len(existing) >= 2:
        return [str(p) for p in existing]

    require_echo_frame_tools()
    out_dir.mkdir(parents=True, exist_ok=True)
    pattern = str(out_dir / "frame_%03d.png")
    count, duration = _probe_video(src)
    if count:
        indices = _uniform_frame_indices(count, n_frames)
        select = "+".join(f"eq(n\\,{index})" for index in indices)
        video_filter = (
            f"select='{select}',setpts=N/TB,"
            f"scale={size}:{size}:force_original_aspect_ratio=decrease"
        )
        limit: list[str] = []
    elif duration:
        video_filter = (
            f"fps={n_frames}/{duration},"
            f"scale={size}:{size}:force_original_aspect_ratio=decrease"
        )
        limit = ["-frames:v", str(n_frames)]
    else:
        video_filter = (
            f"fps={n_frames}/3,"
            f"scale={size}:{size}:force_original_aspect_ratio=decrease"
        )
        limit = ["-frames:v", str(n_frames)]
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-i", str(src),
        "-vf", video_filter,
        *limit,
        "-fps_mode", "vfr",
        pattern,
    ]
    try:
        subprocess.run(command, check=True, timeout=120)
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise EchoFramesUnavailable(
            f"Cannot read echo frames: ffmpeg failed on {src} ({exc})."
        ) from exc
    frames = [str(p) for p in sorted(out_dir.glob("frame_*.png"))]
    if not frames:
        raise EchoFramesUnavailable(
            f"Cannot read echo frames: ffmpeg produced no frames for {src}."
        )
    return frames


def _echo_openai_mode() -> str:
    """frames = local ffmpeg stills (default); video = native video_url."""
    mode = (os.environ.get("QWEN_ECHO_MODE") or "frames").strip().lower()
    if mode in {"video", "native"}:
        return "video"
    return "frames"


def _echo_video_processor_kwargs() -> dict[str, Any]:
    """vLLM mm_processor_kwargs for native video (requires --media-io-kwargs on server)."""
    fps = _env_float("QWEN_ECHO_FPS", 2.0)
    return {
        "fps": fps,
        "do_sample_frames": True,
    }


def _run_openai_vlm(
    video_path: str,
    meta: dict[str, Any],
    model_id: str,
    chat_options: dict[str, Any] | None = None,
    usage: dict[str, int] | None = None,
) -> str:
    """Send CXR/ECG images or echo video/frames to an OpenAI-compatible vision endpoint."""
    from encounter_core.runner.llm_client import ChatClient

    mod = (meta.get("modality") or "").lower()
    content: list[dict[str, Any]] = []
    extra_body: dict[str, Any] = dict((chat_options or {}).get("extra_body") or {})
    # Never attach video sampling kwargs to still-image requests (Qwen3VLProcessor crash).
    extra_body.pop("mm_processor_kwargs", None)
    echo_mode: str | None = None

    if mod == "cxr":
        images = _prepare_cxr_images(meta, video_path)
        if not images:
            return "Chest radiograph file was not available for visual review."
        content.extend(
            {"type": "image_url", "image_url": {"url": _png_data_url(p)}} for p in images
        )
    elif video_path and Path(video_path).suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
        content.append({"type": "image_url", "image_url": {"url": _png_data_url(video_path)}})
    elif video_path and Path(video_path).exists():
        echo_mode = _echo_openai_mode()
        if echo_mode == "video":
            content.append(
                {"type": "video_url", "video_url": {"url": _video_data_url(video_path)}}
            )
            extra_body["mm_processor_kwargs"] = _echo_video_processor_kwargs()
        else:
            n_frames = _echo_frame_count("QWEN_ECHO_FRAMES")
            try:
                frames = _extract_echo_frames(video_path, n_frames=n_frames)
            except EchoFramesUnavailable as exc:
                print(f"WARNING: {exc} Sending native video instead.", flush=True)
                frames = []
            if frames:
                content.extend(
                    {"type": "image_url", "image_url": {"url": _png_data_url(p)}} for p in frames
                )
            else:
                content.append(
                    {"type": "video_url", "video_url": {"url": _video_data_url(video_path)}}
                )
                extra_body["mm_processor_kwargs"] = _echo_video_processor_kwargs()
                echo_mode = "video"
    else:
        missing = video_path or "(empty path)"
        return (
            f"Echocardiogram clip was not available for visual review ({missing}). "
            "Check Dataset/media/echo paths."
        )

    content.append({"type": "text", "text": _vision_prompt(meta)})
    timeout = int(os.environ.get("VLM_TIMEOUT", "600"))
    opts = dict(chat_options or {})
    opts.pop("extra_body", None)
    opts["timeout"] = timeout
    if extra_body:
        opts["extra_body"] = extra_body
    client = ChatClient(model=model_id, **opts)

    def _call(payload: list[dict[str, Any]], body: dict[str, Any]) -> str:
        call_opts = dict(opts)
        if body:
            call_opts["extra_body"] = body
        else:
            call_opts.pop("extra_body", None)
        msg = client.chat([{"role": "user", "content": payload}], temperature=0.2)
        return (msg.content or "").strip()

    try:
        try:
            text = _call(content, extra_body)
        except Exception as exc:  # noqa: BLE001
            # Native video often fails if vLLM was started without --media-io-kwargs.
            # Fall back to local stills once, then surface the error.
            if echo_mode == "video" and video_path and Path(video_path).exists():
                n_frames = _echo_frame_count("QWEN_ECHO_FRAMES")
                frames = _extract_echo_frames(video_path, n_frames=n_frames)
                if frames:
                    print(
                        f"Echo video_url failed ({exc}); falling back to {len(frames)} stills.",
                        flush=True,
                    )
                    still_content: list[dict[str, Any]] = [
                        {"type": "image_url", "image_url": {"url": _png_data_url(p)}} for p in frames
                    ]
                    still_content.append({"type": "text", "text": _vision_prompt(meta)})
                    still_body = dict((chat_options or {}).get("extra_body") or {})
                    still_body.pop("mm_processor_kwargs", None)
                    try:
                        text = _call(still_content, still_body)
                    except Exception as still_exc:  # noqa: BLE001
                        return (
                            f"Vision model failed to read the study ({still_exc}). "
                            "Continue from history and chart data."
                        )
                else:
                    return (
                        f"Vision model failed to read the study ({exc}). "
                        "Continue from history and chart data."
                    )
            else:
                return (
                    f"Vision model failed to read the study ({exc}). "
                    "Continue from history and chart data."
                )
        if text:
            return text
        return "VLM returned empty content."
    finally:
        _absorb_client_usage(usage, client)
