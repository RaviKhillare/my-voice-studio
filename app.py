"""Personal Voice Cloning Studio for Marathi, Hindi, and English.

Designed for Google Colab with Google Drive integration using AI4Bharat's
IndicF5 zero-shot TTS model and OpenAI's Whisper for automatic reference
audio transcription.
"""

from contextlib import contextmanager
from datetime import datetime
import inspect
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Optional, Tuple

# Disable TensorFlow/Flax backends in transformers before importing it so Colab's
# TensorFlow/ml_dtypes packages (built for NumPy 2.x) are not loaded alongside NumPy 1.x.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("USE_TORCH", "1")

import gradio as gr
import numpy as np
import soundfile as sf
import torch
from transformers import AutoModel, modeling_utils
import whisper

# ---------------------------------------------------------------------------
# Configuration & Google Drive Paths
# ---------------------------------------------------------------------------
REF_VOICES_DIR = "/content/drive/MyDrive/Voice_Cloning_Studio/Reference_Voices"
OUTPUT_AUDIO_DIR = "/content/drive/MyDrive/Voice_Cloning_Studio/Generated_Audio"

INDICF5_MODEL_ID = "ai4bharat/IndicF5"
WHISPER_MODEL_SIZE = "base"
OUTPUT_SAMPLE_RATE = 24000
SESSION_START_TIME = time.time()
COLAB_SESSION_WARN_HOURS = 3.5
DRIVE_LOW_SPACE_GB = 0.5
HF_CHECK_INTERVAL_SECONDS = 300.0
_HF_STATUS_CACHE: dict = {
    "last_checked": 0.0,
    "status_line": "⏳ Hugging Face check pending...",
    "alerts": [],
}
SUPPORTED_AUDIO_EXTENSIONS = (
    ".wav",
    ".mp3",
    ".m4a",
    ".ogg",
    ".flac",
    ".aac",
    ".opus",
    ".webm",
)
SUPPORTED_LANGUAGES = ["Marathi", "Hindi", "English"]
SPEED_MODES: Dict[str, int] = {
    "Fast (16 steps — ~2x faster)": 16,
    "Balanced (24 steps — Recommended)": 24,
    "High Quality (32 steps)": 32,
}
DEFAULT_SPEED_MODE = "Balanced (24 steps — Recommended)"
_TRANSCRIPT_CACHE: Dict[Tuple[str, float], str] = {}
_WAV_CACHE_DIR = os.path.join(tempfile.gettempdir(), "voice_studio_wav_cache")

STUDIO_CSS = """
.gradio-container {
    color-scheme: light !important;
    background-color: #ffffff !important;
    color: #000000 !important;
    --body-background-fill: #ffffff;
    --background-fill-primary: #ffffff;
    --background-fill-secondary: #f8fafc;
    --block-background-fill: #ffffff;
    --input-background-fill: #ffffff;
    --body-text-color: #000000;
    --body-text-color-subdued: #111827;
    --block-label-text-color: #000000;
    --block-title-text-color: #000000;
    --block-info-text-color: #111827;
    --input-placeholder-color: #4b5563;
}
.gradio-container h1,
.gradio-container h2,
.gradio-container h3,
.gradio-container p,
.gradio-container label,
.gradio-container span,
.gradio-container .prose,
.gradio-container input,
.gradio-container textarea,
.gradio-container select,
.gradio-container button.secondary,
.gradio-container a.secondary,
.header-actions a,
.header-actions button {
    color: #000000 !important;
}
.gradio-container button.primary {
    color: #ffffff !important;
}
.header-row {
    align-items: center !important;
}
.header-actions {
    display: flex !important;
    justify-content: flex-end !important;
    align-items: center !important;
}
.header-actions > div {
    justify-content: flex-end !important;
    gap: 8px !important;
}
"""


def ensure_directories() -> None:
    """Create the Google Drive reference and output directories if missing."""
    os.makedirs(REF_VOICES_DIR, exist_ok=True)
    os.makedirs(OUTPUT_AUDIO_DIR, exist_ok=True)


def get_available_voices() -> List[str]:
    """Return a sorted list of supported audio filenames in REF_VOICES_DIR."""
    ensure_directories()
    files = [
        filename
        for filename in os.listdir(REF_VOICES_DIR)
        if os.path.isfile(os.path.join(REF_VOICES_DIR, filename))
        and filename.lower().endswith(SUPPORTED_AUDIO_EXTENSIONS)
    ]
    return sorted(files, key=str.lower)


def refresh_voices() -> Tuple[dict, str]:
    """Refresh the reference voice dropdown choices from Google Drive."""
    voices = get_available_voices()
    if voices:
        status = f"Found {len(voices)} reference voice(s) in {REF_VOICES_DIR}."
    else:
        status = (
            f"No audio files found in {REF_VOICES_DIR}. "
            "Upload or record a reference voice below, or add files to Drive and click Refresh Voices."
        )
    return gr.update(choices=voices, value=voices[0] if voices else None), status


def convert_audio_to_wav(src_path: str, dst_path: str) -> None:
    """Convert any supported audio file into a mono 24kHz WAV file via ffmpeg."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-i",
            src_path,
            "-ac",
            "1",
            "-ar",
            str(OUTPUT_SAMPLE_RATE),
            dst_path,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.returncode == 0 and os.path.isfile(dst_path):
            return

    if src_path.lower().endswith(".wav"):
        shutil.copy2(src_path, dst_path)
        return

    data, sample_rate = sf.read(src_path, dtype="float32")
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    sf.write(dst_path, data, samplerate=sample_rate)


def sanitize_voice_filename(raw_name: Optional[str]) -> str:
    """Return a safe .wav filename for a newly saved reference voice."""
    cleaned = re.sub(r"[^A-Za-z0-9_\-]+", "_", (raw_name or "").strip()).strip("_")
    if not cleaned:
        cleaned = f"voice_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    if not cleaned.lower().endswith(".wav"):
        cleaned = f"{cleaned}.wav"
    return cleaned


@contextmanager
def _no_empty_weights(*_args, **_kwargs):
    """No-op replacement for init_empty_weights so IndicF5 vocoder avoids meta tensors."""
    yield


def _warmup_indicf5(indicf5_model: AutoModel, device: str) -> None:
    """Run a tiny warmup inference on CUDA so torch.compile finishes before first UI click."""
    if device != "cuda":
        return
    print("Warming up CUDA kernels & torch.compile...")
    tmp_wav = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_wav = tmp.name
        t = np.linspace(0.0, 0.6, int(OUTPUT_SAMPLE_RATE * 0.6), dtype=np.float32)
        sine = (0.05 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
        sf.write(tmp_wav, sine, samplerate=OUTPUT_SAMPLE_RATE)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
            _ = indicf5_model(
                "Hello.",
                ref_audio_path=tmp_wav,
                ref_text="Hello.",
            )
        torch.cuda.synchronize()
        print("Warmup complete — first generation will be fast!")
    except Exception as exc:
        print(f"Warmup skipped ({exc})")
    finally:
        if tmp_wav and os.path.isfile(tmp_wav):
            os.remove(tmp_wav)


def load_models() -> Tuple[AutoModel, whisper.Whisper, str]:
    """Load IndicF5 and Whisper models onto CUDA if available, else CPU."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading models on device: {device}")

    if device == "cuda":
        torch.backends.cudnn.benchmark = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")

    print(f"Loading {INDICF5_MODEL_ID}...")
    # Prevent transformers/accelerate from instantiating IndicF5's Vocos vocoder on the
    # meta device during __init__ (which breaks vocoder.eval().to(device)).
    orig_tf_init = getattr(modeling_utils, "init_empty_weights", None)
    if orig_tf_init is not None:
        modeling_utils.init_empty_weights = _no_empty_weights

    accel_mod = None
    orig_accel_init = None
    try:
        import accelerate  # type: ignore

        accel_mod = accelerate
        orig_accel_init = getattr(accelerate, "init_empty_weights", None)
        if orig_accel_init is not None:
            accelerate.init_empty_weights = _no_empty_weights
    except ImportError:
        pass

    try:
        indicf5_model = AutoModel.from_pretrained(
            INDICF5_MODEL_ID,
            trust_remote_code=True,
            low_cpu_mem_usage=False,
        ).to(device)
    finally:
        if orig_tf_init is not None:
            modeling_utils.init_empty_weights = orig_tf_init
        if accel_mod is not None and orig_accel_init is not None:
            accel_mod.init_empty_weights = orig_accel_init

    if hasattr(indicf5_model, "eval"):
        indicf5_model.eval()

    _warmup_indicf5(indicf5_model, device)

    print(f"Loading Whisper '{WHISPER_MODEL_SIZE}' model...")
    whisper_model = whisper.load_model(WHISPER_MODEL_SIZE, device=device)

    print("All models loaded successfully.")
    return indicf5_model, whisper_model, device


def get_prepared_ref_wav(ref_audio_path: str) -> str:
    """Return a cached mono 24kHz WAV path for non-WAV reference audio files."""
    if ref_audio_path.lower().endswith(".wav"):
        return ref_audio_path

    os.makedirs(_WAV_CACHE_DIR, exist_ok=True)
    mtime_tag = int(os.path.getmtime(ref_audio_path))
    base_name = os.path.splitext(os.path.basename(ref_audio_path))[0]
    safe_base = re.sub(r"[^A-Za-z0-9_\-]+", "_", base_name)
    cached_wav = os.path.join(_WAV_CACHE_DIR, f"{safe_base}_{mtime_tag}.wav")
    if not os.path.isfile(cached_wav):
        convert_audio_to_wav(ref_audio_path, cached_wav)
    return cached_wav


def transcribe_audio(
    audio_path: str,
    whisper_model: whisper.Whisper,
    device: str,
) -> Tuple[str, bool]:
    """Transcribe reference audio with OpenAI Whisper, returning (text, from_cache)."""
    mtime = os.path.getmtime(audio_path)
    cache_key = (audio_path, mtime)
    if cache_key in _TRANSCRIPT_CACHE:
        return _TRANSCRIPT_CACHE[cache_key], True

    result = whisper_model.transcribe(audio_path, fp16=(device == "cuda"))
    transcript = result.get("text", "").strip()
    if transcript:
        _TRANSCRIPT_CACHE[cache_key] = transcript
    return transcript, False


def run_indicf5_inference(
    indicf5_model: AutoModel,
    target_text: str,
    ref_audio_path: str,
    ref_text: str,
    device: str,
    nfe_step: int,
) -> object:
    """Run IndicF5 with FP16 autocast on CUDA and configurable ODE steps (nfe_step)."""
    forward_params = inspect.signature(indicf5_model.forward).parameters
    extra_kwargs = {"nfe_step": nfe_step} if "nfe_step" in forward_params else {}

    # If IndicF5's wrapper forward() does not accept nfe_step directly, inject it
    # cleanly into its infer_process call for this invocation only.
    model_mod = sys.modules.get(indicf5_model.__class__.__module__)
    orig_infer_process = (
        getattr(model_mod, "infer_process", None) if model_mod and not extra_kwargs else None
    )

    if orig_infer_process is not None:
        def _patched_infer_process(*args, **kwargs):
            kwargs["nfe_step"] = nfe_step
            return orig_infer_process(*args, **kwargs)

        setattr(model_mod, "infer_process", _patched_infer_process)

    try:
        with torch.inference_mode():
            if device == "cuda":
                try:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        return indicf5_model(
                            target_text,
                            ref_audio_path=ref_audio_path,
                            ref_text=ref_text,
                            **extra_kwargs,
                        )
                except RuntimeError as exc:
                    # Fallback to FP32 if a model/CUDA op refuses float16 autocast.
                    if "half" in str(exc).lower() or "dtype" in str(exc).lower():
                        return indicf5_model(
                            target_text,
                            ref_audio_path=ref_audio_path,
                            ref_text=ref_text,
                            **extra_kwargs,
                        )
                    raise
            return indicf5_model(
                target_text,
                ref_audio_path=ref_audio_path,
                ref_text=ref_text,
                **extra_kwargs,
            )
    finally:
        if orig_infer_process is not None and model_mod is not None:
            setattr(model_mod, "infer_process", orig_infer_process)


def convert_to_float32(audio: object) -> np.ndarray:
    """Convert model output audio (including int16 or Tensor) to float32."""
    if isinstance(audio, torch.Tensor):
        audio = audio.detach().cpu().numpy()

    audio_array = np.asarray(audio)
    if audio_array.dtype == np.int16:
        audio_array = audio_array.astype(np.float32) / 32768.0
    elif audio_array.dtype != np.float32:
        audio_array = audio_array.astype(np.float32)

    return np.clip(audio_array, -1.0, 1.0)


def format_duration_hm(seconds: float) -> str:
    """Format elapsed seconds as hours and minutes (e.g. '1h 25m')."""
    total_minutes = max(0, int(seconds // 60))
    hours, minutes = divmod(total_minutes, 60)
    if hours > 0:
        return f"{hours}h {minutes}m"
    return f"{minutes}m"


def check_gpu_and_session_status(device: str) -> Tuple[str, List[str]]:
    """Inspect CUDA GPU availability, VRAM, and Colab session uptime."""
    alerts: List[str] = []
    uptime_seconds = time.time() - SESSION_START_TIME
    uptime_str = format_duration_hm(uptime_seconds)

    if device == "cuda" and torch.cuda.is_available():
        try:
            gpu_name = torch.cuda.get_device_name(0)
            free_bytes, total_bytes = torch.cuda.mem_get_info(0)
            free_gb = free_bytes / (1024**3)
            total_gb = total_bytes / (1024**3)
            status_line = (
                f"🟢 **GPU Active:** {gpu_name} ({free_gb:.1f} / {total_gb:.1f} GB VRAM free) "
                f"| **Session Uptime:** {uptime_str} *(Colab Free T4: ~90m idle / ~4–12h max)*"
            )
            if free_gb < 1.5:
                alerts.append(
                    f"⚠️ Low GPU VRAM ({free_gb:.2f} GB free). Long text generation may fail with CUDA Out-Of-Memory."
                )
        except Exception as exc:
            status_line = (
                f"🟡 **GPU Warning:** CUDA error ({exc}) | **Session Uptime:** {uptime_str}"
            )
            alerts.append(
                f"🚨 GPU Error: CUDA reported '{exc}'. Your Colab GPU session may have disconnected or hit a limit."
            )
    else:
        status_line = (
            f"🔴 **GPU Inactive (CPU Mode)** | **Session Uptime:** {uptime_str}"
        )
        alerts.append(
            "🚨 Google Colab T4 GPU is not active (running on CPU). "
            "Check Runtime → Change runtime type → T4 GPU, or your Colab Free GPU quota may be temporarily exhausted."
        )

    if uptime_seconds >= COLAB_SESSION_WARN_HOURS * 3600:
        alerts.append(
            f"⚠️ Session Uptime is {uptime_str}. Google Colab Free T4 GPU sessions typically disconnect after ~4–12h "
            "or ~90m idle — ensure your outputs are saved in Google Drive."
        )

    return status_line, alerts


def check_drive_status() -> Tuple[str, List[str]]:
    """Inspect Google Drive mount and available storage space."""
    alerts: List[str] = []
    on_colab = os.path.isdir("/content")
    drive_root = "/content/drive/MyDrive"

    if on_colab and not os.path.isdir(drive_root):
        alerts.append(
            "🚨 Google Drive is disconnected or not mounted at /content/drive/MyDrive. Re-run the Colab launcher."
        )
        return "🔴 **Google Drive:** Not mounted", alerts

    try:
        ensure_directories()
        usage = shutil.disk_usage(OUTPUT_AUDIO_DIR)
        free_gb = usage.free / (1024**3)
        total_gb = usage.total / (1024**3)
        status_line = f"🟢 **Google Drive Storage:** {free_gb:.2f} GB free of {total_gb:.1f} GB"
        if free_gb < DRIVE_LOW_SPACE_GB:
            alerts.append(
                f"⚠️ Google Drive storage is very low ({free_gb:.2f} GB free). Free up space to avoid save failures."
            )
        return status_line, alerts
    except Exception as exc:
        alerts.append(f"🚨 Google Drive Error: Unable to access {OUTPUT_AUDIO_DIR} ({exc}).")
        return f"🔴 **Google Drive:** Error ({exc})", alerts


def check_huggingface_model_status(
    indicf5_model: AutoModel,
    force_refresh: bool = False,
) -> Tuple[str, List[str]]:
    """Check Hugging Face Hub accessibility, gated status, and model updates."""
    now = time.time()
    if (
        not force_refresh
        and (now - _HF_STATUS_CACHE["last_checked"]) < HF_CHECK_INTERVAL_SECONDS
    ):
        return _HF_STATUS_CACHE["status_line"], list(_HF_STATUS_CACHE["alerts"])

    alerts: List[str] = []
    local_sha = getattr(getattr(indicf5_model, "config", None), "_commit_hash", None)

    try:
        from huggingface_hub import HfApi
        from huggingface_hub.errors import HfHubHTTPError

        api = HfApi()
        info = api.model_info(INDICF5_MODEL_ID, timeout=5)
        remote_sha = getattr(info, "sha", None)
        is_disabled = bool(getattr(info, "disabled", False))
        last_modified = getattr(info, "last_modified", None) or getattr(
            info, "lastModified", None
        )
        modified_str = (
            last_modified.strftime("%Y-%m-%d")
            if hasattr(last_modified, "strftime")
            else ""
        )

        if is_disabled:
            status_line = f"🔴 **Hugging Face Model:** `{INDICF5_MODEL_ID}` is currently disabled"
            alerts.append(
                f"🚨 Hugging Face Alert: `{INDICF5_MODEL_ID}` is marked disabled on Hugging Face."
            )
        elif remote_sha and local_sha and remote_sha != local_sha:
            status_line = (
                f"🟡 **Hugging Face Model:** Update available for `{INDICF5_MODEL_ID}` "
                f"({modified_str or remote_sha[:7]})"
            )
            alerts.append(
                f"🆕 Model Update Available: `{INDICF5_MODEL_ID}` was updated on Hugging Face "
                f"(remote `{remote_sha[:7]}` vs loaded `{local_sha[:7]}`). Restart Colab to pull the latest version."
            )
        else:
            date_suffix = f" (updated {modified_str})" if modified_str else ""
            status_line = f"🟢 **Hugging Face Model:** `{INDICF5_MODEL_ID}` online & up to date{date_suffix}"
    except Exception as exc:
        err_text = str(exc)
        status_code = getattr(getattr(exc, "response", None), "status_code", None)
        if status_code in (401, 403) or "401" in err_text or "403" in err_text:
            status_line = f"🔴 **Hugging Face Model:** Access denied / token invalid ({status_code or '401/403'})"
            alerts.append(
                f"🚨 Hugging Face Access Error: Token expired or gated access revoked for `{INDICF5_MODEL_ID}`. "
                "Verify your HF_TOKEN and license acceptance at huggingface.co/ai4bharat/IndicF5."
            )
        elif status_code in (404, 410) or "404" in err_text:
            status_line = f"🔴 **Hugging Face Model:** Repository unavailable ({status_code or '404'})"
            alerts.append(
                f"🚨 Hugging Face Error: `{INDICF5_MODEL_ID}` was not found or was removed/made private."
            )
        else:
            status_line = (
                f"🟡 **Hugging Face Model:** Hub check unreachable (using loaded local weights)"
            )
            alerts.append(
                f"⚠️ Hugging Face Hub Check Warning: Could not verify updates ({err_text}). "
                "Your already-loaded model will keep working."
            )

    _HF_STATUS_CACHE["last_checked"] = now
    _HF_STATUS_CACHE["status_line"] = status_line
    _HF_STATUS_CACHE["alerts"] = list(alerts)
    return status_line, alerts


def build_system_health_report(
    indicf5_model: AutoModel,
    device: str,
    force_hf_refresh: bool = False,
    runtime_alert: Optional[str] = None,
) -> Tuple[str, str]:
    """Assemble live status Markdown and active notifications text."""
    gpu_line, gpu_alerts = check_gpu_and_session_status(device)
    drive_line, drive_alerts = check_drive_status()
    hf_line, hf_alerts = check_huggingface_model_status(
        indicf5_model, force_refresh=force_hf_refresh
    )

    all_alerts = gpu_alerts + drive_alerts + hf_alerts
    if runtime_alert:
        all_alerts.insert(0, runtime_alert)

    status_md = f"{gpu_line}  \n{drive_line}  \n{hf_line}"
    if all_alerts:
        notifications_text = "\n".join(all_alerts)
    else:
        notifications_text = (
            "✅ No active warnings. Colab GPU, Google Drive, and Hugging Face models are healthy."
        )
    return status_md, notifications_text


def create_voice_studio_app(
    indicf5_model: AutoModel,
    whisper_model: whisper.Whisper,
    device: str,
) -> gr.Blocks:
    """Build and configure the Gradio Blocks web interface."""

    def save_reference_voice(
        uploaded_audio_path: Optional[str],
        custom_name: str,
    ) -> Tuple[dict, Optional[str], str, str]:
        """Save an uploaded or recorded audio clip to REF_VOICES_DIR as WAV."""
        ensure_directories()

        if not uploaded_audio_path or not os.path.isfile(uploaded_audio_path):
            voices = get_available_voices()
            return (
                gr.update(choices=voices, value=voices[0] if voices else None),
                uploaded_audio_path,
                custom_name,
                "Error: Please upload or record a reference audio clip first.",
            )

        target_filename = sanitize_voice_filename(custom_name)
        target_path = os.path.join(REF_VOICES_DIR, target_filename)
        if os.path.exists(target_path):
            stem = target_filename[:-4]
            target_filename = f"{stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.wav"
            target_path = os.path.join(REF_VOICES_DIR, target_filename)

        try:
            convert_audio_to_wav(uploaded_audio_path, target_path)
        except Exception as exc:
            voices = get_available_voices()
            return (
                gr.update(choices=voices, value=voices[0] if voices else None),
                uploaded_audio_path,
                custom_name,
                f"Error saving reference voice: {exc}",
            )

        voices = get_available_voices()
        return (
            gr.update(choices=voices, value=target_filename),
            None,
            "",
            f"Reference voice added and saved to Google Drive: {target_path}",
        )

    def estimate_generation_seconds(
        target_text: str,
        ref_transcript: str,
        speed_mode: str = DEFAULT_SPEED_MODE,
    ) -> Tuple[int, int]:
        """Estimate voice generation time range in seconds based on device, speed mode, and text length."""
        char_count = len((target_text or "").strip())
        needs_whisper = not (ref_transcript or "").strip()
        nfe_step = SPEED_MODES.get(speed_mode, 24)
        step_scale = nfe_step / 32.0

        if device == "cuda":
            base_min = 3 + int(char_count * 0.04)
            base_max = 8 + int(char_count * 0.10)
            min_sec = max(2, int(base_min * step_scale)) + (2 if needs_whisper else 0)
            max_sec = max(4, int(base_max * step_scale)) + (4 if needs_whisper else 0)
        else:
            base_min = 25 + int(char_count * 0.4)
            base_max = 60 + int(char_count * 0.9)
            min_sec = max(10, int(base_min * step_scale)) + (8 if needs_whisper else 0)
            max_sec = max(20, int(base_max * step_scale)) + (18 if needs_whisper else 0)
        return min_sec, max_sec

    def format_time_estimate(
        target_text: str,
        ref_transcript: str,
        speed_mode: str = DEFAULT_SPEED_MODE,
    ) -> str:
        """Render a concise estimated generation time string for the UI."""
        min_sec, max_sec = estimate_generation_seconds(
            target_text, ref_transcript, speed_mode
        )
        device_label = "T4 GPU FP16" if device == "cuda" else "CPU"
        whisper_note = " (first run includes Whisper auto-transcription; cached afterwards)" if not (ref_transcript or "").strip() else ""
        return f"⏱️ **Estimated Generation Time ({device_label}):** ~{min_sec}–{max_sec} sec{whisper_note}"

    def refresh_system_status(force_hf_refresh: bool = False) -> Tuple[str, str]:
        """Refresh GPU/session, Google Drive, and Hugging Face model notifications."""
        return build_system_health_report(
            indicf5_model,
            device,
            force_hf_refresh=force_hf_refresh,
        )

    def manual_refresh_status() -> Tuple[str, str]:
        """Force-refresh all system checks and surface a toast warning if needed."""
        status_md, notifications_text = refresh_system_status(force_hf_refresh=True)
        if not notifications_text.startswith("✅"):
            gr.Warning(notifications_text.splitlines()[0])
        return status_md, notifications_text

    def generate_voice(
        language: str,
        speed_mode: str,
        voice_filename: Optional[str],
        ref_transcript: str,
        target_text: str,
        progress=gr.Progress(track_tqdm=True),
    ) -> Tuple[Optional[str], str, str, str]:
        """Generate cloned speech and save it as a 24kHz WAV file in Drive."""
        ensure_directories()

        def _error_return(message: str, runtime_alert: Optional[str] = None):
            if runtime_alert:
                gr.Warning(runtime_alert)
            status_md, notif_text = build_system_health_report(
                indicf5_model,
                device,
                force_hf_refresh=False,
                runtime_alert=runtime_alert,
            )
            return None, message, status_md, notif_text

        if not voice_filename:
            return _error_return(
                f"Error: No reference voice selected. Upload a clip below or add audio files to {REF_VOICES_DIR} and click Refresh Voices."
            )

        ref_audio_path = os.path.join(REF_VOICES_DIR, voice_filename)
        if not os.path.isfile(ref_audio_path):
            return _error_return(
                f"Error: Reference file not found at {ref_audio_path}",
                runtime_alert=f"🚨 Google Drive reference file missing: {ref_audio_path}",
            )

        cleaned_target_text = (target_text or "").strip()
        if not cleaned_target_text:
            return _error_return("Error: Please enter target text to speak.")

        nfe_step = SPEED_MODES.get(speed_mode, 24)
        start_time = time.perf_counter()
        est_min, est_max = estimate_generation_seconds(
            cleaned_target_text, ref_transcript, speed_mode
        )
        progress(0.05, desc=f"Preparing reference audio (est. ~{est_min}-{est_max}s total)...")

        try:
            effective_ref_path = get_prepared_ref_wav(ref_audio_path)
        except Exception as exc:
            return _error_return(
                f"Error preparing reference audio: {exc}",
                runtime_alert=f"⚠️ Audio conversion error: {exc}",
            )

        # Auto-transcribe with Whisper if the user left the transcript blank (cached per file).
        transcript_text = (ref_transcript or "").strip()
        auto_transcribed = False
        transcript_cached = False
        if not transcript_text:
            progress(0.2, desc="Checking/transcribing reference audio with Whisper...")
            try:
                transcript_text, transcript_cached = transcribe_audio(
                    effective_ref_path, whisper_model, device
                )
                auto_transcribed = True
            except Exception as exc:
                return _error_return(
                    f"Error during Whisper transcription: {exc}",
                    runtime_alert=f"🚨 Whisper Error: {exc}",
                )

            if not transcript_text:
                return _error_return(
                    "Error: Whisper produced an empty transcript. Please enter the reference transcript manually."
                )

        # Run IndicF5 zero-shot voice cloning synthesis with FP16 autocast & selected steps.
        progress(
            0.45,
            desc=f"Generating voice ({nfe_step} steps, est. ~{est_min}-{est_max}s)...",
        )
        try:
            raw_audio = run_indicf5_inference(
                indicf5_model,
                cleaned_target_text,
                effective_ref_path,
                transcript_text,
                device=device,
                nfe_step=nfe_step,
            )
        except Exception as exc:
            err_str = str(exc)
            if "out of memory" in err_str.lower() or "cuda" in err_str.lower():
                alert_msg = (
                    f"🚨 Colab GPU / CUDA Error: {err_str}. "
                    "Try shorter text or restart the Colab T4 GPU runtime."
                )
            else:
                alert_msg = f"🚨 Voice Generation Error ({INDICF5_MODEL_ID}): {err_str}"
            return _error_return(
                f"Error during voice generation: {exc}",
                runtime_alert=alert_msg,
            )

        progress(0.9, desc="Saving 24kHz WAV file to Google Drive...")
        audio_float32 = convert_to_float32(raw_audio)
        audio_duration_sec = len(audio_float32) / float(OUTPUT_SAMPLE_RATE)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_filename = f"{language}_{timestamp}.wav"
        output_path = os.path.join(OUTPUT_AUDIO_DIR, output_filename)

        try:
            sf.write(output_path, audio_float32, samplerate=OUTPUT_SAMPLE_RATE)
        except Exception as exc:
            return _error_return(
                f"Error saving generated audio to Google Drive: {exc}",
                runtime_alert=f"🚨 Google Drive Save Error: {exc}",
            )

        elapsed_sec = time.perf_counter() - start_time
        progress(1.0, desc=f"Done in {elapsed_sec:.1f}s!")

        cache_tag = " (cached)" if transcript_cached else ""
        transcript_note = (
            f"Auto-transcribed reference{cache_tag}: \"{transcript_text}\"\n"
            if auto_transcribed
            else ""
        )
        status_message = (
            f"{transcript_note}"
            f"Generated in {elapsed_sec:.1f}s ({nfe_step} steps | Audio length: {audio_duration_sec:.1f}s)\n"
            f"Saved successfully to Google Drive: {output_path}"
        )
        status_md, notif_text = refresh_system_status(force_hf_refresh=False)
        return output_path, status_message, status_md, notif_text

    initial_voices = get_available_voices()
    initial_status_md, initial_notif_text = refresh_system_status(force_hf_refresh=True)

    blocks_kwargs = {
        "title": "My Personal Voice Cloning Studio (Marathi, Hindi, English)",
    }
    launch_params = inspect.signature(gr.Blocks.launch).parameters
    blocks_params = inspect.signature(gr.Blocks.__init__).parameters
    if "css" in blocks_params and "css" not in launch_params:
        blocks_kwargs["css"] = STUDIO_CSS
    if "theme" in blocks_params and "theme" not in launch_params:
        blocks_kwargs["theme"] = gr.themes.Soft()

    with gr.Blocks(**blocks_kwargs) as demo:
        with gr.Row(elem_classes=["header-row"]):
            with gr.Column(scale=3):
                gr.Markdown(
                    "# 🎙️ My Personal Voice Cloning Studio (Marathi, Hindi, English)"
                )
            with gr.Column(scale=2, elem_classes=["header-actions"]):
                with gr.Row():
                    gr.Button(
                        "📁 Reference Voices",
                        link="https://drive.google.com/drive/search?q=Reference_Voices",
                        size="sm",
                    )
                    gr.Button(
                        "🎵 Generated Audio",
                        link="https://drive.google.com/drive/search?q=Generated_Audio",
                        size="sm",
                    )

        with gr.Accordion("🔔 System Status & Notifications (GPU / Drive / Hugging Face)", open=True):
            with gr.Row():
                with gr.Column(scale=4):
                    system_status_md = gr.Markdown(initial_status_md)
                with gr.Column(scale=1):
                    check_status_btn = gr.Button("🔄 Check Status", size="sm")
            notifications_box = gr.Textbox(
                label="Notifications & Alerts",
                value=initial_notif_text,
                interactive=False,
                lines=2,
            )

        status_timer = gr.Timer(value=60.0)

        with gr.Row():
            language_selector = gr.Radio(
                choices=SUPPORTED_LANGUAGES,
                value="Marathi",
                label="Language",
                scale=1,
            )
            speed_selector = gr.Radio(
                choices=list(SPEED_MODES.keys()),
                value=DEFAULT_SPEED_MODE,
                label="⚡ Generation Speed / Quality",
                scale=2,
            )

        with gr.Row():
            voice_dropdown = gr.Dropdown(
                choices=initial_voices,
                value=initial_voices[0] if initial_voices else None,
                label="Reference Voice (.wav / .mp3 / .m4a / .ogg)",
                interactive=True,
                scale=4,
            )
            refresh_button = gr.Button("🔄 Refresh Voices", scale=1)

        with gr.Accordion("➕ Add New Reference Voice (Upload or Record)", open=True):
            with gr.Row():
                new_voice_audio = gr.Audio(
                    label="Upload or Record Audio (5–10 sec)",
                    sources=["upload", "microphone"],
                    type="filepath",
                    scale=3,
                )
                with gr.Column(scale=2):
                    new_voice_name = gr.Textbox(
                        label="Voice Name (optional)",
                        placeholder="e.g. my_marathi_voice",
                    )
                    save_voice_button = gr.Button(
                        "➕ Add Voice to Drive",
                        variant="secondary",
                    )

        ref_transcript_box = gr.Textbox(
            label="Reference Audio Transcript",
            placeholder="Type the exact words spoken in the reference audio...",
            info="Note: If left blank, Whisper will automatically transcribe once and cache it for fast reuse.",
            lines=2,
        )

        target_text_box = gr.Textbox(
            label="Target Text to Speak",
            placeholder="Enter the Marathi, Hindi, or English text you want the cloned voice to speak...",
            lines=5,
        )

        estimated_time_box = gr.Markdown(
            format_time_estimate("", "", DEFAULT_SPEED_MODE)
        )

        generate_button = gr.Button("🔊 Generate Voice", variant="primary")

        output_audio = gr.Audio(
            label="Generated Audio (24kHz WAV)",
            type="filepath",
            interactive=False,
        )
        status_box = gr.Textbox(
            label="Status, Generation Time & Saved Google Drive Path",
            interactive=False,
            lines=3,
        )

        status_timer.tick(
            fn=refresh_system_status,
            inputs=None,
            outputs=[system_status_md, notifications_box],
        )

        check_status_btn.click(
            fn=manual_refresh_status,
            inputs=None,
            outputs=[system_status_md, notifications_box],
        )

        refresh_button.click(
            fn=refresh_voices,
            inputs=None,
            outputs=[voice_dropdown, status_box],
        )

        save_voice_button.click(
            fn=save_reference_voice,
            inputs=[new_voice_audio, new_voice_name],
            outputs=[voice_dropdown, new_voice_audio, new_voice_name, status_box],
        )

        target_text_box.change(
            fn=format_time_estimate,
            inputs=[target_text_box, ref_transcript_box, speed_selector],
            outputs=estimated_time_box,
        )
        ref_transcript_box.change(
            fn=format_time_estimate,
            inputs=[target_text_box, ref_transcript_box, speed_selector],
            outputs=estimated_time_box,
        )
        speed_selector.change(
            fn=format_time_estimate,
            inputs=[target_text_box, ref_transcript_box, speed_selector],
            outputs=estimated_time_box,
        )

        generate_button.click(
            fn=generate_voice,
            inputs=[
                language_selector,
                speed_selector,
                voice_dropdown,
                ref_transcript_box,
                target_text_box,
            ],
            outputs=[output_audio, status_box, system_status_md, notifications_box],
        )

    return demo


def main() -> None:
    """Initialize Drive folders, load models, and launch the Gradio studio."""
    ensure_directories()
    indicf5_model, whisper_model, device = load_models()
    demo = create_voice_studio_app(indicf5_model, whisper_model, device)

    launch_kwargs = {
        "share": True,
        "debug": True,
        "allowed_paths": [REF_VOICES_DIR, OUTPUT_AUDIO_DIR],
    }
    launch_params = inspect.signature(demo.launch).parameters
    if "css" in launch_params:
        launch_kwargs["css"] = STUDIO_CSS
    if "theme" in launch_params:
        launch_kwargs["theme"] = gr.themes.Soft()

    demo.launch(**launch_kwargs)


if __name__ == "__main__":
    main()
