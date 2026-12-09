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
import unicodedata

# Disable TensorFlow/Flax backends in transformers before importing it so Colab's
# TensorFlow/ml_dtypes packages (built for NumPy 2.x) are not loaded alongside NumPy 1.x.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("USE_TORCH", "1")

import gradio as gr
import numpy as np
import soundfile as sf
import torch
from transformers import AutoModel, modeling_utils, pipeline
import whisper

# ---------------------------------------------------------------------------
# Configuration & Google Drive Paths
# ---------------------------------------------------------------------------
REF_VOICES_DIR = "/content/drive/MyDrive/Voice_Cloning_Studio/Reference_Voices"
OUTPUT_AUDIO_DIR = "/content/drive/MyDrive/Voice_Cloning_Studio/Generated_Audio"

INDICF5_MODEL_ID = "ai4bharat/IndicF5"
WHISPER_MODEL_SIZE = "turbo"
WHISPER_FALLBACK_SIZE = "small"
MARATHI_ASR_MODEL_ID = "steja/whisper-small-marathi"
ASR_MODEL_CHOICES = [
    "Whisper Small Marathi (Fine-tuned)",
    "Whisper Turbo (Multilingual)",
]
DEFAULT_ASR_MODEL = "Whisper Small Marathi (Fine-tuned)"
_MARATHI_ASR_PIPELINE = None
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
WHISPER_LANGUAGE_CODES: Dict[str, str] = {
    "Marathi": "mr",
    "Hindi": "hi",
    "English": "en",
}
WHISPER_INITIAL_PROMPTS: Dict[str, str] = {
    "mr": "मराठी वाक्य. नमस्कार, आज आपण स्पष्ट मराठीत बोलत आहोत.",
    "hi": "हिंदी वाक्य। नमस्ते, आज हम स्पष्ट हिंदी में बोल रहे हैं।",
    "en": "Clear English speech.",
}
SPEED_MODES: Dict[str, int] = {
    "High Quality (32 steps — Natural Flow)": 32,
    "Ultra Smooth (48 steps — Best Prosody)": 48,
    "Fast Draft (20 steps)": 20,
}
DEFAULT_SPEED_MODE = "High Quality (32 steps — Natural Flow)"
_TRANSCRIPT_CACHE: Dict[Tuple[str, float, Optional[str], str], str] = {}
_WAV_CACHE_DIR = os.path.join(tempfile.gettempdir(), "voice_studio_wav_cache")

STUDIO_CSS = """
.gradio-container {
    color-scheme: light !important;
    background-color: #ffffff !important;
    color: #000000 !important;
    max-width: 1120px !important;
    margin: 0 auto !important;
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
    flex-wrap: wrap !important;
}
@media (max-width: 768px) {
    .header-row {
        flex-direction: column !important;
        align-items: stretch !important;
    }
    .header-actions,
    .header-actions > div {
        justify-content: flex-start !important;
    }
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
        with torch.inference_mode():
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
    try:
        whisper_model = whisper.load_model(WHISPER_MODEL_SIZE, device=device)
    except Exception as exc:
        print(
            f"Whisper '{WHISPER_MODEL_SIZE}' unavailable ({exc}); falling back to '{WHISPER_FALLBACK_SIZE}'."
        )
        whisper_model = whisper.load_model(WHISPER_FALLBACK_SIZE, device=device)

    print("All models loaded successfully.")
    return indicf5_model, whisper_model, device


def _normalize_wav_volume(wav_path: str) -> None:
    """Peak-normalize a mono WAV without truncating or dropping speech segments."""
    audio, sr = sf.read(wav_path, dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if len(audio) == 0:
        return

    peak = float(np.max(np.abs(audio)))
    if peak > 1e-4:
        audio = (audio / peak) * 0.90

    sf.write(wav_path, audio.astype(np.float32), samplerate=sr)


def get_audio_duration_seconds(wav_path: str) -> float:
    """Return audio duration in seconds (or 0.0 if unreadable)."""
    try:
        return float(sf.info(wav_path).duration)
    except Exception:
        return 0.0


def extract_best_speech_clip(
    src_audio_path: str,
    dst_wav_path: str,
    target_sec: float = 8.5,
) -> float:
    """Extract the cleanest ~8.5s continuous speech window snapped to pauses."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_wav = tmp.name

    try:
        convert_audio_to_wav(src_audio_path, tmp_wav)
        audio, sr = sf.read(tmp_wav, dtype="float32")
    finally:
        if os.path.isfile(tmp_wav):
            os.remove(tmp_wav)

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    total_sec = len(audio) / float(sr) if sr > 0 else 0.0
    if total_sec <= target_sec + 1.0:
        sf.write(dst_wav_path, audio.astype(np.float32), samplerate=sr)
        return total_sec

    # Score sliding windows by active speech energy in 100ms frames so we pick a
    # speech-rich 8.5s segment rather than leading/trailing silence.
    frame_len = max(1, int(0.1 * sr))
    num_frames = len(audio) // frame_len
    trimmed = audio[: num_frames * frame_len].reshape(num_frames, frame_len)
    frame_rms = np.sqrt(np.mean(trimmed**2, axis=1))

    win_frames = max(10, int(target_sec / 0.1))
    if win_frames < num_frames:
        # Cap per-frame RMS so loud spikes don't bias away from steady speech.
        speech_thresh = max(0.008, float(np.percentile(frame_rms, 75)) * 0.20)
        is_speech = (frame_rms > speech_thresh).astype(np.float32)
        window_scores = np.convolve(is_speech, np.ones(win_frames), mode="valid")
        best_start_frame = int(np.argmax(window_scores))
        best_end_frame = best_start_frame + win_frames

        # Snap start/end slightly within +/-0.8s to the quietest pause frame.
        search_margin = min(8, best_start_frame)
        if search_margin > 0:
            s_slice = frame_rms[best_start_frame - search_margin : best_start_frame + 4]
            best_start_frame = (best_start_frame - search_margin) + int(np.argmin(s_slice))

        end_margin = min(8, num_frames - best_end_frame)
        if end_margin > 0:
            e_slice = frame_rms[max(0, best_end_frame - 4) : best_end_frame + end_margin]
            best_end_frame = max(0, best_end_frame - 4) + int(np.argmin(e_slice))

        clip = audio[best_start_frame * frame_len : best_end_frame * frame_len]
    else:
        clip = audio[: int(target_sec * sr)]

    sf.write(dst_wav_path, clip.astype(np.float32), samplerate=sr)
    return len(clip) / float(sr)


def get_prepared_ref_wav(
    ref_audio_path: str,
    clean_ref: bool = False,
    auto_shorten_long: bool = False,
) -> Tuple[str, bool]:
    """Return (prepared_wav_path, was_auto_shortened) cached in temp dir."""
    if ref_audio_path.lower().endswith(".wav") and not clean_ref and not auto_shorten_long:
        return ref_audio_path, False

    os.makedirs(_WAV_CACHE_DIR, exist_ok=True)
    mtime_tag = int(os.path.getmtime(ref_audio_path))
    base_name = os.path.splitext(os.path.basename(ref_audio_path))[0]
    safe_base = re.sub(r"[^A-Za-z0-9_\-]+", "_", base_name)

    duration = get_audio_duration_seconds(ref_audio_path)
    if auto_shorten_long and (duration <= 0.0 or duration > 11.5):
        cached_short = os.path.join(_WAV_CACHE_DIR, f"{safe_base}_{mtime_tag}_8s.wav")
        if not os.path.isfile(cached_short):
            actual_dur = extract_best_speech_clip(ref_audio_path, cached_short, target_sec=8.5)
            if clean_ref:
                _normalize_wav_volume(cached_short)
            if actual_dur > 0.0 and duration > 11.5:
                return cached_short, True
        else:
            if get_audio_duration_seconds(cached_short) < duration - 0.5:
                return cached_short, True

    mode_tag = "norm" if clean_ref else "raw"
    cached_wav = os.path.join(_WAV_CACHE_DIR, f"{safe_base}_{mtime_tag}_{mode_tag}.wav")
    if not os.path.isfile(cached_wav):
        convert_audio_to_wav(ref_audio_path, cached_wav)
        if clean_ref:
            _normalize_wav_volume(cached_wav)
    return cached_wav, False


def get_marathi_asr_pipeline(device: str):
    """Lazy-load fine-tuned Marathi Whisper ASR pipeline on first use."""
    global _MARATHI_ASR_PIPELINE
    if _MARATHI_ASR_PIPELINE is None:
        print(f"Loading Marathi ASR model '{MARATHI_ASR_MODEL_ID}'...")
        pipe_device = 0 if device == "cuda" else -1
        _MARATHI_ASR_PIPELINE = pipeline(
            "automatic-speech-recognition",
            model=MARATHI_ASR_MODEL_ID,
            device=pipe_device,
        )
    return _MARATHI_ASR_PIPELINE


def transcribe_audio(
    audio_path: str,
    whisper_model: whisper.Whisper,
    device: str,
    language_code: Optional[str] = None,
    asr_model_choice: str = DEFAULT_ASR_MODEL,
) -> Tuple[str, bool]:
    """Transcribe reference audio using Marathi fine-tuned Whisper or Whisper Turbo."""
    mtime = os.path.getmtime(audio_path)
    use_marathi_finetuned = (
        asr_model_choice == "Whisper Small Marathi (Fine-tuned)"
        and language_code == "mr"
    )
    model_tag = "mr_ft" if use_marathi_finetuned else "turbo"
    cache_key = (audio_path, mtime, language_code, model_tag)
    if cache_key in _TRANSCRIPT_CACHE:
        return _TRANSCRIPT_CACHE[cache_key], True

    transcript = ""
    if use_marathi_finetuned:
        try:
            asr_pipe = get_marathi_asr_pipeline(device)
            res = asr_pipe(audio_path)
            transcript = unicodedata.normalize("NFC", res.get("text", "")).strip()
        except Exception as exc:
            print(f"Marathi fine-tuned ASR fallback to Whisper Turbo ({exc})")

    if not transcript:
        transcribe_kwargs = {
            "fp16": (device == "cuda"),
            "task": "transcribe",
            "condition_on_previous_text": False,
        }
        if language_code:
            transcribe_kwargs["language"] = language_code
            if language_code in WHISPER_INITIAL_PROMPTS:
                transcribe_kwargs["initial_prompt"] = WHISPER_INITIAL_PROMPTS[language_code]

        result = whisper_model.transcribe(audio_path, **transcribe_kwargs)
        transcript = unicodedata.normalize("NFC", result.get("text", "")).strip()

    if transcript:
        _TRANSCRIPT_CACHE[cache_key] = transcript
    return transcript, False


def convert_numbers_to_indic_words(text: str, language: str) -> str:
    """Convert ASCII/Devanagari integer numbers in Marathi/Hindi text to spoken words."""
    if language not in ("Marathi", "Hindi"):
        return text
    lang_code = "mr" if language == "Marathi" else "hi"

    try:
        from indic_numtowords import num2words  # type: ignore
    except ImportError:
        return text

    dev_to_ascii = str.maketrans("०१२३४५६७८९", "0123456789")

    def _replace_num(match: re.Match) -> str:
        raw_num = match.group(0).translate(dev_to_ascii)
        if len(raw_num) > 12:
            return match.group(0)
        try:
            return str(num2words(int(raw_num), lang=lang_code))
        except Exception:
            return match.group(0)

    return re.sub(r"[0-9\u0966-\u096F]+", _replace_num, text)


def normalize_ref_text(text: str) -> str:
    """NFC-normalize reference transcript and ensure clean sentence-ending punctuation."""
    cleaned = unicodedata.normalize("NFC", re.sub(r"\s+", " ", (text or "")).strip())
    if not cleaned:
        return ""
    if cleaned[-1] not in ".!?।,…":
        cleaned += "."
    return cleaned


def normalize_target_text(text: str, language: str) -> Tuple[str, Optional[str]]:
    """Normalize Unicode/numbers/punctuation for IndicF5 and warn on Romanized text."""
    cleaned = unicodedata.normalize("NFC", re.sub(r"\s+", " ", (text or "")).strip())
    if not cleaned:
        return "", None

    cleaned = convert_numbers_to_indic_words(cleaned, language)

    warnings_list: List[str] = []
    if language in ("Marathi", "Hindi"):
        has_devanagari = bool(re.search(r"[\u0900-\u097F]", cleaned))
        has_latin = bool(re.search(r"[A-Za-z]", cleaned))
        if not has_devanagari and has_latin:
            warnings_list.append(
                f"⚠️ Tip: You selected '{language}' but wrote in English/Roman letters. "
                f"Write in Devanagari script (e.g. मराठीत लिहा) for natural {language} accent & flow."
            )

    if cleaned[-1] not in ".!?।,…":
        cleaned += "।" if language == "Hindi" else "."

    warning_tip = " ".join(warnings_list) if warnings_list else None
    return cleaned, warning_tip


def run_indicf5_inference(
    indicf5_model: AutoModel,
    target_text: str,
    ref_audio_path: str,
    ref_text: str,
    nfe_step: int,
    cfg_strength: float = 2.0,
    speed: float = 1.0,
) -> object:
    """Run IndicF5 natively in FP32, only overriding flow settings when customized."""
    is_default = (
        nfe_step == 32
        and abs(cfg_strength - 2.0) < 1e-6
        and abs(speed - 1.0) < 1e-6
    )

    forward_params = inspect.signature(indicf5_model.forward).parameters
    extra_kwargs = {}
    orig_infer_process = None
    model_mod = None

    if not is_default:
        if "nfe_step" in forward_params:
            extra_kwargs["nfe_step"] = nfe_step
        if "cfg_strength" in forward_params:
            extra_kwargs["cfg_strength"] = cfg_strength
        if "speed" in forward_params:
            extra_kwargs["speed"] = speed

        if len(extra_kwargs) < 3:
            model_mod = sys.modules.get(indicf5_model.__class__.__module__)
            orig_infer_process = (
                getattr(model_mod, "infer_process", None) if model_mod else None
            )
            if orig_infer_process is not None:
                def _patched_infer_process(*args, **kwargs):
                    kwargs["nfe_step"] = nfe_step
                    kwargs["cfg_strength"] = cfg_strength
                    kwargs["speed"] = speed
                    return orig_infer_process(*args, **kwargs)

                setattr(model_mod, "infer_process", _patched_infer_process)

    try:
        with torch.inference_mode():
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
        nfe_step = SPEED_MODES.get(speed_mode, 32)
        step_scale = nfe_step / 32.0

        if device == "cuda":
            base_min = 4 + int(char_count * 0.05)
            base_max = 10 + int(char_count * 0.12)
            min_sec = max(3, int(base_min * step_scale)) + (2 if needs_whisper else 0)
            max_sec = max(6, int(base_max * step_scale)) + (5 if needs_whisper else 0)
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
        device_label = "T4 GPU FP32" if device == "cuda" else "CPU"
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

    def auto_transcribe_to_box(
        voice_filename: Optional[str],
        ref_language: str,
        asr_model_choice: str,
        clean_ref: bool,
    ) -> Tuple[str, str]:
        """Run ASR on the selected reference clip and populate ref_transcript_box for review."""
        if not voice_filename:
            return "", "Error: Select a reference voice first."
        ref_audio_path = os.path.join(REF_VOICES_DIR, voice_filename)
        if not os.path.isfile(ref_audio_path):
            return "", f"Error: Reference file not found at {ref_audio_path}"

        try:
            effective_ref_path, was_shortened = get_prepared_ref_wav(
                ref_audio_path, clean_ref=clean_ref, auto_shorten_long=True
            )
            lang_code = WHISPER_LANGUAGE_CODES.get(ref_language)
            transcript, from_cache = transcribe_audio(
                effective_ref_path,
                whisper_model,
                device,
                language_code=lang_code,
                asr_model_choice=asr_model_choice,
            )
            if not transcript:
                return "", "ASR returned empty text. Please type the reference transcript manually."
            cache_note = " (from cache)" if from_cache else ""
            short_note = " (used best ~8.5s speech segment)" if was_shortened else ""
            return (
                transcript,
                f"Transcribed reference audio{cache_note}{short_note}. Review/correct any words if needed!",
            )
        except Exception as exc:
            return "", f"Error during transcription: {exc}"

    def create_best_8s_clip(
        voice_filename: Optional[str],
        ref_language: str,
        asr_model_choice: str,
    ) -> Tuple[dict, str, str]:
        """Extract the cleanest ~8.5s speech clip, save it to Drive, and auto-transcribe it."""
        ensure_directories()
        if not voice_filename:
            voices = get_available_voices()
            return (
                gr.update(choices=voices, value=voices[0] if voices else None),
                "",
                "Error: Select a reference voice file first.",
            )

        ref_audio_path = os.path.join(REF_VOICES_DIR, voice_filename)
        if not os.path.isfile(ref_audio_path):
            voices = get_available_voices()
            return (
                gr.update(choices=voices, value=voices[0] if voices else None),
                "",
                f"Error: Reference file not found at {ref_audio_path}",
            )

        stem = os.path.splitext(voice_filename)[0]
        stem = re.sub(r"_8s$", "", stem)
        target_filename = f"{stem}_8s.wav"
        target_path = os.path.join(REF_VOICES_DIR, target_filename)

        try:
            clip_dur = extract_best_speech_clip(ref_audio_path, target_path, target_sec=8.5)
            lang_code = WHISPER_LANGUAGE_CODES.get(ref_language)
            transcript, _ = transcribe_audio(
                target_path,
                whisper_model,
                device,
                language_code=lang_code,
                asr_model_choice=asr_model_choice,
            )
        except Exception as exc:
            voices = get_available_voices()
            return (
                gr.update(choices=voices, value=voice_filename),
                "",
                f"Error extracting 8s clip: {exc}",
            )

        voices = get_available_voices()
        return (
            gr.update(choices=voices, value=target_filename),
            transcript,
            f"Saved clean {clip_dur:.1f}s reference clip to Drive: {target_path}. Review the transcript above before generating!",
        )

    def generate_voice(
        language: str,
        speed_mode: str,
        voice_filename: Optional[str],
        ref_transcript: str,
        target_text: str,
        ref_language: str,
        asr_model_choice: str,
        speech_speed: float,
        cfg_strength: float,
        clean_ref: bool,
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

        normalized_target, script_warning = normalize_target_text(target_text, language)
        if not normalized_target:
            return _error_return("Error: Please enter target text to speak.")

        if script_warning:
            gr.Warning(script_warning)

        nfe_step = SPEED_MODES.get(speed_mode, 32)
        start_time = time.perf_counter()
        est_min, est_max = estimate_generation_seconds(
            normalized_target, ref_transcript, speed_mode
        )
        progress(0.05, desc=f"Preparing reference audio (est. ~{est_min}-{est_max}s total)...")

        manual_transcript = normalize_ref_text(ref_transcript)
        try:
            # If no manual transcript is provided and the clip is >11.5s, auto-extract the
            # cleanest ~8.5s speech window so audio & auto-transcript stay 100% aligned.
            effective_ref_path, was_auto_shortened = get_prepared_ref_wav(
                ref_audio_path,
                clean_ref=clean_ref,
                auto_shorten_long=not bool(manual_transcript),
            )
        except Exception as exc:
            return _error_return(
                f"Error preparing reference audio: {exc}",
                runtime_alert=f"⚠️ Audio conversion error: {exc}",
            )

        ref_duration = get_audio_duration_seconds(effective_ref_path)
        duration_warning = None
        if was_auto_shortened:
            duration_warning = (
                f"ℹ️ Source clip was >11.5s, so the cleanest {ref_duration:.1f}s segment was auto-used. "
                "Click '✂️ Best 8s Clip' to save it permanently to Drive."
            )
        elif ref_duration > 12.0:
            duration_warning = (
                f"⚠️ Reference audio is {ref_duration:.1f}s long. Click '✂️ Best 8s Clip' above to avoid internal clipping & fumbles!"
            )
            gr.Warning(duration_warning)
        elif 0.0 < ref_duration < 3.5:
            duration_warning = (
                f"⚠️ Reference audio is only {ref_duration:.1f}s long. Use a 5–10s clean speech clip for smooth Marathi flow."
            )
            gr.Warning(duration_warning)

        # Auto-transcribe if the user left the transcript blank (cached per file).
        transcript_text = manual_transcript
        auto_transcribed = False
        transcript_cached = False
        if not transcript_text:
            progress(0.2, desc=f"Transcribing reference audio ({asr_model_choice})...")
            try:
                lang_code = WHISPER_LANGUAGE_CODES.get(ref_language)
                raw_transcript, transcript_cached = transcribe_audio(
                    effective_ref_path,
                    whisper_model,
                    device,
                    language_code=lang_code,
                    asr_model_choice=asr_model_choice,
                )
                transcript_text = normalize_ref_text(raw_transcript)
                auto_transcribed = True
            except Exception as exc:
                return _error_return(
                    f"Error during transcription: {exc}",
                    runtime_alert=f"🚨 ASR Error: {exc}",
                )

            if not transcript_text:
                return _error_return(
                    "Error: ASR produced an empty transcript. Please enter the reference transcript manually."
                )

        # Run IndicF5 zero-shot voice cloning synthesis in clean FP32 precision.
        progress(
            0.45,
            desc=f"Generating natural speech ({nfe_step} steps, est. ~{est_min}-{est_max}s)...",
        )
        try:
            raw_audio = run_indicf5_inference(
                indicf5_model,
                normalized_target,
                effective_ref_path,
                transcript_text,
                nfe_step=nfe_step,
                cfg_strength=float(cfg_strength),
                speed=float(speech_speed),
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

        combined_warning = " | ".join(
            w for w in (script_warning, duration_warning) if w
        )
        cache_tag = " (cached)" if transcript_cached else ""
        transcript_note = (
            f"Auto-transcribed reference{cache_tag}: \"{transcript_text}\"\n"
            if auto_transcribed
            else ""
        )
        warning_line = f"{combined_warning}\n" if combined_warning else ""
        status_message = (
            f"{warning_line}"
            f"{transcript_note}"
            f"Generated in {elapsed_sec:.1f}s ({nfe_step} steps, speed {speech_speed:.2f}x | Audio length: {audio_duration_sec:.1f}s)\n"
            f"Saved successfully to Google Drive: {output_path}"
        )
        status_md, notif_text = build_system_health_report(
            indicf5_model,
            device,
            force_hf_refresh=False,
            runtime_alert=combined_warning or None,
        )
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
                label="Target Output Language",
                scale=1,
            )
            speed_selector = gr.Radio(
                choices=list(SPEED_MODES.keys()),
                value=DEFAULT_SPEED_MODE,
                label="🎛️ Quality / Speed Mode",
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
            extract_8s_button = gr.Button("✂️ Best 8s Clip", scale=1)

        with gr.Accordion("➕ Add New Reference Voice (Upload or Record)", open=False):
            with gr.Row():
                new_voice_audio = gr.Audio(
                    label="Upload or Record Audio (5–10 sec clean speech)",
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

        with gr.Row():
            ref_transcript_box = gr.Textbox(
                label="Reference Audio Transcript (Important for Accent & Flow)",
                placeholder="Type exact Devanagari words spoken in the reference audio, or click Auto-Transcribe...",
                info="Tip: Use a 5–10s clip (or click '✂️ Best 8s Clip') with accurate Marathi Devanagari transcript for fumble-free flow.",
                lines=2,
                scale=4,
            )
            transcribe_btn = gr.Button("📝 Auto-Transcribe", scale=1)

        with gr.Accordion("🎛️ Voice Flow, Marathi ASR & Accent Settings", open=False):
            with gr.Row():
                ref_lang_selector = gr.Dropdown(
                    choices=["Marathi", "Hindi", "English", "Auto-detect"],
                    value="Marathi",
                    label="Reference Clip Spoken Language",
                )
                asr_model_selector = gr.Dropdown(
                    choices=ASR_MODEL_CHOICES,
                    value=DEFAULT_ASR_MODEL,
                    label="Marathi Transcription Model",
                )
                speech_speed_slider = gr.Slider(
                    minimum=0.80,
                    maximum=1.20,
                    value=1.00,
                    step=0.05,
                    label="Speech Speed (1.0 = Natural)",
                )
                cfg_strength_slider = gr.Slider(
                    minimum=1.2,
                    maximum=3.0,
                    value=2.0,
                    step=0.1,
                    label="Pronunciation Clarity (CFG: 2.0 = Natural)",
                )
                clean_ref_checkbox = gr.Checkbox(
                    value=False,
                    label="Normalize Reference Volume (optional)",
                )

        target_text_box = gr.Textbox(
            label="Target Text to Speak (Marathi numbers like 2026 auto-convert to words!)",
            placeholder="उदा. नमस्कार! आज आपण आपल्या वैयक्तिक व्हॉइस स्टुडिओमध्ये मराठी आवाजाची चाचणी घेत आहोत.",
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

        extract_8s_button.click(
            fn=create_best_8s_clip,
            inputs=[voice_dropdown, ref_lang_selector, asr_model_selector],
            outputs=[voice_dropdown, ref_transcript_box, status_box],
        )

        save_voice_button.click(
            fn=save_reference_voice,
            inputs=[new_voice_audio, new_voice_name],
            outputs=[voice_dropdown, new_voice_audio, new_voice_name, status_box],
        )

        transcribe_btn.click(
            fn=auto_transcribe_to_box,
            inputs=[
                voice_dropdown,
                ref_lang_selector,
                asr_model_selector,
                clean_ref_checkbox,
            ],
            outputs=[ref_transcript_box, status_box],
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
                ref_lang_selector,
                asr_model_selector,
                speech_speed_slider,
                cfg_strength_slider,
                clean_ref_checkbox,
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
