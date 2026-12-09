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
import tempfile
import time
from typing import List, Optional, Tuple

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


def load_models() -> Tuple[AutoModel, whisper.Whisper, str]:
    """Load IndicF5 and Whisper models onto CUDA if available, else CPU."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading models on device: {device}")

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

    print(f"Loading Whisper '{WHISPER_MODEL_SIZE}' model...")
    whisper_model = whisper.load_model(WHISPER_MODEL_SIZE, device=device)

    print("All models loaded successfully.")
    return indicf5_model, whisper_model, device


def transcribe_audio(
    audio_path: str,
    whisper_model: whisper.Whisper,
    device: str,
) -> str:
    """Transcribe a reference audio file using OpenAI Whisper."""
    result = whisper_model.transcribe(audio_path, fp16=(device == "cuda"))
    return result.get("text", "").strip()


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
    ) -> Tuple[int, int]:
        """Estimate voice generation time range in seconds based on device and text length."""
        char_count = len((target_text or "").strip())
        needs_whisper = not (ref_transcript or "").strip()

        if device == "cuda":
            min_sec = 4 + int(char_count * 0.05) + (2 if needs_whisper else 0)
            max_sec = 10 + int(char_count * 0.12) + (5 if needs_whisper else 0)
        else:
            min_sec = 25 + int(char_count * 0.4) + (8 if needs_whisper else 0)
            max_sec = 60 + int(char_count * 0.9) + (18 if needs_whisper else 0)
        return min_sec, max_sec

    def format_time_estimate(target_text: str, ref_transcript: str) -> str:
        """Render a concise estimated generation time string for the UI."""
        min_sec, max_sec = estimate_generation_seconds(target_text, ref_transcript)
        device_label = "T4 GPU" if device == "cuda" else "CPU"
        whisper_note = " (includes Whisper auto-transcription)" if not (ref_transcript or "").strip() else ""
        return f"⏱️ **Estimated Generation Time ({device_label}):** ~{min_sec}–{max_sec} sec{whisper_note}"

    def generate_voice(
        language: str,
        voice_filename: Optional[str],
        ref_transcript: str,
        target_text: str,
        progress=gr.Progress(track_tqdm=True),
    ) -> Tuple[Optional[str], str]:
        """Generate cloned speech and save it as a 24kHz WAV file in Drive."""
        ensure_directories()

        if not voice_filename:
            return (
                None,
                f"Error: No reference voice selected. Upload a clip below or add audio files to {REF_VOICES_DIR} and click Refresh Voices.",
            )

        ref_audio_path = os.path.join(REF_VOICES_DIR, voice_filename)
        if not os.path.isfile(ref_audio_path):
            return None, f"Error: Reference file not found at {ref_audio_path}"

        cleaned_target_text = (target_text or "").strip()
        if not cleaned_target_text:
            return None, "Error: Please enter target text to speak."

        start_time = time.perf_counter()
        est_min, est_max = estimate_generation_seconds(cleaned_target_text, ref_transcript)
        progress(0.05, desc=f"Preparing reference audio (est. ~{est_min}-{est_max}s total)...")

        # Convert non-WAV reference files (e.g. .mp3/.m4a/.ogg) to a temporary 24kHz WAV
        # for reliable loading with IndicF5 while keeping Drive files untouched.
        temp_wav_path: Optional[str] = None
        effective_ref_path = ref_audio_path
        if not ref_audio_path.lower().endswith(".wav"):
            try:
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                    temp_wav_path = tmp.name
                convert_audio_to_wav(ref_audio_path, temp_wav_path)
                effective_ref_path = temp_wav_path
            except Exception as exc:
                if temp_wav_path and os.path.isfile(temp_wav_path):
                    os.remove(temp_wav_path)
                return None, f"Error preparing reference audio: {exc}"

        try:
            # Auto-transcribe with Whisper if the user left the transcript blank.
            transcript_text = (ref_transcript or "").strip()
            auto_transcribed = False
            if not transcript_text:
                progress(0.2, desc="Transcribing reference audio with Whisper...")
                try:
                    transcript_text = transcribe_audio(
                        effective_ref_path, whisper_model, device
                    )
                    auto_transcribed = True
                except Exception as exc:
                    return None, f"Error during Whisper transcription: {exc}"

                if not transcript_text:
                    return (
                        None,
                        "Error: Whisper produced an empty transcript. Please enter the reference transcript manually.",
                    )

            # Run IndicF5 zero-shot voice cloning synthesis.
            progress(0.45, desc=f"Generating voice with IndicF5 (est. ~{est_min}-{est_max}s)...")
            try:
                with torch.inference_mode():
                    raw_audio = indicf5_model(
                        cleaned_target_text,
                        ref_audio_path=effective_ref_path,
                        ref_text=transcript_text,
                    )
            except Exception as exc:
                return None, f"Error during voice generation: {exc}"
        finally:
            if temp_wav_path and os.path.isfile(temp_wav_path):
                os.remove(temp_wav_path)

        progress(0.9, desc="Saving 24kHz WAV file to Google Drive...")
        audio_float32 = convert_to_float32(raw_audio)
        audio_duration_sec = len(audio_float32) / float(OUTPUT_SAMPLE_RATE)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_filename = f"{language}_{timestamp}.wav"
        output_path = os.path.join(OUTPUT_AUDIO_DIR, output_filename)

        try:
            sf.write(output_path, audio_float32, samplerate=OUTPUT_SAMPLE_RATE)
        except Exception as exc:
            return None, f"Error saving generated audio to Google Drive: {exc}"

        elapsed_sec = time.perf_counter() - start_time
        progress(1.0, desc=f"Done in {elapsed_sec:.1f}s!")

        transcript_note = (
            f"Auto-transcribed reference: \"{transcript_text}\"\n"
            if auto_transcribed
            else ""
        )
        status_message = (
            f"{transcript_note}"
            f"Generated in {elapsed_sec:.1f}s (Audio length: {audio_duration_sec:.1f}s)\n"
            f"Saved successfully to Google Drive: {output_path}"
        )
        return output_path, status_message

    initial_voices = get_available_voices()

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

        with gr.Row():
            language_selector = gr.Radio(
                choices=SUPPORTED_LANGUAGES,
                value="Marathi",
                label="Language",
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
            info="Note: If left blank, Whisper will automatically transcribe the selected reference audio.",
            lines=2,
        )

        target_text_box = gr.Textbox(
            label="Target Text to Speak",
            placeholder="Enter the Marathi, Hindi, or English text you want the cloned voice to speak...",
            lines=5,
        )

        estimated_time_box = gr.Markdown(format_time_estimate("", ""))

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
            inputs=[target_text_box, ref_transcript_box],
            outputs=estimated_time_box,
        )
        ref_transcript_box.change(
            fn=format_time_estimate,
            inputs=[target_text_box, ref_transcript_box],
            outputs=estimated_time_box,
        )

        generate_button.click(
            fn=generate_voice,
            inputs=[
                language_selector,
                voice_dropdown,
                ref_transcript_box,
                target_text_box,
            ],
            outputs=[output_audio, status_box],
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
