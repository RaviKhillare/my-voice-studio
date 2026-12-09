"""Personal Voice Cloning Studio for Marathi, Hindi, and English.

Designed for Google Colab with Google Drive integration using AI4Bharat's
IndicF5 zero-shot TTS model and OpenAI's Whisper for automatic reference
audio transcription.
"""

from contextlib import contextmanager
from datetime import datetime
import os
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
SUPPORTED_AUDIO_EXTENSIONS = (".wav", ".mp3")
SUPPORTED_LANGUAGES = ["Marathi", "Hindi", "English"]


def ensure_directories() -> None:
    """Create the Google Drive reference and output directories if missing."""
    os.makedirs(REF_VOICES_DIR, exist_ok=True)
    os.makedirs(OUTPUT_AUDIO_DIR, exist_ok=True)


def get_available_voices() -> List[str]:
    """Return a sorted list of .wav and .mp3 filenames in REF_VOICES_DIR."""
    ensure_directories()
    files = [
        filename
        for filename in os.listdir(REF_VOICES_DIR)
        if os.path.isfile(os.path.join(REF_VOICES_DIR, filename))
        and filename.lower().endswith(SUPPORTED_AUDIO_EXTENSIONS)
    ]
    return sorted(files, key=str.lower)


def refresh_voices() -> gr.Dropdown:
    """Refresh the reference voice dropdown choices from Google Drive."""
    voices = get_available_voices()
    return gr.Dropdown(choices=voices, value=voices[0] if voices else None)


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

    def generate_voice(
        language: str,
        voice_filename: Optional[str],
        ref_transcript: str,
        target_text: str,
    ) -> Tuple[Optional[str], str]:
        """Generate cloned speech and save it as a 24kHz WAV file in Drive."""
        ensure_directories()

        if not voice_filename:
            return (
                None,
                f"Error: No reference voice selected. Add .wav or .mp3 files to {REF_VOICES_DIR} and click Refresh Voices.",
            )

        ref_audio_path = os.path.join(REF_VOICES_DIR, voice_filename)
        if not os.path.isfile(ref_audio_path):
            return None, f"Error: Reference file not found at {ref_audio_path}"

        cleaned_target_text = (target_text or "").strip()
        if not cleaned_target_text:
            return None, "Error: Please enter target text to speak."

        # Auto-transcribe with Whisper if the user left the transcript blank.
        transcript_text = (ref_transcript or "").strip()
        auto_transcribed = False
        if not transcript_text:
            try:
                transcript_text = transcribe_audio(
                    ref_audio_path, whisper_model, device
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
        try:
            with torch.inference_mode():
                raw_audio = indicf5_model(
                    cleaned_target_text,
                    ref_audio_path=ref_audio_path,
                    ref_text=transcript_text,
                )
        except Exception as exc:
            return None, f"Error during voice generation: {exc}"

        audio_float32 = convert_to_float32(raw_audio)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_filename = f"{language}_{timestamp}.wav"
        output_path = os.path.join(OUTPUT_AUDIO_DIR, output_filename)

        try:
            sf.write(output_path, audio_float32, samplerate=OUTPUT_SAMPLE_RATE)
        except Exception as exc:
            return None, f"Error saving generated audio to Google Drive: {exc}"

        transcript_note = (
            f"Auto-transcribed reference: \"{transcript_text}\"\n"
            if auto_transcribed
            else ""
        )
        status_message = (
            f"{transcript_note}"
            f"Saved successfully to Google Drive: {output_path}"
        )
        return output_path, status_message

    initial_voices = get_available_voices()

    with gr.Blocks(
        title="My Personal Voice Cloning Studio (Marathi, Hindi, English)"
    ) as demo:
        gr.Markdown(
            "# My Personal Voice Cloning Studio (Marathi, Hindi, English)\n"
            f"Reference Voices Folder: `{REF_VOICES_DIR}`  \n"
            f"Generated Audio Folder: `{OUTPUT_AUDIO_DIR}`"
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
                label="Reference Voice (.wav / .mp3)",
                interactive=True,
                scale=4,
            )
            refresh_button = gr.Button("🔄 Refresh Voices", scale=1)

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

        generate_button = gr.Button("🔊 Generate Voice", variant="primary")

        output_audio = gr.Audio(
            label="Generated Audio (24kHz WAV)",
            type="filepath",
            interactive=False,
        )
        status_box = gr.Textbox(
            label="Status & Saved Google Drive Path",
            interactive=False,
            lines=2,
        )

        refresh_button.click(
            fn=refresh_voices,
            inputs=None,
            outputs=voice_dropdown,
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
    demo.launch(
        share=True,
        debug=True,
        allowed_paths=[REF_VOICES_DIR, OUTPUT_AUDIO_DIR],
    )


if __name__ == "__main__":
    main()
