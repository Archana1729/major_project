import whisper
import os
from src.logger import get_logger

logger = get_logger("WhisperLocal")

model = whisper.load_model("tiny")

def transcribe_file(audio_path, out_path):
    logger.info(f"Transcribing (local Whisper) → {audio_path}")

    try:
        result = model.transcribe(audio_path)
        text = result["text"]

        # Ensure output directory exists
        os.makedirs(os.path.dirname(out_path), exist_ok=True)

        with open(out_path, "w", encoding="utf-8") as f:
            f.write(text)

        logger.info(f"Transcript saved → {out_path}")
        return text

    except Exception as e:
        logger.error(f"Local Whisper failed: {e}")
        return None
