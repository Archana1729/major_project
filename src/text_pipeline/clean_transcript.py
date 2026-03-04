import os
import re
from src.logger import get_logger

logger = get_logger("CleanTranscript")

FILLER_WORDS = [
    "um", "uh", "ah", "hmm", "erm", "mmm",
    "you know", "i mean", "like", "sort of"
]

INTERVIEWER_PREFIXES = [
    "ellie:",        # DAIC-WOZ bot interviewer
    "interviewer:",
    "therapist:",
    "q:", "question:"
]


def remove_filler_words(text):
    for fw in FILLER_WORDS:
        text = re.sub(rf"\b{fw}\b", "", text, flags=re.IGNORECASE)
    return text


def remove_interviewer_lines(lines):
    cleaned = []
    for line in lines:
        if not any(line.lower().startswith(prefix) for prefix in INTERVIEWER_PREFIXES):
            cleaned.append(line)
    return cleaned


def normalize_spacing(text):
    text = re.sub(r"\s+", " ", text)  # collapse multiple spaces
    return text.strip()


def clean_transcript(input_path, output_path):
    logger.info(f"Cleaning transcript: {input_path}")

    if not os.path.exists(input_path):
        logger.error(f"Transcript not found: {input_path}")
        return

    with open(input_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    # Remove interviewer questions
    lines = remove_interviewer_lines(lines)

    # Join lines
    text = " ".join(lines)

    # Remove filler words
    text = remove_filler_words(text)

    # Remove any timestamps like [00:10:05]
    text = re.sub(r"\[\d{2}:\d{2}:\d{2}\]", "", text)

    # Remove non-speech artifacts
    text = re.sub(r"\([^)]*\)", "", text)     # (noise)
    text = re.sub(r"<[^>]*>", "", text)       # <noise>
    text = re.sub(r"\*\*[^*]*\*\*", "", text) # **noise**

    # Final spacing
    cleaned_text = normalize_spacing(text)

    # Save output
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(cleaned_text)

    logger.info(f"Saved cleaned transcript: {output_path}")
    return cleaned_text


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=str, help="Path to raw transcript file")
    args = parser.parse_args()

    if args.file:
        filename = os.path.basename(args.file)
        name, ext = os.path.splitext(filename)
        output_file = f"data/cleaned_transcripts/{name}_cleaned.txt"
        clean_transcript(args.file, output_file)
    else:
        print("Usage: python -m src.text_pipeline.clean_transcript --file path/to/transcript")
