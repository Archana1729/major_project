import json
import re
import os

from src.logger import get_logger

logger = get_logger("QuestionFeatures")

PATTERNS = {
    "sleep": r"sleep|insomnia|tired|fatigue",
    "interest": r"no interest|bored|don't feel like",
    "energy": r"low energy|exhausted",
    "appetite": r"no appetite|overeating",
    "self_worth": r"worthless|failure|not good enough",
    "focus": r"can't focus|difficulty concentrating",
    "mood": r"sad|down|depressed|crying",
    "suicidal": r"suicide|self-harm|kill myself",
}

def extract_question_features(summary_path, output_path):
    with open(summary_path, "r", encoding="utf-8") as f:
        text = f.read()

    features = {k: 1 if re.search(p, text, re.IGNORECASE) else 0
                for k, p in PATTERNS.items()}

    out = {
        "phq_features": features,
        "psychological_features": features
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=4)

    return out
