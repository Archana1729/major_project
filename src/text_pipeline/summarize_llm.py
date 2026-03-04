import os
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from src.logger import get_logger

logger = get_logger("OfflineSummarizer")

MODEL = "t5-small"
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL)

def generate_summary(transcript_path, output_path):
    with open(transcript_path, "r", encoding="utf-8") as f:
        text = f.read()

    prompt = "Summarize the following therapy conversation:\n\n" + text

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
    outputs = model.generate(inputs["input_ids"], max_length=300)

    summary = tokenizer.decode(outputs[0], skip_special_tokens=True)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(summary)

    logger.info(f"Summary saved → {output_path}")
    return summary
