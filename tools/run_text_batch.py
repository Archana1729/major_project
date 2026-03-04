import os
import subprocess

SUMMARY_DIR = "data/cleaned_transcripts"

for file in os.listdir(SUMMARY_DIR):
    if file.endswith("_summary.txt"):
        summary_path = os.path.join(SUMMARY_DIR, file)
        subprocess.call([
            "python", "-m", "src.text_pipeline.deproberta_features",
            "--file", summary_path
        ])
