# AI Mock Interview System

A Flask-based mock interview application with browser audio recording, speech transcription, adaptive technical questions, answer evaluation, vocal-delivery analysis, and session reports.

## Run locally

From the project root, create and activate a Python environment, then install the dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Set-Location application
python app.py
```

The application starts on port 5000. Model initialization can take time and may require significant memory.

## Required data assets

The question corpus and FAISS indexes are not included in this repository because their redistribution rights have not been established. To run the interview engine, provide authorized copies at:

- `application/training_data/dataset_processed.json`
- `application/models/indices/`

These paths are ignored by Git. The local experimentation notebook is also excluded because it contains embedded audio recordings and machine-specific paths.

The fine-tuned T5 model weights are tracked with Git LFS.
