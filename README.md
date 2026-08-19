


```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Download at least one dataset from its official distributor:

- RAVDESS: <https://zenodo.org/records/1188976>
- TESS: <https://tspace.library.utoronto.ca/handle/1807/24487>
- Berlin EMO-DB: <https://emodb.bilderbar.info/download/>

Extract any combination under one directory. Nested folders are searched
recursively, so the exact folder names do not matter:

```text
datasets/
├── ravdess/Actor_01/03-01-05-01-01-01-01.wav
├── tess/OAF_angry/OAF_back_angry.wav
└── emodb/wav/03a01Fa.wav
```

## Inspect, train, and predict

Check that the filenames are recognized before a long training run:

```powershell
python emotion_recognition.py inspect --data ".\datasets"
```

Train the model:

```powershell
python emotion_recognition.py train --data ".\datasets" --output results
```

Useful training options include `--epochs 80`, `--batch-size 32`,
`--seconds 4`, `--sample-rate 16000`, and `--n-mfcc 40`. Early stopping usually
ends training before the maximum epoch count. Native Windows uses the CPU; for
NVIDIA GPU acceleration, run the project in WSL2 with the appropriate
TensorFlow CUDA installation.

Classify a new recording:

```powershell
###python emotion_recognition.py predict --audio C:\path\to\speech.wav --model-dir results
python emotion_recognition.py predict --audio "Test/Arafat.wav" --model-dir results
# python emotion_recognition.py predict --audio "E:\Machine Learning\Face\First\Test\Arafat.wav" --model-dir results


```

## Outputs

Training creates:

- `best_model.keras` — best validation-loss checkpoint
- `metadata.json` — labels and feature-normalization values used at inference
- `classification_report.txt` and `metrics.json` — per-class precision, recall,
  and F1 on the held-out speakers
- `confusion_matrix.png` — class-level errors
- `training_history.png` — loss and accuracy by epoch
- `data_manifest.csv` — every source file and its split, for reproducibility
- `mfcc_cache/` — cached features that make repeated runs faster

