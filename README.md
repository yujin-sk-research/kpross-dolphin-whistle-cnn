**Python 3.9.19 · PyTorch 2.3.0 · torchvision 0.18.0 · CUDA 12.1**

```sh
python -m pip install -r requirements.txt
```

**1. Spectrograms · user-supplied WAV files**

`audio/recordings.csv`

```csv
dataset,recording,audio,annotations
site_a,rec_001,rec_001.wav,labels/rec_001.csv
site_b,rec_002,rec_002.wav,labels/rec_002.csv
```

`audio/labels/rec_001.csv`

```csv
FRAME,DURATION,LABEL
```

`FRAME` [samples] · `DURATION` [samples]

`LABEL` (optional): `1 = dolphin whistle` (included), `-1 = calibration signal` (excluded)

```sh
python scripts/spectrogram.py audio images
```

```text
images/<dataset>/parents.csv
images/<dataset>/{raw,gaussian,subtraction,gating}/{others,target}/annotNNNNN_III.jpg
RGB 224 x 1025
others = 0 (OS, automatically assigned)
target = 1 (DW)
```

**2. Cross-validation split · `parents.csv`**

```sh
python scripts/split.py images/site_a/parents.csv images/folds.csv --folds 5 --seed 2024
```

**3. Training**

Published spectrograms · 96 kHz · `datasets.json` · `folds.csv`

```sh
export WHISTLE_CONFIG=datasets.json
python scripts/train.py images results --seed 2024
```

Custom datasets · `datasets.json`

```json
{
  "training": "site_a",
  "folds": "images/folds.csv",
  "tests": {"site_b": "test"},
  "architecture_test": "site_b"
}
```

```sh
export WHISTLE_CONFIG=datasets.json
python scripts/train.py images results --seed 2024
```

**4. Segment-level evaluation**

```sh
python scripts/classify.py images results
python scripts/precision_recall.py results
```

**5. Continuous recordings · WAV**

`audio/events.csv` · onset, offset [s]

```csv
dataset,recording,event_id,onset,offset
```

```sh
python scripts/continuous.py audio results --conditions raw gaussian subtraction gating
python scripts/events.py audio results
```

**6. PAMGuard comparison · WAV · PAMGuard 2.02.19 · Python 3.11**

Install PAMGuard 2.02.19 and manually configure it using the settings listed in `config/pamguard_settings.json` before processing the WAV files.

```text
config/pamguard_settings.json
binary/<dataset>/<recording>/*_Contours_*.pgdf
```

```sh
python3.11 -m venv .pamguard
.pamguard/bin/python -m pip install -r requirements-pamguard.txt
.pamguard/bin/python scripts/pamguard.py audio binary results/contours.csv
python scripts/events.py audio results --fixed --contours results/contours.csv
```

**7. Grad-CAM**

```text
images/boxes.csv
dataset,parent_id,parent_start_frame,begin,end,low_freq,high_freq
parent_start_frame [samples] · begin,end [s] · low_freq,high_freq [Hz]
```

```sh
python scripts/gradcam.py images results
```

**8. Background and SNR · WAV**

```sh
python scripts/background.py audio results
python scripts/snr.py audio results
python scripts/snr_summary.py results
```
