import argparse
import io
from pathlib import Path

import cv2
import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from PIL import Image

from classify import TRANSFORM
from dataset_config import test_datasets
from experiment import PLAN, DEVICE, restore
from spectrogram import waveform, recordings


def gaussian_training_path(image):
    raw = io.BytesIO()
    image.save(raw, format="JPEG")
    pixels = cv2.imdecode(np.frombuffer(raw.getvalue(), dtype=np.uint8), cv2.IMREAD_COLOR)
    filtered = cv2.GaussianBlur(pixels[:, :, 0], (11, 11), 0)
    rgb = np.repeat(filtered[:, :, None], 3, axis=2)
    encoded = io.BytesIO()
    Image.fromarray(rgb).save(encoded, format="JPEG")
    encoded.seek(0)
    with Image.open(encoded) as output:
        return output.convert("RGB").copy()


def db_spectrum(y):
    n_fft, hop_length, window = 2048, 256, "hann"
    D = librosa.stft(y, n_fft=n_fft, hop_length=hop_length, window=window)
    S, phase = librosa.magphase(D)
    Sdb = librosa.amplitude_to_db(S)
    return Sdb


def window(Sdb, i):
    criteria_frequencies = slice(None)
    width_spectrogram = 224
    flag_reverse_yaxis = True
    sdb_local_min = np.min(Sdb[criteria_frequencies, i : i + width_spectrogram])
    sdb_local_max = np.max(Sdb[criteria_frequencies, i : i + width_spectrogram])
    sdb_crop = (Sdb[criteria_frequencies, i : i + width_spectrogram] - sdb_local_min) / (
        sdb_local_max - sdb_local_min
    )
    sdb_crop[sdb_crop < 0] = 0.0
    sdb_crop[sdb_crop > 1] = 1.0
    sdb_crop = (sdb_crop * 255).astype("int8")
    if flag_reverse_yaxis:
        sdb_crop = sdb_crop[::-1]
    sdb_pixels = np.repeat(sdb_crop.reshape(sdb_crop.shape[0], sdb_crop.shape[1], 1), 3, axis=2)
    img = Image.fromarray(sdb_pixels, mode="RGB")
    return img


def infer(spectrum, models, condition, sample_rate):
    softmax = torch.nn.Softmax(dim=1)
    rows = {key: [] for key in models}
    for i in range(0, spectrum.shape[1] - 224 + 1, 32):
        img = window(spectrum, i)
        if condition == "gaussian":
            img = gaussian_training_path(img)
        x = TRANSFORM(img).unsqueeze(0).to(DEVICE)
        assert tuple(x.shape) == (1, 3, 1025, 224)
        with torch.no_grad():
            for key, model in models.items():
                outputs = model(x)
                probs = softmax(outputs).flatten().cpu().numpy()
                logits = outputs.flatten().cpu().numpy()
                dt = 1.0 / sample_rate
                original_t0 = dt * (2048 - 256)
                rows[key].append(
                    [
                        int(i),
                        int(i) + 223,
                        float("{:.3f}".format(original_t0 + dt * (i * 256))),
                        float("{:.3f}".format(original_t0 + dt * ((i + 223) * 256))),
                        float(logits[0]),
                        float(logits[1]),
                        float(probs[0]),
                        float(probs[1]),
                        int(torch.argmax(outputs, dim=1).item()),
                        int(probs[1] >= 0.95),
                        float(i * 256 * dt),
                    ]
                )
    cols = [
        "spec_index_start",
        "spec_index_end",
        "spec_time_start",
        "spec_time_end",
        "output_0",
        "output_1",
        "prob_0",
        "prob_1",
        "predicted",
        "prediction_threshold095",
        "event_grid_time_s",
    ]
    return {key: pd.DataFrame(data, columns=cols) for key, data in rows.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("results", type=Path)
    p.add_argument("--conditions", nargs="+", default=["gating"], choices=PLAN.condition.unique())
    args = p.parse_args()
    frame = recordings(args.source)
    frame = frame[frame.dataset.isin(test_datasets(frame.dataset))]
    for method in args.conditions:
        subset = PLAN[PLAN.model_name.eq("resnet18") & PLAN.condition.eq(method)]
        models = {r.model_id: restore(args.results, r) for r in subset.itertuples()}
        for r in frame.itertuples():
            audio = args.source / r.audio
            spec = db_spectrum(waveform(audio, method))
            traces = infer(spec, models, method, sf.info(audio).samplerate)
            for key, trace in traces.items():
                folder = args.results / key / "traces" / r.dataset
                folder.mkdir(parents=True, exist_ok=True)
                trace.to_csv(folder / (r.recording + ".csv"), index=False, float_format="%.17g")
            del spec
