from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import welch
from scipy.stats import kurtosis

from spectrogram import blocked_intervals, read_annotations, recordings

WINDOW_SECONDS = 0.597
PSD_NPERSEG = 2_048
PSD_HOP = 256
PSD_NOVERLAP = PSD_NPERSEG - PSD_HOP


def load_mono_window(handle: sf.SoundFile, start: int, size: int) -> np.ndarray:
    handle.seek(start)
    block = handle.read(size, dtype="float32", always_2d=True)
    if block.shape[0] != size:
        raise RuntimeError(f"Short read at {start}: {handle.name}")
    return np.mean(block, axis=1, dtype=np.float32)


def descriptor_arrays(signals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centered = signals - np.mean(signals, axis=1, keepdims=True)
    excess = kurtosis(centered, axis=1, fisher=True, bias=False)
    rms = np.sqrt(np.mean(np.square(centered, dtype=np.float64), axis=1))
    peaks = np.max(np.abs(centered), axis=1)
    crest = np.divide(peaks, rms, out=np.full_like(rms, np.nan), where=rms > 0)
    return np.asarray(excess, dtype=float), np.asarray(crest, dtype=float)


def distribution_stats(values: np.ndarray, axis=None) -> dict[str, np.ndarray | float]:
    return {
        "median": np.nanmedian(values, axis=axis),
        "q25": np.nanpercentile(values, 25, axis=axis),
        "q75": np.nanpercentile(values, 75, axis=axis),
        "p05": np.nanpercentile(values, 5, axis=axis),
        "p95": np.nanpercentile(values, 95, axis=axis),
    }


def analyze(signals, sample_rate):
    matrix = np.stack(signals).astype(np.float32, copy=False)
    excess, crest = descriptor_arrays(matrix)
    frequencies, power = welch(
        matrix,
        fs=sample_rate,
        window="hann",
        nperseg=PSD_NPERSEG,
        noverlap=PSD_NOVERLAP,
        nfft=PSD_NPERSEG,
        detrend="constant",
        return_onesided=True,
        scaling="density",
        axis=-1,
        average="mean",
    )
    power_db = 10.0 * np.log10(np.maximum(power, np.finfo(np.float64).tiny))
    return frequencies, power_db, excess, crest


def background(source, output):
    output.mkdir(parents=True, exist_ok=True)
    medians = {}
    descriptors = []
    files = recordings(source)
    files["sample_rate"] = [sf.info(source / path).samplerate for path in files.audio]
    mixed = files.groupby("dataset").sample_rate.nunique()
    for (dataset, sample_rate), group in files.groupby(["dataset", "sample_rate"]):
        key = f"{dataset}_{sample_rate}Hz" if mixed[dataset] > 1 else dataset
        size = round(WINDOW_SECONDS * sample_rate)
        dataset_psd = []
        for r in group.itertuples():
            blocked = blocked_intervals(read_annotations(source / r.annotations))
            with sf.SoundFile(source / r.audio) as handle:
                starts = [
                    i
                    for i in range(0, len(handle) - size + 1, size)
                    if not any(i < b and i + size > a for a, b in blocked)
                ]
                for j in range(0, len(starts), 64):
                    chunk = starts[j : j + 64]
                    frequencies, power_db, excess, crest = analyze(
                        [load_mono_window(handle, i, size) for i in chunk], sample_rate
                    )
                    dataset_psd.append(np.asarray(power_db, dtype=np.float32))
                    descriptors.append(
                        pd.DataFrame(
                            dict(
                                dataset=key,
                                recording=r.recording,
                                start=chunk,
                                excess_kurtosis=excess,
                                crest_factor=crest,
                            )
                        )
                    )
        matrix = np.concatenate(dataset_psd)
        relative = matrix - np.median(matrix, axis=1, keepdims=True)
        curves = distribution_stats(relative, axis=0)
        medians[key] = (sample_rate, curves["median"])
        pd.DataFrame(dict(frequency_hz=frequencies, **curves)).to_csv(
            output / (key + "_relative_psd.csv"), index=False
        )
    pd.DataFrame(
        [
            dict(
                first=a,
                second=b,
                median_absolute_difference_db=np.median(np.abs(medians[a][1] - medians[b][1])),
            )
            for a, b in combinations(medians, 2)
            if medians[a][0] == medians[b][0]
        ]
    ).to_csv(output / "background_distances.csv", index=False)
    frame = pd.concat(descriptors)
    frame.to_csv(output / "background_windows.csv", index=False)
    frame.groupby("dataset")[["excess_kurtosis", "crest_factor"]].quantile(
        [0.05, 0.25, 0.5, 0.75, 0.95]
    ).to_csv(output / "background_summary.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("results", type=Path)
    args = p.parse_args()
    background(args.source, args.results)
