from __future__ import annotations

import argparse
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import cv2
import noisereduce as nr
import pandas as pd
import librosa
import numpy as np
import soundfile as sf
from noisereduce.spectralgate.base import _smoothing_filter
from noisereduce.spectralgate.nonstationary import (
    get_time_smoothed_representation,
)
from PIL import Image
from scipy.signal import fftconvolve, istft, stft

SETTINGS = json.loads((Path(__file__).resolve().parents[1] / "config" / "spectrogram.json").read_text())
CLASSES = SETTINGS["classes"]
CLASS_NAMES = {c["label"]: c["name"] for c in CLASSES.values()}
DW = CLASSES["positive"]["label"]
OS = CLASSES["negative"]["label"]
CALIBRATION = -1


@dataclass(frozen=True)
class Interval:
    start: int
    end: int
    value: Optional[int]
    annotation_index: int


def read_annotations(path: Path) -> pd.DataFrame:
    rows = pd.read_csv(path, encoding="utf-8-sig")
    required = {"FRAME", "DURATION"}
    if not required.issubset(rows) or set(rows) - required - {"LABEL"}:
        raise ValueError(f"Expected FRAME, DURATION and optional LABEL: {path}")
    if "LABEL" not in rows:
        rows["LABEL"] = DW
    if not rows.LABEL.isin([DW, CALIBRATION]).all():
        raise ValueError(f"Invalid LABEL: {path}")
    for column in ("FRAME", "DURATION"):
        if not rows[column].mod(1).eq(0).all():
            raise ValueError(f"Expected integer samples: {path}")
        rows[column] = rows[column].astype("int64")
    if rows.FRAME.lt(0).any() or rows.DURATION.le(0).any():
        raise ValueError(f"Invalid annotation bounds: {path}")
    rows = rows.sort_values("FRAME", kind="stable").reset_index(drop=True)
    previous_end = 0
    calibration_end = 0
    for row in rows.itertuples():
        if row.FRAME < calibration_end or (row.LABEL == CALIBRATION and row.FRAME < previous_end):
            raise ValueError(f"Overlapping calibration interval: {path}")
        previous_end = max(previous_end, row.FRAME + row.DURATION)
        if row.LABEL == CALIBRATION:
            calibration_end = previous_end
    return rows


def blocked_intervals(rows):
    return [(r.FRAME, r.FRAME + r.DURATION) for r in rows.itertuples()]


def build_intervals(rows: pd.DataFrame, total_frames: int, annotation_offset: int) -> list[Interval]:
    intervals = []

    def add(start, end, value):
        intervals.append(Interval(start, end, value, annotation_offset + len(intervals)))

    cursor = 0
    for row in rows.itertuples():
        start = row.FRAME
        end = start + row.DURATION
        if end > total_frames:
            raise ValueError(f"Interval [{start}, {end}) exceeds {total_frames} samples")
        if cursor < start:
            add(cursor, start - 1, OS)
        add(start, end, None if row.LABEL == CALIBRATION else DW)
        cursor = max(cursor, end + 1)
    if cursor < total_frames:
        add(cursor, total_frames, OS)
    return intervals


def nonstationary_spectral_subtract_channel(
    signal: np.ndarray, method: dict, sample_rate: int
) -> np.ndarray:
    n_fft = int(method["n_fft"])
    hop_length = int(method["hop_length"])
    win_length = int(method["win_length"])
    window = str(method["window"])

    _, _, spectrum = stft(
        signal,
        window=window,
        nperseg=win_length,
        noverlap=win_length - hop_length,
        nfft=n_fft,
        boundary=str(method["stft_boundary"]),
        padded=bool(method["stft_padded"]),
    )
    magnitude = np.abs(spectrum)
    background = get_time_smoothed_representation(
        magnitude,
        sample_rate,
        hop_length,
        time_constant_s=float(method["time_constant_s"]),
    )
    epsilon = np.finfo(magnitude.dtype).eps
    raw_gain = np.maximum(0.0, 1.0 - background / (magnitude + epsilon))

    n_grad_freq = int(float(method["freq_mask_smooth_hz"]) / (sample_rate / (n_fft / 2)))
    n_grad_time = int(float(method["time_mask_smooth_ms"]) / ((hop_length / sample_rate) * 1000))
    smoothing_filter = _smoothing_filter(n_grad_freq, n_grad_time)
    smoothed_gain = fftconvolve(raw_gain, smoothing_filter, mode="same")
    final_gain = float(method["minimum_gain"]) + float(method["prop_decrease"]) * smoothed_gain
    clean_spectrum = spectrum * final_gain

    _, reconstructed = istft(
        clean_spectrum,
        window=window,
        nperseg=win_length,
        noverlap=win_length - hop_length,
        nfft=n_fft,
        input_onesided=True,
        boundary=True,
    )
    clean = np.zeros(signal.shape[0], dtype=np.float32)
    copy_length = min(clean.shape[0], reconstructed.shape[0])
    clean[:copy_length] = reconstructed[:copy_length]
    return clean


def denoised_chunks(audio_path: Path, method: dict) -> Iterator[tuple[int, np.ndarray]]:
    chunk_size = int(method["chunk_size"])
    padding = int(method["padding"])
    with sf.SoundFile(audio_path) as handle:
        total_frames = len(handle)
        for core_start in range(0, total_frames, chunk_size):
            core_end = min(core_start + chunk_size, total_frames)
            padded_start = core_start - padding
            padded_end = core_end + padding
            read_start = max(0, padded_start)
            read_end = min(total_frames, padded_end)
            handle.seek(read_start)
            read_block = handle.read(read_end - read_start, dtype="float32", always_2d=True).T
            block = np.zeros((handle.channels, padded_end - padded_start), dtype=np.float32)
            insert_start = read_start - padded_start
            block[:, insert_start : insert_start + read_block.shape[1]] = read_block
            clean_channels = np.empty_like(block, dtype=np.float32)
            for channel in range(block.shape[0]):
                clean_channels[channel] = nonstationary_spectral_subtract_channel(
                    block[channel], method, handle.samplerate
                )
            clean_mono = np.mean(clean_channels, axis=0, dtype=np.float32)
            left = core_start - padded_start
            right = left + (core_end - core_start)
            core = np.asarray(clean_mono[left:right], dtype=np.float32)
            if core.shape[0] != core_end - core_start or not np.all(np.isfinite(core)):
                raise RuntimeError(f"Invalid denoised chunk for {audio_path}.")
            yield core_start, core


def save_spectrograms(
    signal: np.ndarray,
    output_root: Path,
    output_stem: str,
    feature: dict,
    image_index_digits: int,
    overwrite: bool,
) -> int:
    spectrum = librosa.stft(
        signal,
        n_fft=int(feature["n_fft"]),
        hop_length=int(feature["hop_length"]),
        window=str(feature["window"]),
        center=True,
    )
    magnitude, _ = librosa.magphase(spectrum)
    sdb = librosa.amplitude_to_db(magnitude)
    width = int(feature["width_spectrogram"])
    stride = int(feature["stride"])
    if sdb.shape[1] < width:
        return 0

    output_root.mkdir(parents=True, exist_ok=True)
    image_count = 0
    for start in range(0, sdb.shape[1] - width + 1, stride):
        output_path = output_root / (f"{output_stem}_{image_count:0{image_index_digits}d}.jpg")
        if overwrite or not output_path.exists():
            crop = sdb[:, start : start + width]
            local_min = np.min(crop)
            local_max = np.max(crop)
            if local_max == local_min:
                scaled = np.zeros_like(crop)
            else:
                scaled = (crop - local_min) / (local_max - local_min)
            np.clip(scaled, 0.0, 1.0, out=scaled)
            pixels = (scaled * 255).astype(np.int8)
            if bool(feature["reverse_y_axis"]):
                pixels = pixels[::-1]
            rgb = np.repeat(pixels[:, :, np.newaxis], 3, axis=2)
            Image.fromarray(rgb, mode="RGB").save(output_path)
        image_count += 1
    return image_count


def waveform(audio, condition):
    if condition == "subtraction":
        y = np.empty(sf.info(audio).frames, dtype=np.float32)
        for start, chunk in denoised_chunks(audio, SETTINGS["subtraction"]):
            y[start : start + len(chunk)] = chunk
        return y
    if condition == "gating":
        y, sr = librosa.load(audio, mono=False, sr=None)
        clean = nr.reduce_noise(y=y, sr=sr, **SETTINGS["gating"])
        with io.BytesIO() as stream:
            sf.write(stream, clean.T, sr, format="WAV", subtype="PCM_16")
            stream.seek(0)
            return librosa.load(stream, sr=None)[0]
    if condition not in ("raw", "gaussian"):
        raise ValueError(condition)
    return librosa.load(audio, sr=None)[0]


def parent_waveform(handle, start, end):
    handle.seek(int(start))
    raw = handle.read(int(end - start), dtype="float32", always_2d=True)
    rounded = np.clip(np.floor(raw * 32768.0 + 0.5), -32768, 32767)
    return (rounded / 32768.0).mean(axis=1, dtype=np.float32)


def recordings(root):
    frame = pd.read_csv(root / "recordings.csv", dtype=str, keep_default_na=False)
    for name in frame["dataset"].unique():
        if not name.strip() or name in {".", ".."} or "/" in name or "\\" in name:
            raise ValueError(f"Invalid dataset folder name: {name!r}")
    if frame.duplicated(["dataset", "recording"]).any():
        raise ValueError("Duplicate recordings")
    return frame


def extract(source, output):
    for dataset, group in recordings(source).groupby("dataset", sort=False):
        pool = []
        offset = 0
        for row in group.itertuples():
            audio = source / row.audio
            info = sf.info(audio)
            intervals = build_intervals(
                read_annotations(source / row.annotations), info.frames, offset
            )
            offset += len(intervals)
            for interval in intervals:
                if interval.value is None:
                    continue
                length = interval.end - interval.start
                pool.append(
                    dict(
                        parent_id=f"annot{interval.annotation_index:05d}",
                        wav=row.recording,
                        class_label=interval.value,
                        start_sample=interval.start,
                        end_sample=interval.end,
                        sample_rate=info.samplerate,
                        duration=length / info.samplerate,
                        segment_count=max(0, 1 + (length // 256 + 1 - 224) // 32),
                    )
                )
            for method in ["raw", "subtraction", "gating"]:
                y = None if method == "raw" else waveform(audio, method)
                with sf.SoundFile(audio) as handle:
                    save_intervals(output, dataset, method, handle, y, intervals)
                del y
        if pool:
            folder = output / dataset
            folder.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(pool).to_csv(folder / "parents.csv", index=False)


def save_intervals(output, dataset, method, handle, y, intervals):
    for interval in intervals:
        if interval.value is None or interval.end <= interval.start:
            continue
        label = CLASS_NAMES[interval.value]
        dest = output / dataset / method / label
        parent = f"annot{interval.annotation_index:05d}"
        signal = (
            parent_waveform(handle, interval.start, interval.end)
            if y is None
            else y[interval.start : interval.end]
        )
        n = save_spectrograms(signal, dest, parent, SETTINGS["feature"], 3, False)
        if method == "raw":
            for index in range(n):
                name = f"{parent}_{index:03d}.jpg"
                pixels = cv2.imread(str(dest / name))[:, :, 0]
                blurred = cv2.GaussianBlur(pixels, (11, 11), 0)
                folder = output / dataset / "gaussian" / label
                folder.mkdir(parents=True, exist_ok=True)
                Image.fromarray(np.repeat(blurred[:, :, None], 3, axis=2)).save(folder / name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    extract(args.source, args.output)
