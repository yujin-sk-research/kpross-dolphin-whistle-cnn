from __future__ import annotations

import argparse
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import cv2
import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from PIL import Image
from scipy.signal import welch, get_window
from scipy.integrate import trapezoid
from scipy.stats import pearsonr, spearmanr

from spectrogram import (
    blocked_intervals,
    build_intervals,
    parent_waveform,
    read_annotations,
    recordings,
    waveform,
)

NFFT, HOP, WIDTH, STRIDE = 2048, 256, 224, 32
CONDITIONS = ["No noise reduction", "Gaussian filtering", "Spectral subtraction", "Spectral gating"]
WINDOW = get_window("hann", NFFT)
DURATIONS = [0.3, 0.597, 1.0]
BANDS = [("3-48 kHz", 3000, 48000), ("0-48 kHz", 0, 48000)]
KEYS = dict(zip(CONDITIONS, ["raw", "gaussian", "subtraction", "gating"]))


def clean_runs(start, end, blocked):
    pos = start
    out = []
    for a, b in sorted(blocked):
        if b <= pos:
            continue
        if a >= end:
            break
        if a > pos:
            out.append((pos, min(a, end)))
        pos = max(pos, b)
        if pos >= end:
            break
    if pos < end:
        out.append((pos, end))
    return [(a, b) for a, b in out if b > a]


def read_mono(handle, start, end):
    handle.seek(int(start))
    data = handle.read(int(end - start), dtype="float32", always_2d=True)
    assert data.shape == (end - start, handle.channels)
    assert np.isfinite(data).all()
    return np.mean(data, axis=1, dtype=np.float32)


def band_powers(data, sample_rate):
    if len(data) < NFFT:
        return np.full(len(BANDS), np.nan), 0
    f, psd = welch(
        data.astype(np.float64),
        fs=sample_rate,
        window="hann",
        nperseg=NFFT,
        noverlap=NFFT - HOP,
        nfft=NFFT,
        detrend="constant",
        return_onesided=True,
        scaling="density",
        average="mean",
    )
    count = 1 + (len(data) - NFFT) // HOP
    powers = []
    for _, low, high in BANDS:
        sel = (f >= low) & (f <= high)
        powers.append(float(trapezoid(psd[sel], f[sel])))
    return np.array(powers), count


def side_power(handle, start, end, blocked):
    start, end = max(0, start), min(len(handle), end)
    runs = clean_runs(start, end, blocked)
    used = [(a, b) for a, b in runs if b - a >= NFFT]
    total, nfft = np.zeros(len(BANDS)), 0
    for a, b in used:
        assert not any(a < d and c < b for c, d in blocked)
        powers, n = band_powers(read_mono(handle, a, b), handle.samplerate)
        total += powers * n
        nfft += n
    return dict(
        power=total / nfft if nfft else np.full(len(BANDS), np.nan),
        nfft=nfft,
        start=start,
        end=end,
        runs=runs,
        used=used,
        clean_samples=sum(b - a for a, b in runs),
        used_run_samples=sum(b - a for a, b in used),
    )


def snr_values(pe, pb, event_frames, background_sides):
    ps = pe - pb if np.isfinite(pe) and np.isfinite(pb) else np.nan
    ratio = (
        10 * np.log10(pe / pb)
        if np.isfinite(pe) and pe > 0 and np.isfinite(pb) and pb > 0
        else np.nan
    )
    if not event_frames:
        status = "event_shorter_than_2048_samples"
    elif not background_sides:
        status = "no_valid_local_background"
    elif not np.isfinite(pe) or not np.isfinite(pb):
        status = "nonfinite_power"
    elif pb <= 0:
        status = "non_positive_background_power"
    elif ps <= 0:
        status = "non_positive_signal_power_estimate"
    else:
        return ps, 10 * np.log10(ps / pb), ratio, "ok"
    return ps, np.nan, ratio, status


def feature_spectrum(y):
    n_fft, hop_length, window = 2048, 256, "hann"
    D = librosa.stft(y, n_fft=n_fft, hop_length=hop_length, window=window)
    S, phase = librosa.magphase(D)
    Sdb = librosa.amplitude_to_db(S)
    return S, Sdb


def scale_crop(Sdb, i):
    criteria_frequencies = slice(None)
    width_spectrogram = 224
    sdb_local_min = np.min(Sdb[criteria_frequencies, i : i + width_spectrogram])
    sdb_local_max = np.max(Sdb[criteria_frequencies, i : i + width_spectrogram])
    sdb_crop = (Sdb[criteria_frequencies, i : i + width_spectrogram] - sdb_local_min) / (
        sdb_local_max - sdb_local_min
    )
    sdb_crop[sdb_crop < 0] = 0.0
    sdb_crop[sdb_crop > 1] = 1.0
    return sdb_crop, sdb_local_min, sdb_local_max


def jpeg_roundtrip(pixels):
    buf = BytesIO()
    Image.fromarray(np.repeat(pixels[:, :, None], 3, axis=2), mode="RGB").save(buf, format="JPEG")
    return cv2.imdecode(np.frombuffer(buf.getvalue(), np.uint8), cv2.IMREAD_COLOR)[:, :, 0]


def process_parent(p, req, handle, gating, subtraction):
    frequencies = np.fft.rfftfreq(NFFT, 1 / handle.samplerate)
    band = frequencies >= 3000
    factor = np.full(len(frequencies), 2.0 / (handle.samplerate * np.sum(WINDOW**2)))
    factor[[0, -1]] /= 2

    def bandpower(power):
        return trapezoid((power * factor[:, None])[band], frequencies[band], axis=0)

    start = p["parent_start_frame"]
    end = p["parent_end_frame"]
    selected = []
    for r in req:
        lo = max(4, int(np.ceil((r["start"] - start + 1024) / HOP)))
        hi = min(
            (p["ncrops"] - 1) * STRIDE + WIDTH - 1, int(np.floor((r["end"] - start - 1024) / HOP))
        )
        if hi >= lo:
            ids = np.arange(lo, hi + 1, dtype=int)
            selected.append((r, ids))
    if not selected:
        return []
    ids = np.unique(np.concatenate([a for _, a in selected]))
    crops = sorted(
        {
            i
            for j in ids
            for i in range(
                max(0, int(np.ceil((j - WIDTH + 1) / STRIDE))),
                min(j // STRIDE, p["ncrops"] - 1) + 1,
            )
        }
    )
    y = parent_waveform(handle, start, end)
    if len(y) < handle.samplerate * 20:
        mag, db = feature_spectrum(y)
        floor = float(db.max() - 80)
    else:
        maxmag = np.float32(0)
        padded = np.pad(y, (1024, 1024))
        for a in range(0, len(y) // HOP + 1, 2048):
            b = min(a + 2048, len(y) // HOP + 1)
            m, _ = librosa.magphase(
                librosa.stft(
                    padded[a * HOP : (b - 1) * HOP + NFFT],
                    n_fft=NFFT,
                    hop_length=HOP,
                    window="hann",
                    center=False,
                )
            )
            maxmag = max(maxmag, np.max(m))
        floor = float(librosa.amplitude_to_db(np.array([maxmag], dtype=np.float32))[0] - 80)
        mag = db = None

    def get_crop(index):
        a = index * STRIDE
        b = a + WIDTH
        if db is not None:
            return mag[:, a:b], db[:, a:b]
        pad = np.pad(y, (1024, 1024))
        m, _ = librosa.magphase(
            librosa.stft(
                pad[a * HOP : (b - 1) * HOP + NFFT],
                n_fft=NFFT,
                hop_length=HOP,
                window="hann",
                center=False,
            )
        )
        d = np.maximum(librosa.amplitude_to_db(m, top_db=None), floor)
        return m, d

    gauss_sum = np.zeros((1025, len(ids)), dtype=np.float64)
    weight = np.zeros(len(ids), dtype=int)
    for ci in crops:
        m, c = get_crop(ci)
        scaled, lo, hi = scale_crop(c, 0)
        assert hi > lo
        pix = (scaled * 255).astype("int8")[::-1]
        original = jpeg_roundtrip(pix)
        final = jpeg_roundtrip(cv2.GaussianBlur(original, (11, 11), 0))
        decoded_db = final[::-1].astype(float) / 255 * (float(hi) - float(lo)) + float(lo)
        power = 10 ** (decoded_db / 10)
        index = np.flatnonzero((ids >= ci * STRIDE) & (ids < ci * STRIDE + WIDTH))
        columns = ids[index] - ci * STRIDE
        gauss_sum[:, index] += power[:, columns]
        weight[index] += 1
    assert np.all(weight > 0)
    powers = {"Gaussian filtering": bandpower(gauss_sum / weight[None, :])}
    a = int(ids[0] * HOP - 1024)
    b = int(ids[-1] * HOP + 1024)
    raw = read_mono(handle, start + a, start + b)
    gate = gating[start + a : start + b]
    subtraction = subtraction[start + a : start + b]
    local = ids * HOP - a - 1024

    def pwr(data, detrend=False):
        frames = np.lib.stride_tricks.sliding_window_view(data, NFFT)[local].astype(float)
        if detrend:
            frames -= frames.mean(axis=1, keepdims=True)
        return bandpower(np.abs(np.fft.rfft(frames * WINDOW, axis=1)).T ** 2)

    powers["No noise reduction"] = pwr(raw)
    powers["Spectral gating"] = pwr(gate)
    powers["Spectral subtraction"] = pwr(subtraction)
    output = []
    for r, indices in selected:
        col = np.searchsorted(ids, indices)
        entry = dict(**r, frame_count=len(indices))
        for name, arr in powers.items():
            entry[name] = float(arr[col].mean())
        output.append(entry)
    return output


def aggregate(events, parts):
    variants = CONDITIONS
    byid = defaultdict(list)
    for p in parts:
        byid[p["event_id"]].append(p)
    rows = []
    for e in events.itertuples():
        pp = byid[e.event_id]
        sideparts = {s: [p for p in pp if p["side"] == s] for s in ["event", "before", "after"]}
        nf = sum(p["frame_count"] for p in sideparts["event"])
        nb = sum(bool(sideparts[s]) for s in ["before", "after"])
        for condition in variants:
            sidepowers = {}
            for s, parts1 in sideparts.items():
                sidepowers[s] = (
                    sum(p[condition] * p["frame_count"] for p in parts1)
                    / sum(p["frame_count"] for p in parts1)
                    if parts1
                    else np.nan
                )
            pe = sidepowers["event"]
            pb = (
                np.mean([sidepowers[s] for s in ["before", "after"] if sideparts[s]])
                if nb
                else np.nan
            )
            ps, value, ratio, status = snr_values(pe, pb, nf, nb)
            rows.append(
                dict(
                    dataset=e.dataset,
                    parent_id=e.event_id,
                    condition=KEYS[condition],
                    P_event=pe,
                    P_background=pb,
                    SNR_dB=value,
                    SNR_status=status,
                )
            )
    return rows


def recording_snr(audio, dataset, intervals, blocked):
    requests = defaultdict(list)
    events, sensitivity, parents = [], [], {}
    for x in intervals:
        count = max(0, ((x.end - x.start) // HOP + 1 - WIDTH) // STRIDE + 1)
        if count and x.value is not None:
            pid = f"annot{x.annotation_index:05d}"
            parents[pid] = dict(
                parent_id=pid,
                annotation_value=x.value,
                ncrops=count,
                parent_start_frame=x.start,
                parent_end_frame=x.end,
            )
    with sf.SoundFile(audio) as f:
        for pid, item in parents.items():
            if item["annotation_value"] != 1:
                continue
            start, end = item["parent_start_frame"], item["parent_end_frame"]
            events.append(dict(event_id=pid, dataset=dataset))
            requests[pid].append(dict(event_id=pid, side="event", start=start, end=end))
            pe, nf = band_powers(read_mono(f, start, end), f.samplerate)
            for length in DURATIONS:
                nbg = int(round(length * f.samplerate))
                before = side_power(f, start - nbg, start, blocked)
                after = side_power(f, end, end + nbg, blocked)
                good = [x["power"] for x in [before, after] if x["nfft"]]
                pb = np.mean(good, axis=0) if good else np.full(len(BANDS), np.nan)
                for i, (band, _, _) in enumerate(BANDS):
                    _, value, _, status = snr_values(pe[i], pb[i], nf, len(good))
                    sensitivity.append(
                        dict(
                            dataset=dataset,
                            parent_id=pid,
                            band=band,
                            seconds=length,
                            SNR_dB=value,
                            SNR_status=status,
                        )
                    )
                if length != 0.597:
                    continue
                for side, runs in [("before", before["used"]), ("after", after["used"])]:
                    for a, b in runs:
                        for target, p in parents.items():
                            if p["annotation_value"] != 0:
                                continue
                            s, t = max(a, p["parent_start_frame"]), min(b, p["parent_end_frame"])
                            if t - s >= NFFT:
                                requests[target].append(
                                    dict(event_id=pid, side=side, start=s, end=t)
                                )
        if not events:
            return [], []
        gating = waveform(audio, "gating")
        subtraction = waveform(audio, "subtraction")
        parts = []
        for pid in sorted(requests, key=lambda k: parents[k]["parent_start_frame"]):
            parts.extend(process_parent(parents[pid], requests[pid], f, gating, subtraction))
    return aggregate(pd.DataFrame(events), parts), sensitivity


def correlation(x, y):
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan, np.nan
    return float(pearsonr(x, y).statistic), float(spearmanr(x, y).statistic)


def correlations(snr):
    rows = []
    for scope in ["requested_validation_or_test_events"]:
        subset = snr
        for (ds, band), g in subset.groupby(["dataset", "analysis_band"], sort=False):
            a = g[g.background_duration.eq(0.597)].set_index("event_id")
            for dur in [0.3, 1.0]:
                b = g[g.background_duration.eq(dur)].set_index("event_id")
                idx = a.index[a.SNR_status.eq("ok") & b.SNR_status.eq("ok")]
                x, y = a.loc[idx, "SNR_dB"].values, b.loc[idx, "SNR_dB"].values
                pr, sr = correlation(x, y)
                rows.append(
                    dict(
                        dataset=ds,
                        population=scope,
                        analysis_band=band,
                        comparison="background_duration",
                        reference=".597 s",
                        alternative=f"{dur:g} s",
                        background_duration=dur,
                        n_paired_snr=len(idx),
                        pearson_r=pr,
                        spearman_rho=sr,
                        reference_only_valid=int(
                            (a.SNR_status.eq("ok") & ~b.SNR_status.eq("ok")).sum()
                        ),
                        alternative_only_valid=int(
                            (~a.SNR_status.eq("ok") & b.SNR_status.eq("ok")).sum()
                        ),
                        median_delta_dB=float(np.median(y - x)) if len(idx) else np.nan,
                        median_absolute_delta_dB=float(np.median(np.abs(y - x)))
                        if len(idx)
                        else np.nan,
                        p95_absolute_delta_dB=float(np.percentile(np.abs(y - x), 95))
                        if len(idx)
                        else np.nan,
                    )
                )
        for ds, g in subset.groupby("dataset", sort=False):
            for dur in DURATIONS:
                t = g[g.background_duration.eq(dur)]
                a = t[t.analysis_band.eq("3-48 kHz")].set_index("event_id")
                b = t[t.analysis_band.eq("0-48 kHz")].set_index("event_id")
                idx = a.index[a.SNR_status.eq("ok") & b.SNR_status.eq("ok")]
                x, y = a.loc[idx, "SNR_dB"].values, b.loc[idx, "SNR_dB"].values
                pr, sr = correlation(x, y)
                rows.append(
                    dict(
                        dataset=ds,
                        population=scope,
                        analysis_band="3-48 vs 0-48 kHz",
                        comparison="analysis_band",
                        reference="3-48 kHz",
                        alternative="0-48 kHz",
                        background_duration=dur,
                        n_paired_snr=len(idx),
                        pearson_r=pr,
                        spearman_rho=sr,
                        reference_only_valid=int(
                            (a.SNR_status.eq("ok") & ~b.SNR_status.eq("ok")).sum()
                        ),
                        alternative_only_valid=int(
                            (~a.SNR_status.eq("ok") & b.SNR_status.eq("ok")).sum()
                        ),
                        median_delta_dB=float(np.median(y - x)) if len(idx) else np.nan,
                        median_absolute_delta_dB=float(np.median(np.abs(y - x)))
                        if len(idx)
                        else np.nan,
                        p95_absolute_delta_dB=float(np.percentile(np.abs(y - x), 95))
                        if len(idx)
                        else np.nan,
                        fraction_changed_5db_bin=float(np.mean(np.floor(x / 5) != np.floor(y / 5)))
                        if len(idx)
                        else np.nan,
                    )
                )
    return pd.DataFrame(rows)


def run(source, output):
    output.mkdir(exist_ok=True, parents=True)
    primary, sensitivity = [], []
    for ds, group in recordings(source).groupby("dataset", sort=False):
        offset = 0
        for r in group.itertuples():
            audio = source / r.audio
            labels = read_annotations(source / r.annotations)
            blocked = blocked_intervals(labels)
            intervals = build_intervals(labels, sf.info(audio).frames, offset)
            offset += len(intervals)
            rows, variants = recording_snr(audio, ds, intervals, blocked)
            primary.extend(rows)
            sensitivity.extend(variants)
    pd.DataFrame(primary).to_csv(output / "snr.csv", index=False)
    frame = pd.DataFrame(sensitivity)
    frame.to_csv(output / "snr_sensitivity.csv", index=False)
    data = frame.rename(
        columns={"band": "analysis_band", "seconds": "background_duration", "parent_id": "event_id"}
    )
    correlations(data).to_csv(output / "snr_correlations.csv", index=False)
    frame.groupby(["dataset", "band", "seconds"]).SNR_dB.agg(
        ["count", "median", "mean", "std"]
    ).to_csv(output / "snr_sensitivity_summary.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("results", type=Path)
    args = p.parse_args()
    run(args.source, args.results)
