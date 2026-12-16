import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.optimize import linear_sum_assignment
from scipy.stats import beta

from dataset_config import test_datasets
from experiment import PLAN
from spectrogram import CALIBRATION, DW, read_annotations, recordings

STEP_SAMPLES, WIDTH_SAMPLES = 8192, 57344
MIN_IOU = 0.1
FPH = "false-positive_events_per_hour"
METHOD = "segment_extent"
KEYS = [
    "total_annotated_events",
    "total_predicted_events",
    "matched_annotated_events",
    "unmatched_annotated_events",
    "unmatched_predicted_events",
    "event_recall",
    "event_precision",
    "event_F1",
    "false-positive_events_per_hour",
    "evaluated_duration_seconds",
]


@dataclass
class Events:
    wav: np.ndarray
    ids: np.ndarray
    times: np.ndarray

    def __len__(self):
        return len(self.times)

    @property
    def durations(self):
        return self.times[:, 1] - self.times[:, 0]


def concatenate(parts):
    return Events(
        np.concatenate([p.wav for p in parts]),
        np.concatenate([p.ids for p in parts]),
        np.concatenate([p.times for p in parts]),
    )


def interval_union_duration(trace):
    intervals = trace[["spec_time_start", "spec_time_end"]].to_numpy()
    assert (intervals[:, 1] >= intervals[:, 0]).all()
    start, end = intervals[0]
    total = 0.0
    for a, b in intervals[1:]:
        if a <= end:
            end = max(end, b)
        else:
            total += end - start
            start, end = a, b
    return float(total + end - start)


def common_t_norm(annotations, predictions):
    durations = np.concatenate([p.durations for p in annotations + predictions])
    assert (durations >= 0).all()
    nonzero = durations[durations > 0]
    return float(np.median(nonzero)) if len(nonzero) else 1.0


def matrices(annotations, predictions, t_norm):
    a, p = annotations.times, predictions.times
    inter = np.maximum(
        0, np.minimum(a[:, None, 1], p[None, :, 1]) - np.maximum(a[:, None, 0], p[None, :, 0])
    )
    union = annotations.durations[:, None] + predictions.durations[None, :] - inter
    iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    distance = np.abs(a.mean(axis=1)[:, None] - p.mean(axis=1)[None, :])
    cost = (1.0 - iou) + 0.2 * (distance / max(t_norm, 1e-9))
    return cost, iou


def match(annotations, predictions, t_norm, filewise=True):
    if filewise:
        assert len(np.unique(annotations.wav)) <= 1
        assert len(np.unique(predictions.wav)) <= 1
        if len(annotations) and len(predictions):
            assert annotations.wav[0] == predictions.wav[0]
    cost, iou = matrices(annotations, predictions, t_norm)
    ai, pi = linear_sum_assignment(cost)
    keep = iou[ai, pi] >= MIN_IOU
    ai, pi = ai[keep], pi[keep]
    assert len(set(ai)) == len(ai) and len(set(pi)) == len(pi)
    pairs = pd.DataFrame(
        dict(
            annotation_wav_file_id=annotations.wav[ai],
            prediction_wav_file_id=predictions.wav[pi],
            annotation_event_id=annotations.ids[ai],
            predicted_event_id=predictions.ids[pi],
            annotation_start_seconds=annotations.times[ai, 0],
            annotation_end_seconds=annotations.times[ai, 1],
            prediction_start_seconds=predictions.times[pi, 0],
            prediction_end_seconds=predictions.times[pi, 1],
            iou=iou[ai, pi],
            shared_t_norm_seconds=t_norm,
        )
    )
    pairs["onset_error_seconds"] = pairs.prediction_start_seconds - pairs.annotation_start_seconds
    pairs["offset_error_seconds"] = pairs.prediction_end_seconds - pairs.annotation_end_seconds
    if filewise:
        assert (pairs.annotation_wav_file_id == pairs.prediction_wav_file_id).all()
    return pairs


def metrics(annotations, predictions, pairs, duration, threshold, t_norm, timing=False):
    count = len(pairs)
    row = dict(
        threshold=threshold,
        total_annotated_events=len(annotations),
        total_predicted_events=len(predictions),
        matched_annotated_events=count,
        unmatched_annotated_events=len(annotations) - count,
        matched_predicted_events=count,
        unmatched_predicted_events=len(predictions) - count,
        event_recall=count / len(annotations),
        evaluated_duration_seconds=duration,
        evaluated_duration_hours=duration / 3600,
        shared_t_norm_seconds=t_norm,
        cross_file_matched_pairs=int(
            (pairs.annotation_wav_file_id != pairs.prediction_wav_file_id).sum()
        ),
    )
    row[FPH] = row["unmatched_predicted_events"] / row["evaluated_duration_hours"]
    if timing:
        for boundary in ("onset", "offset"):
            signed = pairs[f"{boundary}_error_seconds"].to_numpy()
            absolute = np.abs(signed)
            for name, value in [
                ("mean", np.mean(absolute)),
                ("median", np.median(absolute)),
                ("p95", np.percentile(absolute, 95)),
            ]:
                row[f"{boundary}_absolute_error_{name}_seconds"] = float(value)
            row[f"{boundary}_early_count"] = int((signed < 0).sum())
            row[f"{boundary}_late_count"] = int((signed > 0).sum())
            row[f"{boundary}_equal_count"] = int((signed == 0).sum())
    return row


def averaged_series(trace, sample_rate):
    step = STEP_SAMPLES / sample_rate
    p = trace.prob_1.to_numpy(dtype=float)
    n = len(p)
    count = np.zeros(n + 6, dtype=np.int64)
    mean, m2 = np.zeros(n + 6), np.zeros(n + 6)
    for lag in range(7):
        s = slice(lag, lag + n)
        count[s] += 1
        delta = p - mean[s]
        mean[s] += delta / count[s]
        m2[s] += delta * (p - mean[s])
    sd = np.full(n + 6, np.nan)
    use = count > 1
    sd[use] = np.sqrt(np.maximum(m2[use], 0) / (count[use] - 1))
    index = np.arange(n + 6)
    return pd.DataFrame(
        dict(
            bin_index=index,
            start_seconds=index * step,
            end_seconds=(index + 1) * step,
            n_predictions=count,
            mean_probability=mean,
            sample_standard_deviation=sd,
            available_after_audio_seconds=(np.minimum(index, n - 1) * STEP_SAMPLES + WIDTH_SAMPLES)
            / sample_rate,
        )
    )


def run_indices(score, threshold):
    delta = np.diff(np.r_[0, np.asarray(score >= threshold, dtype=np.int8), 0])
    return np.flatnonzero(delta == 1), np.flatnonzero(delta == -1)


def events_from_runs(starts, stops, recording, method, sample_rate):
    step = STEP_SAMPLES / sample_rate
    left = starts * step
    right = (
        ((stops - 1) * STEP_SAMPLES + WIDTH_SAMPLES) / sample_rate
        if method == "segment_extent"
        else stops * step
    )
    times = np.column_stack([left, right])
    assert (times[:, 1] > times[:, 0]).all()
    return Events(
        np.full(len(starts), recording + ".wav"),
        np.array([f"{recording}:{method}:bin_{i}" for i in starts]),
        times,
    )


def evaluate(records, predictions, threshold, timing=True):
    anns = [r["ann"] for r in records]
    norm = common_t_norm(anns, predictions)
    pairs = pd.concat(
        [match(a, p, norm, filewise=True) for a, p in zip(anns, predictions)], ignore_index=True
    )
    row = metrics(
        concatenate(anns),
        concatenate(predictions),
        pairs,
        sum(r["duration"] for r in records),
        threshold,
        norm,
        timing and len(pairs) > 0,
    )
    if timing and not len(pairs):
        for boundary in ("onset", "offset"):
            for stat in ("mean", "median", "p95"):
                row[f"{boundary}_absolute_error_{stat}_seconds"] = np.nan
            for sign in ("early", "late", "equal"):
                row[f"{boundary}_{sign}_count"] = 0
    for boundary in ("onset", "offset"):
        signed = pairs[f"{boundary}_error_seconds"].to_numpy()
        row[f"{boundary}_signed_error_mean_seconds"] = (
            float(signed.mean()) if len(signed) else np.nan
        )
        row[f"{boundary}_signed_error_median_seconds"] = (
            float(np.median(signed)) if len(signed) else np.nan
        )
    count = row["matched_predicted_events"]
    npred = row["total_predicted_events"]
    row["event_precision"] = count / npred if npred else np.nan
    row["event_F1"] = 2 * count / (npred + row["total_annotated_events"])
    assert row["cross_file_matched_pairs"] == 0
    return row, pairs


def masked_scores(trace, raw, cfg, rec):
    stft = cfg["stft"]
    hop, width, fft = (stft[k] for k in ("hop", "width", "n_fft"))
    start = trace.spec_index_start.to_numpy(dtype=np.int64)
    stop = trace.spec_index_end.to_numpy(dtype=np.int64)
    assert np.array_equal(start, np.arange(len(start)) * stft["stride"])
    assert np.array_equal(stop, start + width - 1)
    frames = rec["frames"]
    left = np.maximum(0, start * hop - fft // 2)
    right = np.minimum(frames, np.maximum(stop * hop + fft // 2, (stop + 1) * hop))
    cal = raw.loc[raw.LABEL.eq(CALIBRATION), ["FRAME", "DURATION"]].to_numpy(dtype=np.int64)
    dw = raw.loc[raw.LABEL.eq(DW), ["FRAME", "DURATION"]].to_numpy(dtype=np.int64)
    ok = np.ones(len(start), dtype=bool)
    for a, length in cal:
        b = a + length
        assert 0 <= a < b <= frames
        if np.any((dw[:, 0] < b) & (a < dw[:, 0] + dw[:, 1])):
            raise ValueError(f"DW annotation overlaps calibration: {rec['recording_id']} {a}:{b}")
        ok &= (left >= b) | (right <= a)
    p = trace.prob_1.to_numpy(dtype=float, copy=True)
    assert np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all()
    p[~ok] = -np.inf
    return p, ok


def require_disjoint(times, sr, calibration):
    spans = np.rint(times * sr).astype(np.int64)
    for a, b in calibration:
        if np.any((spans[:, 0] < b) & (a < spans[:, 1])):
            raise ValueError("Predicted event crosses a calibration interval")


def duration_summary(events, model):
    rows = []
    for method, col in [
        ("threshold_0.597s", "duration_group"),
        ("quartiles", "duration_quartile_group"),
    ]:
        for group, g in events.groupby(col, sort=True):
            n, k = len(g), int(g.detected.sum())
            lo = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
            hi = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
            rows.append(
                dict(
                    **model,
                    dataset=g.dataset.iloc[0],
                    grouping_method=method,
                    group=group,
                    n_events=n,
                    n_matched=k,
                    event_recall=k / n,
                    ci95_lower=lo,
                    ci95_upper=hi,
                )
            )
    return rows


def make_record(rid, frames, raw, cohort, trace, sample_rate):
    rec = {
        "sample_rate": sample_rate,
        "config": {"recording_id": rid},
        "trace": trace,
        "cohort": cohort,
        "ann": Events(
            np.full(len(cohort), rid),
            cohort.event_id.to_numpy(),
            cohort[["onset", "offset"]].to_numpy(),
        ),
        "duration": interval_union_duration(trace),
    }
    cal = [
        (int(x.FRAME), int(x.FRAME + x.DURATION))
        for x in raw.loc[raw.LABEL.eq(CALIBRATION)].itertuples()
    ]
    assert all(e <= l for (_, e), (l, _) in zip(sorted(cal), sorted(cal)[1:]))
    for start, end in cal:
        assert not np.any(
            (rec["ann"].times[:, 0] < end / sample_rate) & (start / sample_rate < rec["ann"].times[:, 1])
        )
    saved = rec["trace"]
    bounds = (saved.spec_time_start.min(), saved.spec_time_end.max())
    assert np.isclose(rec["duration"], bounds[1] - bounds[0]) and all(
        bounds[0] <= l / sample_rate < e / sample_rate <= bounds[1] for l, e in cal
    )
    scores, ok = masked_scores(
        saved,
        raw,
        {"stft": {"hop": 256, "width": 224, "n_fft": 2048, "stride": 32}},
        {"frames": frames, "recording_id": rid},
    )
    rec["cal"], rec["ok"], rec["scores"] = cal, ok, scores
    rec["original_duration"] = rec["duration"]
    rec["duration"] -= sum(e - l for l, e in cal) / sample_rate
    return rec


def predictions(records, t, mask=True):
    ps, key = [], []
    for r in records:
        s = r["scores"] if mask else r["trace"].prob_1.to_numpy()
        a, b = run_indices(s, t)
        x = events_from_runs(a, b, r["config"]["recording_id"], METHOD, r["sample_rate"])
        x.wav = np.full(len(x), r["ann"].wav[0])
        if mask:
            require_disjoint(x.times, r["sample_rate"], r["cal"])
        ps.append(x)
        key.extend([a.tobytes(), b.tobytes()])
    return ps, tuple(key)


def pamguard(r, tab):
    keep = np.ones(len(tab), dtype=bool)
    if r["cal"] and len(tab):
        overlap = []
        for slices in tab.slice_numbers:
            starts = np.asarray(json.loads(slices), dtype=np.int64) * 512
            overlap.append(any(np.any((starts < e) & (starts + 1024 > l)) for l, e in r["cal"]))
        keep = ~np.array(overlap)
    tab = tab.loc[keep]
    x = Events(
        np.full(len(tab), r["ann"].wav[0]),
        tab.predicted_event_id.to_numpy(),
        tab[["predicted_start_seconds", "predicted_end_seconds"]].to_numpy(),
    )
    require_disjoint(x.times, r["sample_rate"], r["cal"])
    return x


def run(source, results, fixed, contours):
    dataset_files = recordings(source)
    cohort = pd.read_csv(
        source / "events.csv",
        dtype={"dataset": str, "recording": str, "event_id": str},
        float_precision="round_trip",
    )
    allrows, durations, matches, scores, refs = [], [], [], [], []
    plan = PLAN[PLAN.model_name.eq("resnet18") & PLAN.condition.eq("gating")]
    selected = test_datasets(dataset_files.dataset)
    for ds, files in dataset_files[dataset_files.dataset.isin(selected)].groupby("dataset"):
        labels = cohort[cohort.dataset.eq(ds)].copy()
        assert labels.event_id.is_unique
        labels["duration"] = labels.offset - labels.onset
        labels["duration_group"] = np.where(labels.duration < 0.597, "short", "long")
        labels["duration_quartile_group"] = pd.qcut(labels.duration, 4, labels=False)
        for model_row in plan.itertuples():
            model = model_row.model_id
            rr = []
            for r in files.itertuples():
                trace = pd.read_csv(
                    results / model / "traces" / ds / (r.recording + ".csv"),
                    float_precision="round_trip",
                )
                raw = read_annotations(source / r.annotations)
                part = labels[labels.recording.eq(r.recording)]
                assert len(part)
                info = sf.info(source / r.audio)
                rr.append(make_record(r.recording, info.frames, raw, part, trace, info.samplerate))
            assert sum(len(r["ann"]) for r in rr) == len(labels)
            if contours is not None and model_row.fold == 1:
                ps = [
                    pamguard(
                        r,
                        contours[
                            (contours.dataset == ds)
                            & (contours.recording == r["config"]["recording_id"])
                        ],
                    )
                    for r in rr
                ]
                vals, _ = evaluate(rr, ps, np.nan)
                refs.append(dict(dataset=ds, **vals))
            cache = {}
            for k in [950] if fixed else range(1001):
                t = k / 1000
                ps, key = predictions(rr, t)
                if key not in cache or k == 950:
                    met, pairs = evaluate(rr, ps, t, timing=k == 950)
                    cache[key] = {f: met[f] for f in KEYS}
                allrows.append(dict(model_id=model, dataset=ds, threshold=t, **cache[key]))
                if k == 950:
                    matches.append(pairs.assign(model_id=model, dataset=ds))
                    scores.append(dict(model_id=model, dataset=ds, **met))
                    detected = labels.assign(
                        detected=labels.event_id.isin(pairs.annotation_event_id).astype(int)
                    )
                    durations.extend(
                        duration_summary(detected, dict(model_id=model, fold=model_row.fold))
                    )
    if refs:
        pd.DataFrame(refs).to_csv(results / "pamguard_metrics.csv", index=False)
    pd.DataFrame(scores).to_csv(results / "event_metrics.csv", index=False)
    pd.concat(matches).to_csv(results / "event_matches.csv", index=False)
    pd.DataFrame(durations).to_csv(results / "event_duration.csv", index=False)
    if fixed:
        return
    sweep = pd.DataFrame(allrows)
    sweep.to_csv(results / "event_thresholds.csv", index=False)
    sweep.groupby(["dataset", "threshold"])[KEYS].agg(["mean", "std"]).to_csv(
        results / "event_summary.csv"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--fixed", action="store_true")
    parser.add_argument("--contours", type=Path)
    args = parser.parse_args()
    detections = pd.read_csv(args.contours, dtype={"dataset": str, "recording": str}) if args.contours else None
    run(args.source, args.results, args.fixed, detections)
