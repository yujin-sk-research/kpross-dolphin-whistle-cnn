import argparse
import collections
import json
from pathlib import Path
import struct

import numpy as np
import csv
import wave

from dataset_config import test_datasets

FFT, HOP = 1024, 512


def independently_count_chunks(path):
    with path.open("rb") as f:

        def number(fmt):
            n = struct.calcsize(fmt)
            return struct.unpack(fmt, f.read(n))[0]

        def utf():
            return f.read(number(">H")).decode("utf-8")

        declared = number(">i")
        assert number(">i") == -1
        version = number(">i")
        f.read(12)
        pg_version, branch = utf(), utf()
        f.read(24)
        module, name, stream = utf(), utf(), utf()
        extra = number(">i")
        f.read(extra)
        actual = f.tell()
        counts = collections.Counter()
        footer_position = None
        while f.tell() < path.stat().st_size:
            pos = f.tell()
            length, kind = struct.unpack(">ii", f.read(8))
            assert length >= 8 and pos + length <= path.stat().st_size
            counts[kind] += 1
            f.seek(pos + length)
            if kind == -2:
                footer_position = pos
                assert f.tell() == path.stat().st_size
        assert counts[-3] == 1 and counts[-4] == 1 and counts[-2] == 1
        assert set(counts) <= {-3, -4, -2, 2000}
    return dict(
        path=str(path),
        declared_header_length=declared,
        actual_header_length=actual,
        format=version,
        pamguard_version=pg_version,
        branch=branch,
        module_type=module,
        module_name=name,
        stream_name=stream,
        chunk_counts=dict(counts),
        footer_position=footer_position,
    )


def extract(source, binary):
    from types import SimpleNamespace
    import pypamguard

    detections = []
    with (source / "recordings.csv").open(encoding="utf-8-sig", newline="") as handle:
        files = [SimpleNamespace(**r) for r in csv.DictReader(handle)]
    selected = test_datasets(row.dataset for row in files)
    for row in files:
        if row.dataset not in selected:
            continue
        folder = binary / row.dataset / row.recording
        with wave.open(str(source / row.audio), "rb") as audio:
            sample_rate = audio.getframerate()
            meta = {
                "duration": audio.getnframes() / sample_rate,
                "dataset": row.dataset,
                "wav_id": row.recording,
            }
        pgdfs = sorted(folder.rglob("*_Contours_*.pgdf"))
        assert pgdfs, f"No Contours binary file: {folder}"
        source_origin = None
        job_rows = []
        for path in pgdfs:
            independent = independently_count_chunks(path)
            data = pypamguard.load_pamguard_binary_file(path)
            head = data.file_info.file_header
            foot = data.file_info.file_footer
            assert head.module_type == "WhistlesMoans" and head.stream_name == "Contours"
            assert foot is not None
            assert len(data.data) == independent["chunk_counts"].get(2000, 0)
            if source_origin is None:
                assert int(head.start_sample) == 0
                source_origin = int(head.data_date_raw)
            assert (
                abs((int(head.data_date_raw) - source_origin) - int(head.start_sample) * 1000 / sample_rate)
                < 1
            )
            for datum in data.data:
                slices = np.asarray(datum.slice_numbers, dtype=np.int64)
                ns = int(datum.n_slices)
                start_sample = int(datum.start_sample)
                duration_samples = int(datum.sample_duration)
                assert ns == len(slices) == len(datum.contour) and ns > 0
                assert np.all(np.diff(slices) > 0)
                assert start_sample == int(slices[0]) * HOP - 1
                expected_duration = int(slices[-1] - slices[0]) * HOP + FFT
                assert duration_samples == expected_duration
                millis_error = int(datum.millis) - source_origin - start_sample * 1000 / sample_rate
                assert abs(millis_error) < 1.0, (meta["wav_id"], datum.uid, millis_error)
                start, end = start_sample / sample_rate, (start_sample + expected_duration) / sample_rate
                assert 0 <= start < end <= meta["duration"], (meta["wav_id"], datum.uid, start, end)
                assert datum.channel_map.bits == 1
                row = dict(
                    dataset=meta["dataset"],
                    wav_id=meta["wav_id"],
                    uid=int(datum.uid),
                    start_sample=start_sample,
                    millis=int(datum.millis),
                    n_slices=ns,
                    slice_numbers=json.dumps(slices.tolist(), separators=(",", ":")),
                    contour=json.dumps(datum.contour.tolist(), separators=(",", ":")),
                    channel_map=int(datum.channel_map.bits),
                    amplitude=float(datum.amplitude),
                    predicted_start_seconds=start,
                    predicted_end_seconds=end,
                    sample_duration=duration_samples,
                    duration_from_slices_samples=expected_duration,
                    sample_origin_residual_samples=start_sample - int(slices[0]) * HOP,
                    millis_origin=source_origin,
                    millis_minus_sample_time_ms=millis_error,
                    recording=meta["wav_id"],
                    predicted_event_id=f"{meta['wav_id']}:pamguard_uid_{int(datum.uid)}",
                )
                job_rows.append(row)
        assert len({x["predicted_event_id"] for x in job_rows}) == len(job_rows)
        detections.extend(job_rows)
    return detections


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = extract(args.source, args.binary)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
