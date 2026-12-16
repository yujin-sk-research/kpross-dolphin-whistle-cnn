import itertools

import numpy as np
import pandas as pd
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import scale_cam_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from classify import images
from dataset_config import DATASETS, SETTINGS
from experiment import PLAN, CONDITIONS, options, restore, segments

FFT, HOP, STRIDE, HEIGHT, WIDTH = 2048, 256, 32, 1025, 224
MASK = ["mask_row_start", "mask_row_end", "mask_column_start", "mask_column_end"]


def box_indices(start_frame, index, begin, end, low, high, sample_rate):
    times = (int(start_frame) + (int(index) * STRIDE + np.arange(WIDTH)) * HOP) / sample_rate
    frequencies = np.fft.rfftfreq(FFT, 1 / sample_rate)[::-1]
    tc = np.flatnonzero((times >= begin - 5e-10) & (times <= end + 5e-10))
    fr = np.flatnonzero((frequencies >= low) & (frequencies <= high))
    if not len(tc) or not len(fr):
        return 0, 0, 0, 0, 0.0
    assert np.all(np.diff(tc) == 1) and np.all(np.diff(fr) == 1)
    return (
        int(fr[0]),
        int(fr[-1] + 1),
        int(tc[0]),
        int(tc[-1] + 1),
        len(fr) * len(tc) / (HEIGHT * WIDTH),
    )


def metrics(cam, row):
    assert cam.shape == (HEIGHT, WIDTH) and np.isfinite(cam).all() and (cam >= 0).all()
    total = float(cam.sum(dtype=np.float64))
    q = float(row.box_area_fraction)
    if total == 0:
        return total, np.nan, np.nan, "zero_gradcam_sum"
    mass = float(
        cam[
            int(row.mask_row_start) : int(row.mask_row_end),
            int(row.mask_column_start) : int(row.mask_column_end),
        ].sum(dtype=np.float64)
    )
    a = mass / total
    assert -1e-12 <= a <= 1 + 1e-12
    return total, a, a / q if q > 0 else np.nan, "" if q > 0 else "zero_box_area"


class CapturedGradCAM(GradCAM):
    def get_cam_image(
        self, input_tensor, target_layer, targets, activations, grads, eigen_smooth=False
    ):
        assert activations.shape[1:] == (512, 33, 7)
        value = super().get_cam_image(
            input_tensor, target_layer, targets, activations, grads, eigen_smooth
        )
        self.native = np.maximum(value, 0).astype(np.float32)
        return value


def attach_boxes(frame, boxes, dataset, root):
    keys = ["parent_id", "segment_index"]
    dw = frame.loc[frame.class_label.eq(1)].copy()
    bounds = boxes.loc[boxes.dataset.eq(dataset)]
    if set(MASK).issubset(bounds):
        dw = dw.merge(bounds[keys + MASK], on=keys, how="left", validate="one_to_one")
        if dw[MASK].isna().any().any():
            raise ValueError("Missing mask")
        dw["box_area_fraction"] = (
            (dw.mask_row_end - dw.mask_row_start)
            * (dw.mask_column_end - dw.mask_column_start)
            / (HEIGHT * WIDTH)
        )
    else:
        if "sample_rate" not in bounds:
            path = root / dataset / "parents.csv"
            if path.is_file():
                rates = pd.read_csv(path, usecols=["parent_id", "sample_rate"])
                bounds = bounds.merge(rates, on="parent_id", how="left", validate="one_to_one")
            else:
                bounds = bounds.assign(sample_rate=SETTINGS.get("sample_rate"))
        dw = dw.merge(bounds, on="parent_id", how="left", validate="many_to_one")
        if dw.sample_rate.isna().any() or dw.sample_rate.le(0).any():
            raise ValueError(f"Missing or invalid sample_rate for {dataset}")
        dw[MASK + ["box_area_fraction"]] = np.array(
            [
                box_indices(
                    r.parent_start_frame, r.segment_index, r.begin, r.end, r.low_freq, r.high_freq,
                    r.sample_rate
                )
                for r in dw.itertuples()
            ]
        )
    return dw.assign(dataset=dataset)


def measure(model, root, frame, folder, model_id, fold, condition, dataset):
    rows = list(frame.itertuples(index=False))
    results = []
    native_store = np.lib.format.open_memmap(
        folder / (dataset + "_native.npy"), mode="w+", dtype=np.float32, shape=(len(rows), 33, 7)
    )
    with CapturedGradCAM(model=model, target_layers=[model.layer4[-1]]) as cam:
        for start in range(0, len(rows), 4):
            rr = rows[start : start + 4]
            x = images(root, [r.relative_path for r in rr])
            maps = cam(
                input_tensor=x,
                targets=[ClassifierOutputTarget(1) for _ in rr],
                aug_smooth=False,
                eigen_smooth=False,
            )
            native = cam.native.copy()
            reconstructed = scale_cam_image(scale_cam_image(native, (224, 1025)))
            assert np.array_equal(maps, reconstructed), "CAM normalization changed"
            native_store[start : start + len(rr)] = native
            for row, value in zip(rr, maps):
                total, a, e, reason = metrics(value, row)
                results.append(
                    dict(
                        model_id=model_id,
                        fold=fold,
                        condition=condition,
                        dataset=row.dataset,
                        parent_id=row.parent_id,
                        segment_index=row.segment_index,
                        A=a,
                        E=e,
                        gradcam_sum=total,
                        box_area_fraction=row.box_area_fraction,
                        undefined_reason=reason,
                    )
                )
            cam.outputs = None
            cam.activations_and_grads.activations = []
            cam.activations_and_grads.gradients = []
            if start % 1024 == 0:
                print("GRADCAM", model_id, start, len(rows), flush=True)
    native_store.flush()
    segments = pd.DataFrame(results)
    segments.to_csv(folder / (dataset + "_cam_segments.csv"), index=False, float_format="%.17g")
    events = (
        segments.groupby(
            ["model_id", "fold", "condition", "dataset", "parent_id"], sort=True, dropna=False
        )
        .agg(
            A=("A", "mean"),
            E=("E", "mean"),
            n_segments=("A", "size"),
            n_defined_segments=("A", "count"),
        )
        .reset_index()
    )
    events["n_undefined_segments"] = events.n_segments - events.n_defined_segments
    return events


def summarize(events, output):
    fold = (
        events.groupby(["dataset", "condition", "fold", "model_id"], sort=False)
        .agg(
            A=("A", "mean"),
            E=("E", "mean"),
            n_parent_events=("parent_id", "size"),
            n_defined_events=("A", "count"),
            n_segments=("n_segments", "sum"),
            n_defined_segments=("n_defined_segments", "sum"),
            n_undefined_segments=("n_undefined_segments", "sum"),
            n_all_undefined_events=("n_defined_segments", lambda s: int(s.eq(0).sum())),
            n_partial_undefined_events=("n_undefined_segments", lambda s: 0),
        )
        .reset_index()
    )
    for i, r in fold.iterrows():
        f = events[events.dataset.eq(r.dataset) & events.model_id.eq(r.model_id)]
        fold.loc[i, "n_partial_undefined_events"] = int(
            (f.n_undefined_segments.gt(0) & f.n_defined_segments.gt(0)).sum()
        )
    fold["undefined_segment_reason"] = np.where(
        fold.n_undefined_segments.gt(0), "zero_gradcam_sum", ""
    )
    assert len(fold) == len(DATASETS) * PLAN.model_name.eq("resnet18").sum()
    fold.to_csv(output / "gradcam_folds.csv", index=False)
    fold.groupby(["dataset", "condition"])[["A", "E"]].agg(["mean", "std"]).to_csv(
        output / "gradcam_summary.csv"
    )
    pairs = []
    for (dataset, fold_id), f in events.groupby(["dataset", "fold"]):
        for first, second in itertools.combinations(CONDITIONS, 2):
            left = f[f.condition.eq(first)].set_index("parent_id", verify_integrity=True)
            right = f[f.condition.eq(second)].set_index("parent_id", verify_integrity=True)
            assert set(left.index) == set(right.index)
            right = right.reindex(left.index)
            valid = left.A.notna() & right.A.notna() & left.E.notna() & right.E.notna()
            common = left.index[valid]
            da, de = (
                right.loc[common, "A"] - left.loc[common, "A"],
                right.loc[common, "E"] - left.loc[common, "E"],
            )
            pairs.append(
                dict(
                    dataset=dataset,
                    fold=int(fold_id),
                    condition_reference=first,
                    condition_comparison=second,
                    model_reference=left.model_id.iloc[0],
                    model_comparison=right.model_id.iloc[0],
                    difference_direction=second + " minus " + first,
                    n_total_parents=len(left),
                    n_paired_defined=len(common),
                    n_excluded_undefined=int((~valid).sum()),
                    delta_A_mean=da.mean(),
                    delta_E_mean=de.mean(),
                    delta_A_median=da.median(),
                    delta_E_median=de.median(),
                )
            )
    pairs = pd.DataFrame(pairs)
    pairs.to_csv(output / "gradcam_pairs.csv", index=False)
    paired_summary = (
        pairs.groupby(["dataset", "condition_reference", "condition_comparison"], sort=False)
        .agg(
            delta_A_mean=("delta_A_mean", "mean"),
            delta_A_sample_SD=("delta_A_mean", "std"),
            delta_E_mean=("delta_E_mean", "mean"),
            delta_E_sample_SD=("delta_E_mean", "std"),
            n_folds=("fold", "size"),
            min_paired_parents=("n_paired_defined", "min"),
            max_paired_parents=("n_paired_defined", "max"),
        )
        .reset_index()
    )
    paired_summary.to_csv(output / "gradcam_paired_summary.csv", index=False)


if __name__ == "__main__":
    primary = PLAN[PLAN.model_name.eq("resnet18")]
    root, results, rows = options(primary)
    boxes = pd.read_csv(root / "boxes.csv", dtype={"dataset": str}, float_precision="round_trip")
    for row in rows:
        model = restore(results, row)
        folder = results / row.model_id
        parents = []
        for dataset in DATASETS:
            frame = attach_boxes(segments(root, dataset, row), boxes, dataset, root)
            parents.append(
                measure(model, root, frame, folder, row.model_id, row.fold, row.condition, dataset)
            )
        pd.concat(parents).to_csv(folder / "gradcam_parents.csv", index=False)
    paths = [results / mid / "gradcam_parents.csv" for mid in primary.model_id]
    if all(path.exists() for path in paths):
        summarize(pd.concat([pd.read_csv(path, dtype={"dataset": str}) for path in paths]), results)
