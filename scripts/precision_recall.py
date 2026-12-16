import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from dataset_config import ARCHITECTURE_TEST, DATASETS, TESTS
from experiment import PLAN, CONDITIONS, FOLD_IDS


def counts(frame, model, fold, condition, dataset):
    probability = frame.whistle_probability.to_numpy(dtype=float)
    label = frame.class_label.to_numpy(dtype=int)
    order = np.argsort(probability, kind="mergesort")[::-1]
    scores = probability[order]
    positive = label[order] == 1
    last = np.r_[np.flatnonzero(np.diff(scores)), len(scores) - 1]
    tp = np.cumsum(positive, dtype=np.int64)[last][::-1]
    fp = (last + 1 - np.cumsum(positive, dtype=np.int64)[last])[::-1]
    thresholds = scores[last][::-1]
    result = pd.DataFrame(
        {
            "model": model,
            "fold": fold,
            "condition": condition,
            "dataset": dataset,
            "curve_order": np.arange(len(tp) + 1),
            "threshold": np.r_[thresholds, np.nan],
            "tp": np.r_[tp, 0],
            "fp": np.r_[fp, 0],
            "n_positive": int(positive.sum()),
            "n_samples": len(label),
        }
    )
    result["recall"] = result.tp / result.n_positive
    return result


def interpolate_counts(group, grid):
    real = group[group.threshold.notna()].sort_values("curve_order")
    assert ((real.tp + real.fp) > 0).all()
    r_desc = real.recall.to_numpy()
    assert np.all(np.diff(r_desc) <= 0)
    r = r_desc[::-1]
    tp = real.tp.to_numpy(dtype=float)[::-1]
    fp = real.fp.to_numpy(dtype=float)[::-1]
    threshold = real.threshold.to_numpy()[::-1]
    order = real.curve_order.to_numpy()[::-1]
    starts = np.r_[0, np.flatnonzero(np.diff(r)) + 1]
    ends = np.r_[starts[1:], len(r)]
    unique = r[starts]
    best = np.array([a + np.argmin(fp[a:b]) for a, b in zip(starts, ends)])
    position = np.searchsorted(r, grid, side="left")
    supported = (grid >= r[0]) & (grid <= r[-1])
    exact = supported & (r[np.minimum(position, len(r) - 1)] == grid)
    between = supported & ~exact
    lower = np.full(len(grid), -1, dtype=np.int64)
    upper = lower.copy()
    exact_index = np.searchsorted(unique, grid[exact])
    lower[exact] = best[exact_index]
    upper[exact] = lower[exact]
    lower[between] = position[between] - 1
    upper[between] = position[between]
    alpha = np.full(len(grid), np.nan)
    alpha[exact] = 0.0
    alpha[between] = (grid[between] - r[lower[between]]) / (r[upper[between]] - r[lower[between]])
    interpolated_tp = np.full(len(grid), np.nan)
    interpolated_fp = np.full(len(grid), np.nan)
    for source, destination in [(tp, interpolated_tp), (fp, interpolated_fp)]:
        destination[supported] = source[lower[supported]] + alpha[supported] * (
            source[upper[supported]] - source[lower[supported]]
        )
    precision = interpolated_tp / (interpolated_tp + interpolated_fp)
    n_positive = int(group.n_positive.iloc[0])
    np.testing.assert_allclose(
        interpolated_tp[supported] / n_positive, grid[supported], rtol=0, atol=2e-15
    )
    assert np.all(np.abs(order[upper[between]] - order[lower[between]]) == 1)
    assert np.all((alpha[between] > 0) & (alpha[between] < 1))
    np.testing.assert_allclose(
        precision[exact], (tp[best] / (tp[best] + fp[best]))[exact_index], rtol=0, atol=2e-15
    )
    assert not np.isfinite(precision[~supported]).any()
    values = dict(
        recall=grid,
        precision=precision,
        tp_interpolated=interpolated_tp,
        fp_interpolated=interpolated_fp,
        interpolation_fraction=alpha,
        method=np.where(
            exact,
            "exact_recall_max_precision",
            np.where(
                between, "adjacent_threshold_count_interpolation", "unsupported_no_extrapolation"
            ),
        ),
    )
    for label, source in [
        ("endpoint1_curve_order", order),
        ("endpoint2_curve_order", order),
        ("endpoint1_threshold", threshold),
        ("endpoint2_threshold", threshold),
        ("endpoint1_tp", tp),
        ("endpoint2_tp", tp),
        ("endpoint1_fp", fp),
        ("endpoint2_fp", fp),
    ]:
        result = np.full(len(grid), np.nan)
        index = lower if label.startswith("endpoint1") else upper
        result[supported] = source[index[supported]]
        values[label] = result
    return pd.DataFrame(values)


def curves(groups):
    all_folds, all_means = [], []
    for dataset in DATASETS:
        ds_group = groups[groups.dataset == dataset]
        grid = np.unique(ds_group.loc[ds_group.recall > 0, "recall"].to_numpy())
        for condition in CONDITIONS:
            fold_frames = []
            for fold in FOLD_IDS:
                g = ds_group[(ds_group.condition == condition) & (ds_group.fold == fold)]
                assert g.model.nunique() == 1
                frame = interpolate_counts(g, grid)
                for column, value in [
                    ("dataset", dataset),
                    ("condition", condition),
                    ("fold", fold),
                    ("model", g.model.iloc[0]),
                ]:
                    frame[column] = value
                frame["n_positive"] = int(g.n_positive.iloc[0])
                fold_frames.append(frame)
                all_folds.append(frame)
            matrix = np.stack([frame.precision.to_numpy() for frame in fold_frames])
            n_folds = np.isfinite(matrix).sum(axis=0)
            averaged = matrix.mean(axis=0)
            assert np.array_equal(np.isfinite(averaged), n_folds == len(FOLD_IDS))
            all_means.append(
                pd.DataFrame(
                    dict(
                        dataset=dataset,
                        condition=condition,
                        recall=grid,
                        mean_precision=averaged,
                        n_folds_defined=n_folds,
                    )
                )
            )
    by_fold = pd.concat(all_folds, ignore_index=True)
    mean = pd.concat(all_means, ignore_index=True)
    return by_fold, mean


ROLES = ["validation", *TESTS.values()]
NAMES = ["No noise reduction", "Gaussian filtering", "Spectral subtraction", "Spectral gating"]
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
STEM = "Figure_preprocessing_pr_CV_mean"


def plot(mean, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.transforms import ScaledTranslation

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.labelsize": 10,
            "axes.linewidth": 0.7,
            "legend.fontsize": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
            "path.simplify": False,
        }
    )
    width = max(8.4, 2.8 * len(DATASETS))
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(width, 3.75), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.255, top=0.815, wspace=0.16)
    texts = []
    for index, (ax, dataset, role) in enumerate(zip(axes, DATASETS, ROLES)):
        letter = chr(ord("a") + index)
        for condition, color in zip(CONDITIONS, COLORS):
            group = mean[(mean.dataset == dataset) & (mean.condition == condition)].sort_values(
                "recall"
            )
            line = ax.plot(group.recall, group.mean_precision, color=color, lw=1, ls="-")[0]
            np.testing.assert_array_equal(line.get_xdata(), group.recall)
            np.testing.assert_array_equal(line.get_ydata(), group.mean_precision)
        ax.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02), xlabel="Recall")
        ax.set_xticks(np.arange(0, 1.01, 0.2))
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.tick_params(direction="out", labelsize=8, length=3, width=0.6)
        for content, dx, dy in [("(" + letter + ")", 0, 19), (dataset, 16, 19), (role, 16, 7)]:
            transform = ax.transAxes + ScaledTranslation(dx / 72, dy / 72, fig.dpi_scale_trans)
            texts.append(
                ax.text(0, 1, content, transform=transform, fontsize=9, ha="left", va="baseline")
            )
        ax.set_box_aspect(1)
        ax.spines[:].set_visible(True)
        assert len(ax.lines) == 4 and len(ax.collections) == 0
    axes[0].set_ylabel("Precision")
    handles = [Line2D([], [], color=color, lw=1, label=name) for name, color in zip(NAMES, COLORS)]
    legend = fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.52, 0.035),
        ncol=4,
        frameon=False,
        fontsize=8,
        columnspacing=1.0,
        handlelength=1.7,
    )
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    canvas = fig.bbox
    for ax in axes:
        box = ax.get_window_extent(renderer)
        assert abs(box.width - box.height) < 1e-7
        assert all(spine.get_visible() for spine in ax.spines.values())
    for index in range(len(axes)):
        assert (
            abs(
                texts[index * 3 + 1].get_window_extent(renderer).x0
                - texts[index * 3 + 2].get_window_extent(renderer).x0
            )
            < 1e-8
        )
    for artist in texts + [legend]:
        box = artist.get_window_extent(renderer)
        assert canvas.contains(box.x0, box.y0) and canvas.contains(box.x1, box.y1)
    target = output / (STEM + ".pdf")
    if not target.exists():
        fig.savefig(target)
    plt.close(fig)


def aggregate(output):
    primary = PLAN[PLAN.model_name.eq("resnet18")]
    stats = pd.concat(
        [pd.read_csv(output / mid / "classification.csv", dtype={"dataset": str})
         for mid in primary.model_id]
    )
    stats.groupby(["dataset", "condition"])[
        [
            "positive_precision",
            "positive_recall",
            "positive_f1",
            "negative_precision",
            "negative_recall",
            "negative_f1",
            "accuracy",
            "macro_f1",
            "weighted_f1",
            "TN",
            "FP",
            "FN",
            "TP",
        ]
    ].agg(["mean", "std"]).to_csv(output / "classification_summary.csv")
    rows = []
    for r in primary.itertuples():
        for dataset in DATASETS:
            frame = pd.read_csv(
                output / r.model_id / (dataset.lower() + "_predictions.csv"),
                float_precision="round_trip",
            )
            rows.append(counts(frame, r.model_id, r.fold, r.condition, dataset))
    by_fold, mean = curves(pd.concat(rows, ignore_index=True))
    by_fold.to_csv(output / "pr_folds.csv", index=False)
    mean.to_csv(output / "mean_pr_curves.csv", index=False)
    plot(mean, output)
    files = [
        output / mid / "precision_one_metrics.csv"
        for mid in PLAN[PLAN.condition.eq("gating")].model_id
    ]
    if ARCHITECTURE_TEST is not None and all(f.exists() for f in files):
        scores = pd.concat([pd.read_csv(f) for f in files])
        scores.to_csv(output / "architecture_folds.csv", index=False)
        scores.groupby("architecture").recall_precision_one.agg(
            ["count", "mean", "std", "min", "max"]
        ).to_csv(output / "architecture_summary.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    aggregate(parser.parse_args().results)
