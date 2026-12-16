import argparse
from pathlib import Path
import statistics

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from dataset_config import DATASETS
from experiment import PLAN, CONDITIONS, FOLD_IDS


def median(values):
    values = list(values)
    if not values:
        return np.nan
    assert np.isfinite(values).all()
    a = float(statistics.median(values))
    assert a == float(np.median(values))
    return a


def mean_sd(values):
    values = [float(v) for v in values]
    assert len(values) == len(FOLD_IDS)
    defined = sum(np.isfinite(values))
    if defined != len(values):
        return np.nan, np.nan, defined
    a, b = statistics.mean(values), statistics.stdev(values)
    np.testing.assert_allclose(
        [a, b], [np.mean(values), np.std(values, ddof=1)], rtol=1e-14, atol=1e-14
    )
    return a, b, defined


def join_predictions(results, snr):
    frames = []
    for r in PLAN[PLAN.model_name.eq("resnet18")].itertuples():
        for ds in DATASETS:
            frame = pd.read_csv(
                results / r.model_id / (ds.lower() + "_predictions.csv"),
                float_precision="round_trip",
            )
            hits = frame[frame.class_label.eq(1)].groupby("parent_id").prediction_threshold095.max()
            frames.append(
                hits.rename("detected")
                .reset_index()
                .assign(dataset=ds, condition=r.condition, fold=r.fold)
            )
    joined = pd.concat(frames).merge(
        snr,
        on=["dataset", "condition", "parent_id"],
        validate="many_to_one",
        how="left",
        indicator=True,
    )
    if not joined._merge.eq("both").all():
        raise ValueError("Missing SNR rows")
    return joined


def summarize(joined, output):
    bins, comparisons, totals = [], [], []
    for ds, frame in joined.groupby("dataset"):
        wide = (
            frame[["parent_id", "condition", "SNR_dB"]]
            .drop_duplicates()
            .pivot(index="parent_id", columns="condition", values="SNR_dB")
        )
        cohort = set(wide.index[np.isfinite(wide[list(CONDITIONS)]).all(axis=1)])
        selected = frame[frame.parent_id.isin(cohort)]
        for condition in CONDITIONS[1:]:
            values = wide.loc[sorted(cohort)]
            totals.append(
                dict(
                    dataset=ds,
                    condition=condition,
                    n=len(cohort),
                    median_difference=median(values[condition] - values.raw),
                )
            )
        for fold, group in selected.groupby("fold"):
            decisions = group.pivot(index="parent_id", columns="condition", values="detected")
            assert decisions.notna().all().all()
            decisions = decisions.astype(bool)
            for cond, valid in group.groupby("condition"):
                assert valid.SNR_dB.ge(-40).all() and valid.SNR_dB.lt(35).all()
                for low in range(-40, 35, 5):
                    s = valid[valid.SNR_dB.ge(low) & valid.SNR_dB.lt(low + 5)]
                    n, k = len(s), int(s.detected.sum())
                    ci = binomtest(k, n).proportion_ci(0.95, method="exact") if n else None
                    bins.append(
                        dict(
                            dataset=ds,
                            condition=cond,
                            fold=fold,
                            SNR_lower_bound=low,
                            SNR_upper_bound=low + 5,
                            n=n,
                            number_detected=k,
                            recall=k / n if n else np.nan,
                            ci95_lower=ci.low if ci else np.nan,
                            ci95_upper=ci.high if ci else np.nan,
                        )
                    )
            raw = decisions.raw
            for condition in CONDITIONS[1:]:
                after = decisions[condition]
                masks = {"recovered": ~raw & after, "unrecovered": ~raw & ~after}
                losses = set(decisions.index[raw & ~after])
                delta = wide[condition] - wide.raw
                assert sum(int(m.sum()) for m in masks.values()) == int((~raw).sum())
                assert int(after.sum()) - int(raw.sum()) == int(masks["recovered"].sum()) - len(
                    losses
                )
                for group_name, mask in masks.items():
                    parents = decisions.index[mask]
                    med = median(delta.loc[parents])
                    comparisons.append(
                        dict(
                            dataset=ds,
                            condition=condition,
                            fold=fold,
                            group=group_name,
                            n=len(parents),
                            losses=len(losses),
                            median_difference=med,
                        )
                    )
    pd.DataFrame(totals).to_csv(output / "snr_differences.csv", index=False)
    table = pd.DataFrame(bins)
    table.to_csv(output / "snr_bins.csv", index=False)
    table.groupby(["dataset", "condition", "SNR_lower_bound", "SNR_upper_bound"])[
        ["n", "recall"]
    ].agg(["mean", "std", "count"]).to_csv(output / "snr_bin_summary.csv")
    comparisons = pd.DataFrame(comparisons)
    comparisons.to_csv(output / "snr_recovery.csv", index=False)
    summary = []
    for (ds, cond, group), f in comparisons.groupby(["dataset", "condition", "group"]):
        avg, sd, defined = mean_sd(f.median_difference)
        summary.append(
            dict(
                dataset=ds,
                condition=cond,
                group=group,
                n_folds_defined=defined,
                mean_difference=avg,
                sd_difference=sd,
                mean_events=f.n.mean(),
                sd_events=f.n.std(),
                mean_losses=f.losses.mean(),
                sd_losses=f.losses.std(),
            )
        )
    pd.DataFrame(summary).to_csv(output / "snr_recovery_summary.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("results", type=Path)
    args = p.parse_args()
    snr = pd.read_csv(args.results / "snr.csv", dtype={"dataset": str}, float_precision="round_trip")
    summarize(join_predictions(args.results, snr), args.results)
