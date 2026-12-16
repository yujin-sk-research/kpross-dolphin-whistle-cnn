import argparse
import random

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def split(rows, n_folds, seed):
    all_parents = pd.DataFrame(rows)
    frame = all_parents[all_parents.segment_count.gt(0)].copy().reset_index(drop=True)
    if frame.parent_id.duplicated().any() or set(frame.class_label) != {0, 1}:
        raise ValueError("Expected unique intervals and both classes")
    leaders = {p: p for p in frame.parent_id}

    def root(p):
        while leaders[p] != p:
            p = leaders[p]
        return p

    for wav, part in frame.groupby("wav"):
        rr = list(part.sort_values("start_sample").itertuples(index=False))
        for i, a in enumerate(rr):
            for b in rr[i + 1 :]:
                if b.start_sample >= a.end_sample:
                    break
                overlap = min(a.end_sample, b.end_sample) - max(a.start_sample, b.start_sample)
                if overlap > 0:
                    leaders[root(b.parent_id)] = root(a.parent_id)
    frame["overlap_group"] = frame.parent_id.map(root)
    cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    frame["validation_fold"] = 0
    for fold, (_, val) in enumerate(
        cv.split(np.zeros(len(frame)), frame.class_label, groups=frame.overlap_group), 1
    ):
        frame.loc[val, "validation_fold"] = fold
    assert frame.validation_fold.between(1, n_folds).all()
    assert frame.groupby("overlap_group").validation_fold.nunique().eq(1).all()
    memberships = []
    summaries = []
    sampling_audit = []
    for fold in range(1, n_folds + 1):
        fold_seed = seed + fold
        rng = random.Random(fold_seed)
        for role in ["train", "val"]:
            group = frame[
                frame.validation_fold.ne(fold)
                if role == "train"
                else frame.validation_fold.eq(fold)
            ]
            positive = group[group.class_label.eq(1)]
            negative = group[group.class_label.eq(0)]
            if positive.empty or negative.empty:
                raise ValueError(f"Fold {fold} {role} requires both classes")
            target = float(positive.duration.sum())
            ids = negative.sort_values("parent_id").parent_id.tolist()
            durations = negative.set_index("parent_id").duration.to_dict()
            count = len(positive)
            passed = False
            for attempt in range(1, 101):
                rng.shuffle(ids)
                selected = ids[:count]
                actual = sum(durations[p] for p in selected)
                ratio = actual / target
                if 0.95 <= ratio <= 1.05:
                    passed = True
                    break
                count = min(len(ids), count + 10) if ratio < 0.95 else max(1, count - 10)
            chosen = set(positive.parent_id) | set(selected) if passed else set()
            sampling_audit.append(
                dict(
                    fold=fold,
                    role=role,
                    seed=fold_seed,
                    attempts=attempt,
                    duration_ratio=ratio,
                    passed=passed,
                    positive_duration=target,
                    selected_negative_duration=actual,
                    positive_duration_fraction_of_all=target
                    / frame.loc[frame.class_label.eq(1), "duration"].sum(),
                )
            )
            for r in group.itertuples(index=False):
                memberships.append(
                    dict(
                        fold=fold,
                        role=role,
                        parent_id=r.parent_id,
                        class_label=r.class_label,
                        segment_count=r.segment_count,
                        duration=r.duration,
                        selected_after_undersampling=r.parent_id in chosen,
                        undersampling_passed=passed,
                        seed=fold_seed,
                    )
                )
            chosen_frame = group[group.parent_id.isin(chosen)]
            summaries.append(
                dict(
                    fold=fold,
                    role=role,
                    seed=fold_seed,
                    undersampling_passed=passed,
                    pre_positive_parents=len(positive),
                    pre_negative_parents=len(negative),
                    pre_positive_segments=int(positive.segment_count.sum()),
                    pre_negative_segments=int(negative.segment_count.sum()),
                    post_positive_parents=int(chosen_frame.class_label.eq(1).sum()),
                    post_negative_parents=int(chosen_frame.class_label.eq(0).sum()),
                    post_positive_segments=int(
                        chosen_frame.loc[chosen_frame.class_label.eq(1), "segment_count"].sum()
                    ),
                    post_negative_segments=int(
                        chosen_frame.loc[chosen_frame.class_label.eq(0), "segment_count"].sum()
                    ),
                    positive_duration=target,
                    negative_duration=actual,
                    duration_ratio=ratio,
                    attempts=attempt,
                )
            )
    members = pd.DataFrame(memberships)
    summary = pd.DataFrame(summaries)
    return members, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("parents")
    parser.add_argument("output")
    parser.add_argument("--folds", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    parents = pd.read_csv(args.parents, dtype={"wav": str, "parent_id": str})
    members, summary = split(parents, args.folds, args.seed)
    if not summary.undersampling_passed.all():
        raise ValueError("Cannot balance durations across all folds")
    table = members.loc[members.selected_after_undersampling].pivot(
        index=["parent_id", "class_label", "segment_count"], columns="fold", values="role"
    )
    table.index.names = ["parent_id", "class_label", "segments"]
    table.rename(columns=lambda k: f"fold{k}").to_csv(args.output, mode="x")
