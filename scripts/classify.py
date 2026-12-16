import json

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, average_precision_score
from torchvision import transforms
from torchvision.transforms import v2

from dataset_config import ARCHITECTURE_TEST, DATASETS
from experiment import HERE, DEVICE, options, restore, segments

TRANSFORM = v2.Compose(
    [
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


def images(root, paths):
    values = []
    for path in paths:
        with Image.open(root / path) as image:
            values.append(TRANSFORM(image.convert("RGB")))
    return torch.stack(values).to(DEVICE)


def classification(model, root, frame, folder, model_id, fold, condition, dataset):
    probabilities = []
    paths = frame.relative_path.tolist()
    for start in range(0, len(paths), 4):
        x = images(root, paths[start : start + 4])
        with torch.no_grad():
            p = torch.softmax(model(x), dim=1)[:, 1].cpu().numpy()
        probabilities.extend(map(float, p))
        if start % 8192 == 0:
            print("CLASSIFICATION", model_id, dataset, start, len(paths), flush=True)
    y = frame.class_label.to_numpy(dtype=int)
    p = np.asarray(probabilities)
    pred = (p >= 0.95).astype(int)
    report = classification_report(y, pred, labels=[0, 1], output_dict=True, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    result = dict(
        model_id=model_id,
        fold=fold,
        condition=condition,
        dataset=dataset,
        threshold=0.95,
        positive_precision=report["1"]["precision"],
        positive_recall=report["1"]["recall"],
        positive_f1=report["1"]["f1-score"],
        negative_precision=report["0"]["precision"],
        negative_recall=report["0"]["recall"],
        negative_f1=report["0"]["f1-score"],
        positive_support=int((y == 1).sum()),
        negative_support=int((y == 0).sum()),
        accuracy=float((y == pred).mean()),
        macro_f1=report["macro avg"]["f1-score"],
        weighted_f1=report["weighted avg"]["f1-score"],
        TN=int(tn),
        FP=int(fp),
        FN=int(fn),
        TP=int(tp),
        average_precision=float(average_precision_score(y, p)),
    )
    output = frame.copy()
    output["whistle_probability"] = p
    output["prediction_threshold095"] = pred
    stem = dataset.lower()
    output.to_csv(folder / (stem + "_predictions.csv"), index=False, float_format="%.17g")
    return result


def sweep(frame, cutoffs):
    y = frame.class_label.to_numpy(dtype=int)
    assert set(y) == {0, 1}
    negative_probability = frame.prob_0.to_numpy(dtype=float)
    out = []
    for cutoff in cutoffs:
        prediction = negative_probability <= cutoff
        tp = int((prediction & (y == 1)).sum())
        fp = int((prediction & (y == 0)).sum())
        fn = int((~prediction & (y == 1)).sum())
        tn = int((~prediction & (y == 0)).sum())
        valid = tp > 0 and fp == 0
        out.append(
            dict(
                negative_probability_cutoff=cutoff,
                decision_threshold=1.0 - cutoff,
                TP=tp,
                FP=fp,
                FN=fn,
                TN=tn,
                precision=tp / (tp + fp) if tp + fp else np.nan,
                recall=tp / (tp + fn),
                valid_precision_one=valid,
            )
        )
    return pd.DataFrame(out)


def build_transform(model_name, resize):
    if model_name == "vit_b_16":
        return transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
    steps = [v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]
    if resize:
        steps.extend([v2.Resize((224, 224)), v2.CenterCrop(224)])
    return v2.Compose(steps + [v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])


def architecture(model, root, frame, folder, row):
    output = folder / "architecture_predictions.csv"
    transform = build_transform(row.model_name, bool(row.resize))
    outputs = []
    softmax = torch.nn.Softmax(dim=1)
    for i, item in enumerate(frame.itertuples(index=False)):
        with Image.open(root / item.relative_path) as image:
            x = transform(image.convert("RGB")).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            logits = model(x)
            probabilities = softmax(logits)
        outputs.append(
            [*map(float, logits.cpu().numpy()[0]), *map(float, probabilities.cpu().numpy()[0])]
        )
        if i % 2048 == 0:
            print("CLASSIFICATION", row.model_id, i, len(frame), flush=True)
    n_total = len(frame)
    frame[["output_0", "output_1", "prob_0", "prob_1"]] = np.asarray(outputs)
    frame.to_csv(output, index=False, float_format="%.17g")
    frame = pd.read_csv(output)
    assert len(frame) == n_total and frame.prob_0.notna().all() and frame.prob_1.notna().all()
    cutoffs = json.loads((HERE.parent / "config" / "thresholds.json").read_text())[row.model_name]
    thresholds = sweep(frame, cutoffs)
    thresholds.to_csv(
        folder / "original_grid_threshold_metrics.csv", index=False, float_format="%.17g"
    )
    valid = thresholds[thresholds.valid_precision_one]
    result = dict(
        architecture=row.architecture,
        model_name=row.model_name,
        model_id=row.model_id,
        fold=int(row.fold),
        valid_precision_one=not valid.empty,
        n_valid_thresholds=len(valid),
        n_positive=int(frame.class_label.eq(1).sum()),
        n_negative=int(frame.class_label.eq(0).sum()),
        n_total=len(frame),
        recall_precision_one=np.nan,
        decision_threshold=np.nan,
        negative_probability_cutoff=np.nan,
        TP=np.nan,
        FP=np.nan,
        FN=np.nan,
        TN=np.nan,
    )
    if len(valid):
        best = valid.sort_values(
            ["recall", "negative_probability_cutoff"], ascending=[False, False]
        ).iloc[0]
        result.update(
            recall_precision_one=float(best.recall),
            decision_threshold=float(best.decision_threshold),
            negative_probability_cutoff=float(best.negative_probability_cutoff),
            **{key: int(best[key]) for key in ["TP", "FP", "FN", "TN"]},
        )
    pd.DataFrame([result]).to_csv(
        folder / "precision_one_metrics.csv", index=False, float_format="%.17g"
    )


def evaluate(root, results, row):
    folder = results / row.model_id
    model = restore(results, row)
    if row.model_name == "resnet18":
        metrics = []
        for dataset in DATASETS:
            frame = segments(root, dataset, row)
            metrics.append(
                classification(
                    model, root, frame, folder, row.model_id, row.fold, row.condition, dataset
                )
            )
        pd.DataFrame(metrics).to_csv(folder / "classification.csv", index=False)
    if row.condition == "gating" and ARCHITECTURE_TEST is not None:
        architecture(model, root, segments(root, ARCHITECTURE_TEST, row), folder, row)


if __name__ == "__main__":
    root, results, rows = options()
    torch.set_num_threads(4)
    for row in rows:
        evaluate(root, results, row)
