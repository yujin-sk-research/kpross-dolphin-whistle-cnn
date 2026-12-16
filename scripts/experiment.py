from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torchvision import models

from dataset_config import ARCHITECTURE_TEST, FOLD_PATH, TRAINING

HERE = Path(__file__).resolve().parent
SETTINGS = json.loads((HERE.parent / "config" / "spectrogram.json").read_text())
CONDITIONS = ("raw", "gaussian", "subtraction", "gating")
ARCHITECTURES = {
    "resnet18": "ResNet18",
    "alexnet": "AlexNet",
    "densenet121": "DenseNet-121",
    "vgg11": "VGG-11",
    "mobilenet_v2": "MobileNet-V2",
    "shufflenet_v2_x1_0": "ShuffleNetV2 (1.0x)",
    "efficientnet_v2_s": "EfficientNet-V2-S",
    "swin_t": "Swin-T",
    "vit_b_16": "Vision Transformer (ViT-B/16)",
}
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


@lru_cache(maxsize=1)
def folds():
    return pd.read_csv(FOLD_PATH, keep_default_na=False, dtype={"parent_id": str})


FOLD_IDS = sorted(int(c[4:]) for c in folds() if c.startswith("fold") and c[4:].isdigit())
if not FOLD_IDS:
    raise ValueError(f"No fold columns in {FOLD_PATH}")
PLAN = pd.DataFrame(
    dict(
        model_id=f"{name}_{condition}_fold{fold}",
        fold=fold,
        architecture=label,
        model_name=name,
        condition=condition,
        resize=name == "vit_b_16",
    )
    for name, label in ARCHITECTURES.items()
    for condition in (CONDITIONS if name == "resnet18" else ("gating",))
    for fold in FOLD_IDS
)


def options(plan=PLAN, *, training=False):
    p = argparse.ArgumentParser()
    p.add_argument("images", type=Path)
    p.add_argument("results", type=Path)
    if training:
        p.add_argument("--seed", type=int, required=True)
    p.add_argument("--models", nargs="+", choices=plan.model_id.tolist())
    args = p.parse_args()
    if training:
        plan = plan.assign(seed=args.seed)
    if args.models:
        plan = plan[plan.model_id.isin(args.models)]
    return args.images, args.results, plan.itertuples(index=False)


def network(model_name):
    class_names = {c["label"]: c["name"] for c in SETTINGS["classes"].values()}
    if model_name == "swin_b":
        model = models.swin_b()
    elif model_name == "swin_t":
        model = models.swin_t()
    elif model_name == "vit_b_16":
        model = models.vit_b_16()
    elif model_name == "efficientnet_v2_s":
        model = models.efficientnet_v2_s()
    else:
        cache = Path(torch.hub.get_dir()) / "pytorch_vision_v0.10.0"
        if cache.is_dir():
            model = torch.hub.load(str(cache), model_name, source="local", pretrained=False)
        else:
            model = torch.hub.load("pytorch/vision:v0.10.0", model_name, pretrained=False)
    if model_name in ["alexnet", "vgg11"]:
        num_ftrs = model.classifier[6].in_features
        model.classifier[6] = nn.Linear(num_ftrs, len(class_names))
    elif model_name in ["swin_t", "swin_b"]:
        num_ftrs = model.head.in_features
        model.head = nn.Linear(num_ftrs, len(class_names))
    elif model_name in ["densenet121"]:
        num_ftrs = model.classifier.in_features
        model.classifier = nn.Linear(num_ftrs, len(class_names))
    elif model_name in ["mobilenet_v2", "efficientnet_v2_s"]:
        num_ftrs = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(num_ftrs, len(class_names))
    elif model_name in ["vit_b_16"]:
        num_ftrs = model.heads[0].in_features
        model.heads[0] = nn.Linear(num_ftrs, len(class_names))
    else:
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, len(class_names))

    return model


def restore(results, row):
    model = network(row.model_name)
    state = torch.load(results / row.model_id / "model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.to(DEVICE).eval()


def segments(root, dataset, row, role="val"):
    folders = root / dataset / row.condition
    parents = pd.read_csv(root / dataset / "parents.csv")
    labels = parents.set_index("parent_id", verify_integrity=True)["class_label"].to_dict()
    records = []
    for path in sorted(folders.glob("*/*.jpg")):
        parent = path.stem.split("_")[0]
        index = int(path.stem.rsplit("_", 1)[1])
        label = labels[parent]
        records.append((parent, index, label, str(path.relative_to(root))))
    frame = pd.DataFrame(
        records, columns=["parent_id", "segment_index", "class_label", "relative_path"]
    )
    if frame.duplicated(["parent_id", "segment_index"]).any():
        raise ValueError(f"Duplicate segments: {folders}")
    if frame.empty:
        raise ValueError(f"No images: {folders}")
    if dataset == TRAINING:
        table = folds()
        selected = table[table[f"fold{row.fold}"].eq(role)]
        frame = frame[frame.parent_id.isin(selected.parent_id)]
        actual = frame.groupby(["parent_id", "class_label"]).segment_index.agg(
            ["size", "min", "max"]
        )
        expected = selected.set_index(["parent_id", "class_label"]).segments.sort_index()
        if not (
            actual["size"].equals(expected)
            and actual["min"].eq(0).all()
            and actual["max"].eq(expected - 1).all()
        ):
            raise ValueError(f"Fold {row.fold} {role} does not match {FOLD_PATH}: {folders}")
    if dataset == ARCHITECTURE_TEST:
        frame = frame.sort_values(
            ["class_label", "parent_id", "segment_index"], ascending=[False, True, True]
        )
    elif role != "train":
        frame = frame.sort_values(["parent_id", "segment_index"])
    return frame.reset_index(drop=True)
