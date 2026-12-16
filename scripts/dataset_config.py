import json
import os
from pathlib import Path

CONFIG = Path(os.environ.get("WHISTLE_CONFIG", Path(__file__).resolve().parents[1] / "datasets.json"))
SETTINGS = json.loads(CONFIG.read_text(encoding="utf-8"))
TRAINING = SETTINGS["training"]
FOLD_PATH = CONFIG.parent / SETTINGS["folds"]
TESTS = SETTINGS.get("tests", {})
DATASETS = (TRAINING, *TESTS)
ARCHITECTURE_TEST = SETTINGS.get("architecture_test")

for name in DATASETS:
    if not name.strip() or name in {".", ".."} or "/" in name or "\\" in name:
        raise ValueError(f"Invalid dataset: {name!r}")
if len({name.casefold() for name in DATASETS}) != len(DATASETS):
    raise ValueError("Duplicate dataset names")
if ARCHITECTURE_TEST is not None and ARCHITECTURE_TEST not in TESTS:
    raise ValueError("architecture_test must be a test dataset")


def test_datasets(names):
    names = set(names)
    unknown = names.difference(DATASETS)
    if unknown:
        raise ValueError(f"Datasets missing from {CONFIG}: {sorted(unknown)}")
    selected = names.intersection(TESTS)
    if not selected:
        raise ValueError(f"No test datasets from {CONFIG} in recordings.csv")
    return selected
