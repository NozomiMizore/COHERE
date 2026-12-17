"""Read the benchmark settings shared by the training and inference modules."""

import json
from pathlib import Path


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
HYPERPARAMETERS = json.loads((CONFIG_DIR / "hyperparameters.json").read_text(encoding="utf-8"))
TRAINING = json.loads((CONFIG_DIR / "training.json").read_text(encoding="utf-8"))
