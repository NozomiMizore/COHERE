"""Fit the COHERE model with update counts selected on validation."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from cohere.config import HYPERPARAMETERS, TRAINING
from cohere.shrinkage import fit, load_npz


def run(module, *args):
    subprocess.run([sys.executable, "-m", f"cohere.{module}", *map(str, args)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("observations", "cohorts", "out"):
        parser.add_argument(name, type=Path)
    for stage in ("empirical", "identity", "shrinkage"):
        parser.add_argument(f"--{stage}", type=int,
                            help=f"{stage} updates (default: the dataset's paper checkpoint)")
    parser.add_argument("--device", default=HYPERPARAMETERS["device"])
    args = parser.parse_args()
    empirical = args.observations / "empirical.npz"
    semantic = args.observations / "identity.npz"
    dataset = str(load_npz(empirical)["dataset"][0])
    profile = TRAINING["datasets"][dataset]
    for stage, paper_updates in profile["paper_updates"].items():
        if getattr(args, stage) is None:
            setattr(args, stage, paper_updates)
    if (args.empirical not in TRAINING["empirical_candidates"]
            or args.identity not in profile["identity_candidates"]
            or args.shrinkage not in TRAINING["shrinkage_candidates"]):
        parser.error("Checkpoint updates must match the available validation candidates")
    args.out.mkdir(parents=True, exist_ok=False)
    shared = ("--device", args.device)
    run("fit_ordering", args.cohorts, empirical, args.out / "ordering.pt", *shared)
    full_empirical = args.out / "empirical"
    run("fit_empirical", "--cache", empirical, "--variant", "c1", "--updates",
        args.empirical, "--out", full_empirical, *shared)
    empirical_folds = args.out / "empirical_folds"
    for fold in range(HYPERPARAMETERS["empirical"]["folds"]):
        run("fit_empirical", "--cache", empirical, "--variant", "c1", "--held-out-fold", fold,
            "--updates", profile["empirical_fold_updates"], "--out",
            empirical_folds / f"fold_{fold}", *shared)
    identity_data = args.out / "identity_oof.npz"
    run("identity_inputs", "--dataset", dataset, "--cohere-cache", empirical,
        "--semantic-cache", semantic, "--oof-root", empirical_folds,
        "--update", profile["empirical_fold_updates"], "--out", identity_data, *shared)
    identity = args.out / "identity"
    run("fit_identity", "--cache", identity_data, "--updates", args.identity, "--out", identity, *shared)
    identity_folds = args.out / "identity_folds"
    identity_checkpoint = identity / f"model_u{args.identity}.pt"
    for fold in range(HYPERPARAMETERS["identity"]["folds"]):
        run("fit_identity_fold", "--cache", identity_data, "--sair-checkpoint", identity_checkpoint,
            "--fold", fold, "--out", identity_folds / f"fold_{fold}", *shared)
    fit(load_npz(args.observations / "shrinkage.npz"), identity_data, identity_folds,
        args.out / "shrinkage.pt", args.device, args.shrinkage)
    (args.out / "model.json").write_text(json.dumps({
        "dataset": dataset, "empirical": args.empirical, "identity": args.identity,
        "shrinkage": args.shrinkage,
    }, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
