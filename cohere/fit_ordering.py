"""Fit the single-state ordering module from training-only cohorts."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .config import HYPERPARAMETERS
from .ordering import ORDERING, CellEncoder, ConservedAllocator
from .response import SCALE, SEED


def sorted_l1(pred: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
    """Per-gene quantile-matching loss via differentiable sorting."""
    return (torch.sort(pred, dim=1).values
            - torch.sort(real, dim=1).values).abs().mean()


def zero_bce(pred: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
    """Zero-occupancy supervision against the real cohort."""
    delta = ORDERING["occupancy_smoothing"]
    epsilon = ORDERING["occupancy_bce_epsilon"]
    target = (real / (real + delta)).mean(1)
    predicted = (pred / (pred + delta)).mean(1)
    return F.binary_cross_entropy(predicted.clamp(epsilon, 1 - epsilon),
                                  target.clamp(epsilon, 1 - epsilon))


def train_allocator(episodes, cohort, basis_t, device, updates, batch,
                    width, seed
                    ) -> tuple[CellEncoder, ConservedAllocator, list]:
    torch.manual_seed(seed)
    encoder = CellEncoder(basis_t, width=width,
                          responder_states=ORDERING["responder_states"]).to(device)
    allocator = ConservedAllocator(basis_t,
                                   responder_states=ORDERING["responder_states"]).to(device)
    parameters = list(encoder.parameters()) + list(allocator.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=ORDERING["learning_rate"],
                                  weight_decay=ORDERING["weight_decay"])
    rng = np.random.default_rng(seed)
    history = []
    target_cells, ctrl_cells = cohort["target_cells"], cohort["ctrl_cells"]
    basal_inverse = cohort["basal_inverse"]
    available = int(cohort["cells_per_context"][0])
    sizes = [n for n in ORDERING["cohort_sizes"] if n <= available]
    skipped = 0
    update = 0
    attempted = 0
    while update < updates:
        attempted += 1
        if skipped > ORDERING["max_skipped_fraction"] * updates:
            raise RuntimeError(
                f"skipped {skipped} batches, exceeding the configured fraction "
                f"of {ORDERING['max_skipped_fraction']:.1%} of requested updates")
        rows = rng.choice(episodes, size=batch, replace=False)
        n = int(rng.choice(sizes))
        anchors = torch.from_numpy(np.asarray(
            ctrl_cells[basal_inverse[rows]][:, :n], np.float32)).to(device) / SCALE
        real = torch.from_numpy(np.asarray(
            target_cells[rows][:, :n], np.float32)).to(device) / SCALE
        mu = real.mean(1)
        occupancy = (real > 0).float().mean(1)
        posterior = encoder(real)
        prior = encoder(anchors)
        pred_post = allocator.decode(
            posterior["h"],
            F.gumbel_softmax(posterior["state_logits"], tau=ORDERING["gumbel_temperature"], hard=True,
                             dim=-1), anchors, mu, occupancy)[0]
        pred_prior = allocator.decode(
            prior["h"],
            F.gumbel_softmax(prior["state_logits"], tau=ORDERING["gumbel_temperature"], hard=True,
                             dim=-1), anchors, mu, occupancy)[0]
        residual = max(
            float((pred_post.detach().double().mean(1) - mu.double()).abs().max()),
            float((pred_prior.detach().double().mean(1) - mu.double()).abs().max()))
        if not np.isfinite(residual) or residual > ORDERING["mean_residual_tolerance"]:
            skipped += 1
            if skipped % 10 == 1:
                print(json.dumps({"skipped_batch": skipped,
                                  "update": update,
                                  "residual": residual}), flush=True)
            continue
        loss = (ORDERING["sorted_loss_weight"] * sorted_l1(pred_post, real)
                + ORDERING["sorted_loss_weight"] * sorted_l1(pred_prior, real)
                + ORDERING["occupancy_loss_weight"] * zero_bce(pred_post, real)
                + ORDERING["occupancy_loss_weight"] * zero_bce(pred_prior, real))
        if not torch.isfinite(loss):
            skipped += 1
            continue
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(parameters, ORDERING["gradient_clip"])
        if not torch.isfinite(gradient):
            optimizer.zero_grad(set_to_none=True)
            skipped += 1
            if skipped % 10 == 1:
                print(json.dumps({"skipped_batch": skipped,
                                  "update": update,
                                  "reason": "non-finite gradient"}),
                      flush=True)
            continue
        optimizer.step()
        update += 1
        if update % 200 == 0 or update == updates:
            monitor = {"update": update, "loss": float(loss.detach()),
                       "mean_residual": residual, "cohort_size": n,
                       "gradient_norm": float(gradient), "attempted_batches": attempted,
                       "skipped_batches": skipped}
            history.append(monitor)
            print(json.dumps(monitor), flush=True)
    if skipped:
        print(json.dumps({"skipped_batches_total": skipped,
                          "optimizer_updates": update, "attempted_batches": attempted}), flush=True)
    return encoder, allocator, history


@torch.no_grad()
def prior_codes(encoder: CellEncoder, anchors: torch.Tensor, seed: int
                ) -> tuple[torch.Tensor, torch.Tensor]:
    """Anchor-only prior codes with seeded hard responder-state samples."""
    out = encoder(anchors)
    generator = torch.Generator(device=anchors.device).manual_seed(seed)
    noise = torch.rand(out["state_logits"].shape, generator=generator,
                       device=anchors.device).clamp_min(1e-12)
    gumbel = -torch.log((-torch.log(noise)).clamp_min(1e-12))
    return out["h"], F.softmax(out["state_logits"] + ORDERING["prior_gumbel_scale"] * gumbel, dim=-1)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohorts", type=Path)
    parser.add_argument("empirical_inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default=HYPERPARAMETERS["device"])
    parser.add_argument("--updates", type=int, default=ORDERING["updates"])
    args = parser.parse_args()
    if args.output.exists() or args.updates < 1:
        parser.error("Require a new output file and positive updates")
    device = torch.device(args.device)
    with np.load(args.cohorts, allow_pickle=False) as cohort, np.load(args.empirical_inputs) as data:
        basis = torch.as_tensor(data["module_basis"], dtype=torch.float32, device=device)
        episodes = cohort["train_rows"]
        encoder, allocator, _ = train_allocator(
            episodes, cohort, basis, device, args.updates,
            ORDERING["batch_size"], ORDERING["hidden_width"], SEED)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"encoder_state": encoder.state_dict(), "allocator_state": allocator.state_dict(),
                "config": {"width": ORDERING["hidden_width"],
                           "responder_states": ORDERING["responder_states"]}}, args.output)


if __name__ == "__main__":
    main()
