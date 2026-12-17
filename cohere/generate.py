"""Generate paired COHERE benchmark populations from registered query inputs."""

import argparse
import hashlib
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch

from .config import HYPERPARAMETERS
from .fit_ordering import prior_codes
from .identity import SemanticIdentityResidual
from .io import bounded_rows, write_streaming_pair_h5ad
from .ordering import ORDERING, CellEncoder, ConservedAllocator
from .response import SCALE, SEED, CoherentAligner, monotone_quantiles, realize_coherent, reconstruct_genes
from .shrinkage import feasible_mean


class Predictor:
    def __init__(self, model_dir, basis, device):
        self.device = device
        config = json.loads((model_dir / "model.json").read_text())
        self.dataset = config["dataset"]
        self.basis = torch.as_tensor(basis, dtype=torch.float32, device=device)
        dim = self.basis.shape[1]

        def read(filename):
            return torch.load(model_dir / filename, map_location="cpu", weights_only=False)

        empirical = read(f"empirical/model_u{config['empirical']}.pt")
        counts = empirical["panel_counts"]
        zeros = np.zeros((len(counts), 7, dim), np.float32)
        self.empirical = CoherentAligner(empirical["basal_keys"], counts, zeros, zeros.copy(),
                                        np.zeros(3, np.float32), np.ones(3, np.float32), dim)
        self.empirical.load_state_dict(empirical["model_state_dict"])
        self.empirical.to(device).eval()
        identity = read(f"identity/model_u{config['identity']}.pt")
        embedding_dim = identity["model_state_dict"]["encoder.0.weight"].numel()
        self.identity = SemanticIdentityResidual(embedding_dim, dim, identity["residual_scale"])
        self.identity.load_state_dict(identity["model_state_dict"])
        self.identity.to(device).eval()
        order = read("ordering.pt")
        order_config = order["config"]
        states = order_config.get("responder_states", ORDERING["responder_states"])
        self.encoder = CellEncoder(self.basis, width=order_config["width"], responder_states=states)
        self.allocator = ConservedAllocator(self.basis, responder_states=states)
        self.encoder.load_state_dict(order["encoder_state"])
        self.allocator.load_state_dict(order["allocator_state"])
        for model in (self.encoder, self.allocator):
            model.to(device).eval()
        torch.testing.assert_close(self.allocator.basis, self.basis, rtol=0, atol=0)
        shrinkage = read("shrinkage.pt")
        self.alpha = shrinkage["beta"].to(device).sigmoid() if "beta" in shrinkage else shrinkage["alpha"].to(device)

    @torch.no_grad()
    def predict(self, query, anchors):
        source = torch.as_tensor(query["source"], dtype=torch.float32, device=self.device)[None]
        projected = torch.as_tensor(query["source_module"], dtype=torch.float32, device=self.device)[None]
        embedding = torch.as_tensor(query["identity_features"], dtype=torch.float32, device=self.device)[None]
        index = self.empirical.basal_lookup.get(str(query["context"]))
        if index is None:
            adapted = projected
        else:
            adapted = self.empirical(projected, torch.tensor([index], device=self.device))
        program = reconstruct_genes(adapted, projected, source, self.basis)[0]
        correction = self.identity(embedding)[0][0]
        program[0] += self.alpha * (correction @ self.basis.T)
        program[2:] = monotone_quantiles(program[None, 2:])[0]
        control = torch.as_tensor(query["control_mean"], dtype=torch.float64)
        delta = program[0].cpu()
        mean = feasible_mean(control, delta, torch.zeros_like(delta), torch.tensor(0.)).numpy()
        anchor = torch.as_tensor(np.ascontiguousarray(anchors) / SCALE,
                                 dtype=torch.float32, device=self.device)[None]
        key = str(query["key"])
        parts = ("r385", SEED, "probe_hard", key) if self.dataset in ("pbmc", "nadig") else (
            "r538-rsf", SEED, "global", key)
        seed = int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "little")
        code, state = prior_codes(self.encoder, anchor, seed)
        scores = self.allocator.logits(code, state, anchor)[0].cpu().numpy()
        program = program.cpu().numpy()
        cells, _ = realize_coherent(mean, program[1], program[2:], scores)
        return cells * SCALE


def generate(model_dir, bundle, h5ad, destination, device):
    roster = json.loads((bundle / "roster.json").read_text())
    with np.load(bundle / "axis.npz") as axis:
        cols, genes, controls = axis["columns"], axis["genes"], axis["controls"]
        donors, cell_types, basis = axis["donors"], axis["cell_types"], axis["module_basis"]
    model = Predictor(model_dir, basis, device)
    if model.dataset != roster["dataset"]:
        raise ValueError("Model and query dataset differ")
    raw = ad.read_h5ad(h5ad, backed="r")
    try:
        var = raw.var.iloc[cols].copy()
        np.testing.assert_array_equal(genes, var.get("gene_name", var.get("gene_symbol", var.index)).astype(str))
        var["gene_name"] = genes

        def populations():
            for row in roster["queries"]:
                with np.load(bundle / row["file"], allow_pickle=False) as query:
                    targets = query["targets"]
                    anchors = bounded_rows(raw.X, query["anchor_ids"], cols)
                    if len(targets) != len(anchors) or len(targets) != row["cells"]:
                        raise ValueError("Target count and matched anchor count differ")
                    labels = [str(query["identity"])] * len(targets)
                    types = raw.obs.iloc[targets]["cell_type"].astype(str).tolist() if "cell_type" in raw.obs else [""] * len(targets)
                    yield (model.predict(query, anchors), bounded_rows(raw.X, targets, cols), labels,
                           [str(query["output_context"])] * len(targets), types, labels)

        labels = np.full(len(controls), roster["control"])
        obs = pd.DataFrame(dict(condition=labels, donor=donors, cell_type=cell_types, cytokine=labels))
        destination.mkdir(parents=True, exist_ok=False)
        write_streaming_pair_h5ad(str(destination / "pred_adata.h5ad"), str(destination / "real_adata.h5ad"),
                                  var, populations(), bounded_rows(raw.X, controls, cols), obs,
                                  sum(row["cells"] for row in roster["queries"]), len(cols))
    finally:
        raw.file.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "queries", "h5ad", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default=HYPERPARAMETERS["device"])
    args = parser.parse_args()
    generate(args.model, args.queries, args.h5ad, args.out, args.device)
