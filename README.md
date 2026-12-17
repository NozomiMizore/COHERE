# COHERE

**COHERE: Coherent Response Transfer for Cross-Context Perturbation Prediction**

Zhiwen Xu, Xiaoming Yan, Juan Chen, Qi Wang, Liyang Xu*, Haoang Chi*, and Xiangyang Ji. Accepted by ICLR 2027. *Corresponding authors.

COHERE transfers measured perturbation responses across cellular contexts by jointly adapting gene-wise mean shifts, expressing fractions, and positive-expression quantiles. It learns a shared low-rank update from a target response panel, preserves source variation outside the response subspace, and generates cell populations that match feasible predicted gene-wise means. At fixed predicted means, adapting distributional shape improved AUPRC for differential expression recovery on all six benchmarks.

## Method

![COHERE architecture showing cross-context response transfer, shared adaptation, and mean-compatible cell realization](figures/architecture.png)

1. Aggregate source descriptors for the mean shift, occurrence and five positive-expression quantiles. Fit a shared low-rank empirical adapter in a 128-dimensional response basis.
2. Use ten held-identity empirical fits to construct residual targets for the identity head. Use five held-identity heads to fit a global shrinkage scalar for the mean correction.
3. Restore a feasible mean and an integer expressing-cell count. Interpolate and scale the positive values, then assign them according to the frozen encoder and allocator's gene-wise ordering. Outputs are in processed log1p units.

The shared model and training settings are in [hyperparameters.json](configs/hyperparameters.json). The dataset-specific checkpoint schedules are in [training.json](configs/training.json). The main benchmarks are PBMC and Nadig. The paper also reports historical experiments on SciPlex3, Frangieh21, OP3 and McFaline23. Appendix A defines the benchmark task and scoring. Appendix B gives the training and prediction settings.

## Environment

The dependency lock targets Linux x86-64 with Python 3.12.4 and CUDA 12.8. The training and generation commands use `cuda:0` by default. Use the pinned Cell-Eval 0.8.1 for the paper scoring coordinates.

Run the installation and usage commands from the repository root. Create and activate an isolated Conda environment before installing the dependencies.

```bash
conda create -n cohere python=3.12.4 pip
conda activate cohere
python -m pip install --no-deps -r requirements.txt
```

The full lock pins SciPy 1.15.3 to match the numerical environment used for validation of these shared evaluation kernels. The dependency metadata for `pdex` and `numba-mwu` requests a newer SciPy release.

## Prepared inputs

Use the processed log1p H5AD, fixed split and gene panel described in Appendix A. Preserve the original H5AD row order and the reference gene order. This release starts from the prepared inputs below. Reconstruction of those inputs from source downloads and independent score matching still require benchmark-specific preparation.

- `responses.npz` contains `gene_names`, the train-only `module_basis`, `source_statistics` in model coordinates, a ragged mapping from descriptor to eligible source rows (`source_offsets`, `source_indices`), aligned `descriptor_keys` and frozen `descriptor_semantic` features, and formal-train `target_gene`, `train_descriptor_index`, `train_perturbations`, `train_basal_keys` and `train_control_mean`. The seven response channels are mean shift, occurrence and five positive quantiles. The preparation command builds the empirical and identity inputs.
- `shrinkage_control_mean` and `shrinkage_target_delta` in `responses.npz` are the original float32 control means and control-relative mean shifts used for global shrinkage. They are aligned with the training rows in model coordinates. Retain these separately from the float16 empirical descriptors.
- `cohorts.npz` contains prepared training-only `target_cells` and `ctrl_cells` arrays in log1p units, an integer `basal_inverse` mapping each target cohort to its control cohort, `cells_per_context` with the available cohort width, and the registered `train_rows` that enter ordering pretraining. For the primary datasets the available widths are drawn from 64, 128 and 256. External training uses 64.
- `queries/axis.npz` contains H5AD gene `columns`, `genes`, the fitted `module_basis`, control row indices `controls`, and control labels `donors` and `cell_types`. `queries/roster.json` gives `dataset`, `control` and a `queries` list of `file` and `cells` entries. Each query file contains `key`, `context`, `output_context`, `identity`, `source`, its registered basis projection `source_module`, `identity_features`, target-context `control_mean` in model coordinates, and the registered `targets` and `anchor_ids`.

Prepare response and ordering inputs from formal-train observations. Keep all held-out target responses out of the training summaries and fitted transformations. Use matched controls and the same target populations when comparing with the paper.

Dataset sources include the [Parse PBMC cytokine screen](https://www.parsebiosciences.com/datasets/10-million-human-pbmcs-in-a-single-experiment/), [PerturbDiff data](https://huggingface.co/datasets/katarinayuan/PerturbDiff_data), the [Replogle screens](https://gwps.wi.mit.edu/), [Nadig GSE264667](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE264667), and the [PerturBench external splits](https://huggingface.co/datasets/altoslabs/perturbench).

## Fit, generate and score

Training follows the historical seed-42 recipe and inherits the PyTorch and
CUDA runtime settings of the process. CUDA gradient accumulation in the
empirical adapter can vary between runs, so fresh fits can differ in weights
and scores even on the same hardware.

Leave [hyperparameters.json](configs/hyperparameters.json) at its supplied values to run the paper settings. Use matching prepared inputs and checkpoints if you change the expression scale, representation, or model architecture.

`fit_pipeline.py` reads the dataset from the prepared observations and defaults to the update counts of the checkpoints used for the paper in [training.json](configs/training.json). All datasets use 6,000 ordering updates and 2,000 updates per held-out identity head.

| Dataset | Full empirical adapter | Per held-out empirical fit | Full identity head | Global shrinkage |
| --- | ---: | ---: | ---: | ---: |
| PBMC | 2000 | 2000 | 2000 | 2000 |
| Nadig | 4000 | 4000 | 2000 | 1000 |
| SciPlex3 | 4000 | 4000 | 2000 | 1000 |
| Frangieh21 | 2000 | 2000 | 2000 | 4000 |
| OP3 | 2000 | 2000 | 2000 | 2000 |
| McFaline23 (`mcfaline`) | 4000 | 4000 | 2000 | 250 |

To fit a different validation candidate, override `--empirical`, `--identity` or `--shrinkage`. Use `python -m cohere.select validation.csv` to rank a table with one row per candidate update and metric columns named as in [metrics.json](configs/metrics.json).

```bash
python -m cohere.prepare pbmc /path/to/responses.npz work/observations
python fit_pipeline.py work/observations /path/to/cohorts.npz work/pbmc-fit
python -m cohere.generate work/pbmc-fit /path/to/queries /path/to/pbmc.h5ad work/pbmc-cells
python -m cohere.evaluate cells pbmc work/pbmc-cells/pred_adata.h5ad \
  work/pbmc-cells/real_adata.h5ad --control PBS --out work/pbmc-eval
```

Use trusted, locally prepared inputs and checkpoints. Fit and generation use new output directories. The evaluator writes per-unit metrics and a summary. Paper scoring uses the native Cell-Eval ranking with the significance-score floor. The primary datasets pool by identity and the external datasets score within context.

For SciPlex3 and Frangieh21, `cohere.external_inputs` reconstructs the seed-42 ordering cohorts and the validation or test query list from the released H5AD and fixed split. Include `hvg_indices` and `train_keys` in the dataset's `responses.npz` so `cohere.prepare` can pass them through to the empirical input. Train keys encode context and perturbation separated by U+001F. The command uses training controls for anchors and the selected partition's controls for scoring.

```bash
python -m cohere.prepare frangieh21 /path/to/frangieh21_responses.npz work/frangieh21-observations
python -m cohere.external_inputs frangieh21 /path/to/frangieh21.h5ad \
  /path/to/frangieh21_split.csv work/frangieh21-observations work/frangieh21-inputs
python fit_pipeline.py work/frangieh21-observations work/frangieh21-inputs/cohorts.npz \
  work/frangieh21-fit
python -m cohere.generate work/frangieh21-fit work/frangieh21-inputs/queries \
  /path/to/frangieh21.h5ad work/frangieh21-cells
python -m cohere.evaluate cells frangieh21 work/frangieh21-cells/pred_adata.h5ad \
  work/frangieh21-cells/real_adata.h5ad --control control --out work/frangieh21-eval --workers 4
```

Use `--partition validation` to prepare the validation populations. The shared empirical adapter and global shrinkage use `identity-summary.csv` for validation on SciPlex3 and Frangieh21. The main test tables use the equal-context `summary.csv`.

COHERE's paper scorer uses a two-thread Polars pool for the native DE ranking. External DE calculations use one thread per worker and score both DEOver and DEPrec in a separate two-thread ranking process. To update those two external metrics from retained DE tables, use `python -m cohere.evaluate rescore-overlap EVALUATION_DIR NEW_OUTPUT_DIR`.

## License

The COHERE software and accompanying documentation are available under the [MIT License](LICENSE). Benchmark datasets and frozen feature sources are subject to their respective source terms.
