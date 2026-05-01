# integral_pinn

A lightweight implementation for hypergraph structure identification with integral-PINN style training across multiple dynamical scenes.

## What is included

- `methods/integral/`: training and runner code
- `scenes/`: scene-specific dynamics (`ecological`, `neuronal`, `rossler`, `social`)
- `core/`: scene registry and output utilities

## Quick start

### 1) Environment

Use Python 3.9+ and install the main dependencies:

```bash
pip install torch numpy scipy scikit-learn matplotlib tqdm
```

### 2) Run one experiment

From the parent directory of this repository:

```bash
python -m integral_pinn.methods.integral.run --scene social --n_samples 300 --n_epochs 20000 --gpu_id 0
```

You can change `--scene` to:

- `ecological`
- `neuronal`
- `rossler`
- `social`

### 3) Outputs

Results are saved under:

```text
results/integral/<scene>/sample_<n_samples>_noise_<noise>/<timestamp>/
```

Typical outputs include:

- ROC curve figures
- AUC summaries
- standard run summary JSON

## Notes

- For social contagion, the training objective uses BCE-style next-step supervision.
- For other scenes, training uses integral residual style losses.
