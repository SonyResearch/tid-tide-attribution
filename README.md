# Distilling Influence: Forward-Only Training Data Attribution for Diffusion Models

Minimal code to reproduce the paper's results, up to the evaluation JSONs.

## Setup

- One NVIDIA GPU (all experiments were run on a single H100 80 GB).
- Python with PyTorch and Lightning Fabric; the full package list is in
  `install_requirements.sh`.
- Jobs are orchestrated by `pipeline.py`, which submits to SLURM via the
  `--sbatch` options shown below.

## Usage

Datasets and their base jobs: `cifar10_dit_edm`, `artbench10_dit_edm_v2`,
`coco_dit_edm`.

Method names (paper → `--attrib`):

| Paper | `--attrib` |
|---|---|
| Random | `random` |
| TID (M=1 / 32 / 100) | `tid_t1` / `tid_t32` / `tid_t100` |
| TIDE | `tide` |

Run the full pipeline (pre-training → generation → attribution → retraining →
regeneration) for one dataset, seed, and method:

```
python pipeline.py --what=tpre,gpre,a,tpost,gpost \
    --job=cifar10_dit_edm --seed=1 --attrib=random \
    --ngpus=1 --sbatch slurm:partition=<partition> slurm:account=<account>
```

Repeat per method and seed. Methods with the same `--job` share the
pre-trained model, so after the first run the remaining methods can be
launched with `--what=a,tpost,gpost`.

TIDE trains its student on the same pre-trained model; its job name is the
TIDE config:

```
python pipeline.py --what=a,tpost,gpost \
    --job=cifar10_dit_edm_tide_d32 --seed=1 --attrib=tide \
    --ngpus=1 --sbatch slurm:partition=<partition> slurm:account=<account>
```

The `*_tide_d1` / `*_tide_d100` configs vary the number of inference draws.

Each run writes its outputs to a directory named
`<job>_s<seed>_k2.0_na20_sb0_g1--post_<method>`.

## Eval

Before evaluating TIDE, move (rename) its output directory under the base job
name, e.g. `cifar10_dit_edm_tide_d32_s1_..._g1--post_tide` →
`cifar10_dit_edm_s1_..._g1--post_tide`, so that all methods of one seed sit
under the same job name.

Evaluate one job (seed) at a time, always including `random`:

```
python eval.py \
  --jobs "cifar10_dit_edm_s1_k2.0_na20_sb0_g1" \
  --methods "random,tid_t32,tide" \
  --fn_out eval_results/eval_s1.png --device cuda
```

This prints the counterfactual AUC (vs. the random-removal control) and the
removal ratio per similarity metric, and writes `eval_metrics.json` into each
method's directory. The paper reports these AUCs averaged over seeds.
