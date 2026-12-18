# Distilling Diffusion Score Discrepancy for Efficient Training Data Attribution

Code for the two training data attribution methods proposed in the paper:

- **TID** (Training-data Influence via score Discrepancy), a gradient-based
  attribution score.
- **TIDE** (TID Embeddings), an embedding model distilled from TID that
  attributes with forward passes only.

The code reproduces the counterfactual evaluation of the paper: train a
diffusion model, generate samples, attribute them, retrain without the
attributed training samples, regenerate, and measure the change.

## Preparation

### Environment

Python >= 3.10. `install_requirements.sh` creates the environment; we
recommend reading it and running it step by step.

All experiments in the paper were run on a single NVIDIA H100 80 GB GPU.
Jobs are launched by `pipeline.py`, which submits them to SLURM.

### Folder structure

Create a `pointer_to/` folder with symlinks to where caches, preprocessed
data and logs are stored:

```
pointer_to/cache -> /real/path/to/cache/
pointer_to/data  -> /real/path/to/preproc_data/
pointer_to/logs  -> /real/path/to/logs/
```

### Data

Each dataset is preprocessed once into `pointer_to/data/<name>/`.

CIFAR-10 (downloaded automatically):

```
OMP_NUM_THREADS=1 python scripts/preproc_data/cifar10.py \
    --tmp_dir=pointer_to/cache/ --dest_dir=pointer_to/data/cifar10
```

ArtBench-10: download `artbench-10-imagefolder-split.tar` and
`ArtBench-10.csv` from the [ArtBench repository](https://github.com/liaopeiyuan/artbench).
Extract the archive so that `/path/to/artbench10/` contains `train/` and
`test/`, and copy the CSV file there as `metadata.csv`:

```
OMP_NUM_THREADS=1 python scripts/preproc_data/artbench10.py \
    --source_dir=/path/to/artbench10/ --dest_dir=pointer_to/data/artbench10/
```

This keeps 59,901 of the 60,000 images (49,917 for training), the set used
in the paper; the script documents which images are left out.

MS-COCO: download the 2017 train and val images and the caption annotations
from the [COCO website](https://cocodataset.org/#download), so that
`/path/to/COCO-2017/` contains `train2017/`, `val2017/` and `annotations/`.
This step needs a GPU to compute the CLIP text embeddings:

```
OMP_NUM_THREADS=1 python scripts/preproc_data/coco.py \
    --source_dir=/path/to/COCO-2017/ --dest_dir=pointer_to/data/coco/
```

### Evaluation weights

The SSCD metric needs the `sscd_disc_mixup` TorchScript model from
[sscd-copy-detection](https://github.com/facebookresearch/sscd-copy-detection),
placed in the cache folder:

```
wget -P pointer_to/cache/ \
    https://dl.fbaipublicfiles.com/sscd-copy-detection/sscd_disc_mixup.torchscript.pt
```

The CLIP and LPIPS weights are downloaded automatically on first use.

## Usage

`pipeline.py` runs up to five stages, selected with `--what`:

| Stage | What it does |
|---|---|
| `tpre` | train the diffusion model on the full training set |
| `gpre` | generate the query samples |
| `a` | attribute the query samples |
| `tpost` | retrain without the attributed training samples |
| `gpost` | regenerate the query samples with the retrained model |

Jobs and methods:

| Dataset | Diffusion model `--job` | TIDE `--job` |
|---|---|---|
| CIFAR-10 | `cifar10_dit_edm` | `cifar10_dit_edm_tide_d32` |
| ArtBench-10 | `artbench10_dit_edm` | `artbench10_dit_edm_tide_d32` |
| MS-COCO | `coco_dit_edm` | `coco_dit_edm_tide_d32` |

| Method | `--attrib` |
|---|---|
| Random removal (control, needed for evaluation) | `random` |
| TID with M = 1 / 32 / 100 draws | `tid_t1` / `tid_t32` / `tid_t100` |
| TIDE | `tide` |

The paper's main results use M = 32 for both TID and TIDE.

### Diffusion model and random control

Run all stages once per dataset and seed with the random control:

```
python pipeline.py --what=tpre,gpre,a,tpost,gpost \
    --job=cifar10_dit_edm --seed=1 --attrib=random \
    --ngpus=1 --sbatch slurm:partition=<partition> slurm:account=<account>
```

### TID

TID uses the diffusion model and samples of the run above, so only the last
three stages are needed:

```
python pipeline.py --what=a,tpost,gpost \
    --job=cifar10_dit_edm --seed=1 --attrib=tid_t32 \
    --ngpus=1 --sbatch slurm:partition=<partition> slurm:account=<account>
```

### TIDE

TIDE distills its embedding model on the same diffusion model and then
attributes with it. Its job name is the TIDE config, and `--base_job` names
the job that holds the diffusion model:

```
python pipeline.py --what=a,tpost,gpost \
    --job=cifar10_dit_edm_tide_d32 --base_job=cifar10_dit_edm \
    --seed=1 --attrib=tide \
    --ngpus=1 --sbatch slurm:partition=<partition> slurm:account=<account>
```

The `*_tide_d1` and `*_tide_d100` configs use M = 1 and M = 100 inference
draws.

### Outputs

Each run writes to `pointer_to/logs/`:

```
<job>_s<seed>_k2.0_na20_sb0_g1--pre              diffusion model, query samples
<job>_s<seed>_k2.0_na20_sb0_g1--post_<attrib>    attributed samples, retrained model, regenerated samples
```

The job scripts are written to `pointer_to/logs/tmp/`. Add `--no_exec` to
write a script without submitting it.

## Evaluation

The evaluation expects all methods of one seed under the diffusion model's
job name. TIDE writes under its own job name, so link its output folder
first:

```
cd pointer_to/logs
ln -s cifar10_dit_edm_tide_d32_s1_k2.0_na20_sb0_g1--post_tide \
    cifar10_dit_edm_s1_k2.0_na20_sb0_g1--post_tide
cd ../..
```

Evaluate one seed at a time, always including `random`:

```
python eval.py \
    --jobs=cifar10_dit_edm_s1_k2.0_na20_sb0_g1 \
    --methods=random,tid_t32,tide \
    --fn_out=pointer_to/eval_results/eval_s1.png
```

This needs a GPU. It prints the counterfactual AUC and the ratio against the
random control for each similarity metric (SSIM, SSCD, LPIPS, CLIP), and
writes `eval_metrics.json` into each method's folder. The paper reports the
AUCs averaged over seeds.
