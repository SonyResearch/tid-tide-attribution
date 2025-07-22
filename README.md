## Additional folder structure

Create a `pointer_to/` folder and then symlinks to cache/data/logs:

```
pointer_to/cache -> /group2/ds/projects/rethinkattrib/joan_cache/
pointer_to/data -> /group2/ds/projects/rethinkattrib/preproc_data/
pointer_to/logs -> /group2/ds/projects/rethinkattrib/joan_logs/
pointer_to/plots -> /group2/ds/projects/rethinkattrib/joan_plots/
```
```bash
...
ln -s /group2/ds/projects/rethinkattrib/joan_plots pointer_to/plots
```

## Slurm script

By default, `slurm/run.py` will create a logs folder at `pointer_to/logs/<jobname>`, where `<jobname>` is the slurm job name provided by the user.

## Preprocessing script

CIFAR10:

```bash
python slurm/run.py --pyfile=scripts/preproc_data/cifar10.py --jobname=datapreproc --partition=ds_l40s --tmp_dir=pointer_to/cache/ --dest_dir=pointer_to/data/cifar10
```

CelebA:

```bash
python slurm/run.py --pyfile=scripts/preproc_data/celeba.py --jobname=datapreproc --partition=ds_l40s --source_dir=/group2/ds/data/CelebA/ --dest_dir=pointer_to/data/celeba
```

COCO Captions 

```bash
python slurm/run.py --pyfile=scripts/preproc_data/coco.py --jobname=datapreproc --partition=ds_l40s --tmp_dir=pointer_to/cache/ --dest_dir=pointer_to/data/coco
```

CUB200
```bash
python slurm/run.py --pyfile=scripts/preproc_data/cub.py --jobname=datapreproc --partition=ds_l40s --tmp_dir=pointer_to/cache/ --dest_dir=pointer_to/data/cub
```

## Train

### Basic trainings

Single train:

```bash
python slurm/run.py --pyfile=train.py --jobname=cifar10_dit_edm --conf=configs/cifar10_dit_edm.yaml 
```

Train after removing datapoints specified in a .pt file

```bash
python slurm/run.py --pyfile=train.py --jobname=cifar10_dit_edm --conf=configs/cifar10_dit_edm.yaml data.remove_selected_datapoints=fn_samples_to_remove.pt
```

To run the full pipeline (for example, cifar10-o_dit_edm using CLIP based attribution):
```
bash pipeline.sh cifar10-o_dit_edm clip
```

To generate the samples for attribution and reference set:
```
python slurm/run.py --pyfile=generate.py --jobname=generation --ngpus=1 --checkpoint=pointer_to/logs/cifar10-o_dit_edm/checkpoint_best.ckpt
```

To perform attribution based on a specific method:
```
python slurm/run.py --pyfile=attrib.py --jobname=attribution --ngpus=1 --checkpoint=pointer_to/logs/cifar10-o_dit_edm/checkpoint_best.ckpt --method=clip
```

### More elaborated trainings

Multisize train:

```bash
python train_multisize.py --conf=configs/cifar10-a_dit_edm.yaml --sizes=1024,2048,4096
```

## Generate & Eval (FID)

```bash
python slurm/run.py --pyfile=scripts/gen_fid/generate.py --jobname=generation --ngpus=8 --checkpoint=pointer_to/logs/cifar10_dit_edm/checkpoint_best.ckpt
python slurm/run.py --pyfile=scripts/gen_fid/fid.py --jobname=fid_calc --folder=pointer_to/logs/cifar10_dit_edm/samples
python slurm/run.py --pyfile=scripts/gen_fid/clip_scores.py --jobname=clip_score_calc --folder=pointer_to/logs/coco_dit_edm/samples
```

## Plots

```bash
python slurm/run.py --pyfile=plot_basic.py --jobname=plotting --partition=ds_l40s --checkpoint1=pointer_to/logs/cifar10_dit_edm/checkpoint_best.ckpt --checkpoint2=pointer_to/logs/cifar10_dit_edm/checkpoint_best.ckpt --seed=0
```
