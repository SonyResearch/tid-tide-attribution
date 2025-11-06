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

## Preprocessing script

CIFAR10:

```bash
OMP_NUM_THREADS=1 python scripts/preproc_data/cifar10.py --tmp_dir=pointer_to/cache/ --dest_dir=pointer_to/data/cifar10
```

CelebA:

```bash
OMP_NUM_THREADS=1 python scripts/preproc_data/celeba.py --source_dir=/group2/ds/data/CelebA/ --dest_dir=pointer_to/data/celeba
```

COCO: 

```bash
srun --export ALL,OMP_NUM_THREADS=1 --unbuffered --job-name preproc_coco --partition ds_l40s --nodes 1 --gres gpu:1 python scripts/preproc_data/coco.py --tmp_dir=pointer_to/cache/ --dest_dir=pointer_to/data/coco/
```

WikiArt:
```bash
OMP_NUM_THREADS=1 python scripts/preproc_data/wikiart.py --source_dir=/group2/ds/data/wikiart/ --dest_dir=pointer_to/data/wikiart/
```


CUB200
```bash
python slurm/run.py --pyfile=scripts/preproc_data/cub.py --jobname=datapreproc --partition=ds_l40s --tmp_dir=pointer_to/cache/ --dest_dir=pointer_to/data/cub
```
CIFAR2:
```bash
python slurm/run.py --pyfile=scripts/preproc_data/cifar2.py --jobname=datapreproc --partition=ds_l40s --tmp_dir=pointer_to/cache/ --dest_dir=pointer_to/data/cifar2
```

## Full pipeline

To run the full pipeline, do:
```bash
python pipeline.py --what=tpre,gpre,a,tpost,gpost --job=cifar10-o_dit_edm --data_seed=1 --attrib=random
```
where:
* `tpre` means training of the first model
* `gpre` means generation for the first model
* `a` means compute attribution
* `tpost` means training of the second model
* `gpost` means generation for the second model
and then copy-paste the slurm command (and modify it if needed).

To run the eval script:
```bash
python eval.py --jobs=cifar2-o_dit_edm_ds1,cifar2-o_dit_edm_ds2 --methods=random,unlearning,dtrak --num_attrib=10 --metrics=cossim
```
or, better:
```bash
srun --export ALL,OMP_NUM_THREADS=1 --unbuffered --job-name eval --partition ds --nodes 1 --gres gpu:1 python eval.py --jobs=cifar10_dit_edm_s1_k2.0_na20_sb0,cifar10_dit_edm_s2_k2.0_na20_sb0 --methods=random,stj,stj2
```

---


Old stuff?



## Slurm script

By default, `slurm/run.py` will create a logs folder at `pointer_to/logs/<jobname>`, where `<jobname>` is the slurm job name provided by the user.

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

### More elaborated trainings

Multisize train:

```bash
python train_multisize.py --conf=configs/cifar10-a_dit_edm.yaml --sizes=1024,2048,4096
```

## Generate & Eval (FID)

```bash
python slurm/run.py --pyfile=scripts/gen_fid/generate.py --jobname=generation --ngpus=8 --checkpoint=pointer_to/logs/cifar10_dit_edm/checkpoint_best.ckpt
python slurm/run.py --pyfile=scripts/gen_fid/fid.py --jobname=fid_calc --folder=pointer_to/logs/cifar10_dit_edm/samples-gen_fid
python slurm/run.py --pyfile=scripts/gen_fid/clip_scores.py --jobname=clip_score_calc --folder=pointer_to/logs/coco_dit_edm/samples-gen_fid
```

## Plots

```bash
python slurm/run.py --pyfile=plot_basic.py --jobname=plotting --partition=ds_l40s --checkpoint1=pointer_to/logs/cifar10_dit_edm/checkpoint_best.ckpt --checkpoint2=pointer_to/logs/cifar10_dit_edm/checkpoint_best.ckpt --seed=0
```
