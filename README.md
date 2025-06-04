## Additional folder structure

Create a `pointer_to/` folder and then symlinks to cache/data/logs:

```
pointer_to/cache -> /group2/ds/projects/rethinkattrib/joan_cache/
pointer_to/data -> /group2/ds/projects/rethinkattrib/preproc_data/
pointer_to/logs -> /group2/ds/projects/rethinkattrib/joan_logs/
```

## Slurm script

By default, `slurm/run.py` will create a logs folder at `pointer_to/logs/<jobname>`, where `<jobname>` is the slurm job name provided by the user.

## Preprocessing script

CIFAR10:

```bash
python slurm/run.py --jobname=datapreproc --pyfile=scripts/preproc_data/cifar10.py --code_backup --tmp_dir=pointer_to/cache/ --dest_dir=pointer_to/data/cifar10
```

## Train

```bash
python slurm/run.py --pyfile=train.py --code_backup --jobname=cifar10_dit_edm --conf=configs/cifar10_dit_edm.yaml 
```