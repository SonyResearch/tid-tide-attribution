## Preprocessing script

CIFAR10:

```bash
python slurm/run.py --jobname=datapreproc --logpath=pointer_to/logs/erase --pyfile=scripts/preproc_data/cifar10.py --code_backup --tmp_dir=pointer_to/cache/ --dest_dir=pointer_to/data/cifar10
```
