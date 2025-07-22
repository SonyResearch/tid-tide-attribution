#!/bin/bash

job=$1
attr=$2

python slurm/run.py --pyfile=train.py --jobname="$job" --conf=configs/"$job".yaml
python slurm/run.py --pyfile=generate.py --jobname=generation --ngpus=1 --checkpoint=pointer_to/logs/"$job"/checkpoint_best.ckpt
python slurm/run.py --pyfile=attrib.py --jobname=attribution --ngpus=1 --checkpoint=pointer_to/logs/"$job"/checkpoint_best.ckpt --method="$attr"
python slurm/run.py --pyfile=train.py --jobname="$job"_attrib_"$attr" --conf=configs/"$job".yaml data.remove_selected_datapoints=pointer_to/logs/"$job"/attrib/"$attr"/remove_idx_train_top5000.pt
python slurm/run.py --pyfile=generate.py --jobname=generation --ngpus=1 --checkpoint=pointer_to/logs/"$job"_attrib_"${attr}"/checkpoint_best.ckpt
