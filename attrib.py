import sys, os, argparse
from omegaconf import OmegaConf
import torch, lightning, torchinfo
import importlib

sys.path.append(os.getcwd())    
from lib import flexdataset
from utils import pytorch_utils, print_utils
from attribution import clip_attrib, unlearning_attrib

###############################################################################
# Arguments
###############################################################################

# Load arguments
parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=str, default=None, required=True)
parser.add_argument("--folder_out", type=str, default="attrib", required=False)
parser.add_argument("--tag_gen", type=str, default="gen_samples_attrib", required=False)
parser.add_argument("--tag_ref", type=str, default="gen_samples_ref", required=False)
parser.add_argument("--method", type=str, default="clip", required=False)  # random, pixel, clip, unlearning...
parser.add_argument("--batch_size", type=int, default=20, required=False)  
parser.add_argument("--nworkers", type=int, default=4, required=False)
parser.add_argument("--device", type=str, default="cuda", required=False)
parser.add_argument("extra", nargs="*")
args = parser.parse_args()
print_utils.print_config(args, bar="==")
log_path, _ = os.path.split(args.checkpoint)


# Load model config
conf = OmegaConf.load(os.path.join(log_path, "configuration.yaml"))
conf.path.logs = conf.slurm.logpath
conf.data.path = conf.path.data

###############################################################################
# PyTorch/Fabric
###############################################################################

# Init pytorch
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = False
torch.set_float32_matmul_precision("medium")
torch.autograd.set_detect_anomaly(False)

# Init fabric
fabric = lightning.Fabric(
    accelerator="cuda",
    devices=conf.slurm.ngpus,
    num_nodes=conf.slurm.nnodes,
    strategy=lightning.fabric.strategies.DDPStrategy(broadcast_buffers=False),
    precision=conf.slurm.precision,
    loggers=pytorch_utils.get_logger(conf.path.logs),
)
fabric.launch()

# Print config
fabric.print(print_utils.config_string(conf))



###############################################################################
# Data
###############################################################################

# Local variables
samples_path = os.path.join(conf.path.logs, args.folder_out)
method_path = os.path.join(conf.path.logs, args.folder_out, args.method)

if os.path.exists(method_path):
    fabric.print("Method folder exists...")
    fabric.print(f"  [{method_path}]")
else:
    os.makedirs(os.path.join(method_path), exist_ok=True)

# Data
print("Loading generated samples from attribution set...")
fn_gen = os.path.join(samples_path, args.tag_gen + ".pt")
samp_gen_attrib = torch.load(fn_gen, weights_only=True)
print(" ", samp_gen_attrib[0].size())

print("Loading generated samples from reference set...")
fn_gen2 = os.path.join(samples_path, args.tag_ref + ".pt")
samp_gen_ref = torch.load(fn_gen2, weights_only=True)
print(" ", samp_gen_ref[0].size())


# Datasets
fabric.print("Load data...")
ds_train = flexdataset.Dataset(
    conf.data,
    conf.data.partition_train,
    seed=conf.seed,
    augment=True,
    verbose=fabric.is_global_zero,
)
if conf.data.subsample_train is not None:
    ds_train.set_num_datapoints(conf.data.subsample_train)

# Dataloaders
dl_train = torch.utils.data.DataLoader(
    ds_train,
    batch_size=args.batch_size,
    shuffle=False,
    num_workers=conf.data.num_workers,
    drop_last=False,
    persistent_workers=False,
    pin_memory=False,
)
dl_train = fabric.setup_dataloaders(dl_train)

progbar = lambda it, desc=None: print_utils.myprogbar(
    it, desc=desc, leave=True, doit=fabric.is_global_zero
)

# Init model
fabric.print("Init model...")
model_module = importlib.import_module("models." + conf.model.name)
with fabric.init_module():
    model = model_module.Model(conf.model, ds_train.meta)
if fabric.is_global_zero:
    torchinfo.summary(
        model,
        depth=1,
        col_names=["num_params", "params_percent"],
        col_width=20,
        mode="train",
    )
model = fabric.setup(model)
# model.mark_forward_method('loss')

if conf.training.ema is not None and conf.training.ema > 0:
    fabric.print("[Using EMA]")
    ema = pytorch_utils.copy_model(model)
else:
    ema = None

# Init optimizer & scheduler
fabric.print("Init optimizer...")
optim = pytorch_utils.get_optimizer(conf.training.optim, model)
optim = fabric.setup_optimizers(optim)
sched, _ = pytorch_utils.get_scheduler(
    conf.training.optim,
    optim,
    epochs=conf.training.num_epochs,
    mode=conf.training.monitor.mode,
)

###############################################################################
# Checkpointing
###############################################################################

# Is there a previous checkpoint?
fn_ckpt = None
if conf.checkpoint is not None:
    fn_ckpt = conf.checkpoint
else:
    fn_ckpt = os.path.join(conf.path.logs, "checkpoint_best.ckpt")
    if os.path.exists(fn_ckpt):
        fabric.print("Found best checkpoint")
        fn_ckpt = fn_ckpt

# Restore
if fn_ckpt is None:
    start_epoch = 0
    cost_best = None
else:
    fabric.print("Loading checkpoint...")
    state = pytorch_utils.create_state(model=model, ema=ema)
    fabric.load(fn_ckpt, state)
    model, ema, optim, sched, conf, start_epoch, cost_best = (
        pytorch_utils.retrieve_state(state)
    )
    fabric.print(f"  Loaded {fn_ckpt}")
    fabric.print(f"  [epoch={start_epoch}, cost_best={cost_best:.3f}]")

# Re-seed with global_rank to have truly different augmentations per GPU
fabric.print("Re-seed...")
fabric.barrier()
fabric.seed_everything(
    (start_epoch + 1) * (conf.seed + fabric.global_rank), workers=True
)

if args.method == "clip":
    attribution_method = clip_attrib.CLIPAttrib(conf, fabric, model)
elif args.method == "unlearning":
    attribution_method = unlearning_attrib.UnlearningAttrib(conf, fabric, model)

fabric.print(f"Running {args.method} based attribution method")
attribution_method.run(ds_train, dl_train, method_path, samp_gen_attrib, samp_gen_ref)

fabric.print("Done!")
