import sys, os, argparse
from omegaconf import OmegaConf
import torch, lightning, torchinfo
import importlib

from lib import flexdataset, augment, trainer_module
from utils import pytorch_utils, print_utils

###############################################################################
# Arguments
###############################################################################

# Load arguments
parser = argparse.ArgumentParser()
parser.add_argument("--conf", type=str, default=None, required=True)
parser.add_argument("--use_scratch", action="store_true")
parser.add_argument("--half_epochs", action="store_true")
args, args_extra = parser.parse_known_args()

# Load config
conf = OmegaConf.load(args.conf)

# Merge extra arguments into conf
conf = OmegaConf.merge(conf, OmegaConf.from_dotlist(args_extra))
conf.path.logs = conf.slurm.logpath
conf.data.path = conf.path.data
if args.half_epochs:
    conf.training.num_epochs = int(0.5 * conf.training.num_epochs)

###############################################################################
# PyTorch/Fabric
###############################################################################

# Init pytorch
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = True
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

# Common seed to have same model everywhere (for different rands per GPU see re-seed below)
fabric.print("Seed...")
fabric.barrier()
fabric.seed_everything(conf.seed, workers=True)

# Use scratch folder?
if args.use_scratch:
    fabric.print("Copying data to scratch folder...")
    lastpath = os.path.basename(os.path.normpath(conf.path.data))
    if fabric.is_global_zero:
        os.system("cp -r " + conf.path.data + " " + os.environ["SLURM_SCRATCH"])
    fabric.barrier()
    conf.path.data = os.path.join(os.environ["SLURM_SCRATCH"], lastpath)
    conf.data.path = conf.path.data

# Print config
fabric.print(print_utils.config_string(conf))

###############################################################################
# Data
###############################################################################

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
    ds_train.set_num_datapoints(conf.data.subsample_train, seed=conf.seed)
if conf.data.remove_selected_datapoints is not None:
    ds_train.remove_selected_datapoints(conf.data.remove_selected_datapoints)
ds_valid = flexdataset.Dataset(
    conf.data,
    conf.data.partition_valid,
    seed=conf.seed,
    augment=False,
    verbose=fabric.is_global_zero,
)

# Dataloaders
dl_train = torch.utils.data.DataLoader(
    ds_train,
    batch_size=conf.training.batch_size,
    shuffle=True,
    num_workers=conf.data.num_workers,
    drop_last=True,
    persistent_workers=False,
    pin_memory=True,
)
dl_valid = torch.utils.data.DataLoader(
    ds_valid,
    batch_size=conf.training.batch_size,
    shuffle=False,
    num_workers=conf.data.num_workers,
    drop_last=True,
    persistent_workers=False,
    pin_memory=True,
)
dl_train, dl_valid = fabric.setup_dataloaders(dl_train, dl_valid)

"""
# Data viz
import torchvision

for batch in dl_train:
    idx, x, y = batch
    x = x[: 8 * 8]
    xx = ds_train.denormalize(x)
    torchvision.utils.save_image(xx, "sample_batch.png", nrow=8)
    sys.exit()
# """

# Augmentations
augmentations = augment.Augmentations(conf.augmentation)

###############################################################################
# Model + Optim + Sched
###############################################################################

# Save config (skipped in runtime-test mode so existing configuration.yaml is
# never overwritten — test mode writes only runtime_test.json)
from utils.runtime_utils import runtime_test_epochs
fabric.print("Save config...")
if fabric.is_global_zero and not runtime_test_epochs():
    # tpost-only / cross-mount resume: the `a` stage's prepare_folder.py (which
    # normally creates this dir) may not have run locally — ensure it exists.
    os.makedirs(conf.path.logs, exist_ok=True)
    fn = os.path.join(conf.path.logs, "configuration.yaml")
    print("  " + fn)
    with open(fn, "w") as fh:
        fh.write(OmegaConf.to_yaml(conf))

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
if conf.training.ema is not None and conf.training.ema > 0:
    fabric.print("[Using EMA]")
    ema = pytorch_utils.copy_model(model)
else:
    ema = None

# Optional attribution embedding model
attrib_helper = None
if hasattr(conf, "attrib") and conf.attrib is not None and conf.attrib.enabled:
    from attribution.tide_utils import ActivationProbe, ProbeConfig
    from attribution.tide_utils import PoolingMLP, TwoTower, AttentionPool

    in_dim = getattr(conf.attrib, "in_dim", None)
    if in_dim is None:
        if conf.attrib.kind in ["denoised", "pred_noise"]:
            in_dim = int(ds_train.meta["image_size"][0])
            conf.attrib.in_dim = in_dim
        else:
            raise ValueError(
                "conf.attrib.in_dim must be set for residual features to avoid "
                "LazyLinear under DDP"
            )

    if conf.attrib.arch == "two_tower":
        attrib_model = TwoTower(
            in_dim=conf.attrib.in_dim,
            hidden_dim=conf.attrib.hidden_dim,
            out_dim=conf.attrib.out_dim,
            dropout=conf.attrib.dropout,
            interaction=getattr(conf.attrib, "interaction", "dot"),
        )
        two_tower = True
    else:
        attrib_model = PoolingMLP(
            in_dim=conf.attrib.in_dim,
            hidden_dim=conf.attrib.hidden_dim,
            out_dim=conf.attrib.out_dim,
            dropout=conf.attrib.dropout,
        )
        two_tower = False

    attrib_model = fabric.setup(attrib_model)
    probe = None
    attn_pool = None
    if conf.attrib.kind == "residual":
        probe_cfg = ProbeConfig(
            kind=conf.attrib.kind,
            module_name_contains=getattr(conf.attrib, "residual_patterns", None),
            detach=True,
        )
        probe = ActivationProbe(model, probe_cfg)
        if getattr(conf.attrib, 'use_attn_pool', True):
            attn_pool_dim = conf.model.arch.dit.num_channels if hasattr(conf, 'model') and hasattr(conf.model, 'arch') else in_dim
            attn_pool = AttentionPool(attn_pool_dim, num_heads=4)
            attn_pool = fabric.setup(attn_pool)

    attrib_helper = {
        "model": attrib_model,
        "probe": probe,
        "attn_pool": attn_pool,
        "kind": conf.attrib.kind,
        "temperature": conf.attrib.temperature,
        "loss_weight": conf.attrib.loss_weight,
        "detach_features": getattr(conf.attrib, "detach_features", True),
        "two_tower": two_tower,
        "num_views": getattr(conf.attrib, "num_views", 1),
        "conf_attrib": conf.attrib,
    }

# Init optimizer & scheduler
fabric.print("Init optimizer...")
optim = pytorch_utils.get_optimizer(conf.training.optim, model)
if attrib_helper is not None:
    optim.add_param_group({"params": attrib_helper["model"].parameters()})
    if attrib_helper["attn_pool"] is not None:
        optim.add_param_group({"params": attrib_helper["attn_pool"].parameters()})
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
from utils.path_utils import resolve_pointer_to
fn_ckpt = None
if conf.checkpoint is not None:
    fn_ckpt = resolve_pointer_to(conf.checkpoint)   # input → Dart shared-mount fallback
else:
    fn_ckpt_last, _, _ = trainer_module.get_checkpoint_names(conf.path.logs)
    # Auto-resume: prefer the run-local checkpoint; if absent (e.g. resuming a run
    # whose partial outputs live on the read-only shared mount), fall back there.
    fn_ckpt_last = resolve_pointer_to(fn_ckpt_last)
    if os.path.exists(fn_ckpt_last):
        fabric.print("Found last checkpoint")
        fn_ckpt = fn_ckpt_last

# Restore
if fn_ckpt is None:
    start_epoch = 0
    cost_best = None
else:
    fabric.print("Loading checkpoint...")
    state = pytorch_utils.create_state(
        model=model, ema=ema, optim=optim, sched=sched, conf=conf
    )
    fabric.load(fn_ckpt, state)
    model, ema, optim, sched, conf, start_epoch, cost_best = (
        pytorch_utils.retrieve_state(state)
    )
    fabric.print(f"  Loaded {fn_ckpt}")
    fabric.print(f"  [epoch={start_epoch}, cost_best={cost_best:.3f}]")

    if attrib_helper is not None:
        fn_attr = os.path.join(conf.path.logs, "attrib_model.pt")
        if not os.path.exists(fn_attr):
            raise RuntimeError(
                f"Resuming with attrib model but {fn_attr} not found. "
                "Cannot resume without the saved attribution MLP weights."
            )
        fabric.print("Loading attrib model...")
        attr_state = torch.load(fn_attr, map_location="cpu", weights_only=False)
        attrib_epoch = attr_state.get("epoch")
        if attrib_epoch != start_epoch:
            raise RuntimeError(
                f"attrib_model.pt epoch ({attrib_epoch}) does not match "
                f"diffusion checkpoint epoch ({start_epoch}). "
                "The checkpoints are out of sync."
            )
        m = attrib_helper["model"]
        (m.module if hasattr(m, "module") else m).load_state_dict(attr_state["model"])
        if attrib_helper.get("attn_pool") is not None and "attn_pool" in attr_state:
            p = attrib_helper["attn_pool"]
            (p.module if hasattr(p, "module") else p).load_state_dict(attr_state["attn_pool"])
        fabric.print(f"  Loaded attrib_model.pt (epoch={attrib_epoch})")

###############################################################################
# Train loop
###############################################################################

# Re-seed with global_rank to have truly different augmentations per GPU
fabric.print("Re-seed...")
fabric.barrier()
fabric.seed_everything(
    (start_epoch + 1) * (conf.seed + fabric.global_rank), workers=True
)

# Trainer init
fabric.print("Init trainer...")
trainer = trainer_module.Trainer(
    conf,
    fabric,
    model,
    ema,
    optim,
    sched,
    attrib_helper=attrib_helper,
    augment=augmentations,
    limit_batches=conf.limit_batches,
)

# Trainer launch
fabric.print("Train...")
stop, _ = trainer.run(
    dl_train,
    dl_valid,
    start_epoch=start_epoch,
    cost_best=cost_best,
)

# Done
if stop is None:
    fabric.print("Done!")
else:
    fabric.print(stop + " Stop.")

###############################################################################
