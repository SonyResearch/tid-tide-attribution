import sys, os, argparse
import importlib
from omegaconf import OmegaConf
import torch, lightning, torchvision
import math

sys.path.append(os.getcwd())
from lib import flexdataset
from utils import print_utils, pytorch_utils, image_utils

###############################################################################
# Arguments
###############################################################################

# Load arguments
parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=str, default=None, required=True)
parser.add_argument("--model", type=str, default="ema", required=False)
parser.add_argument("--folder_out", type=str, default="samples-gen_fid", required=False)
parser.add_argument("--num_gen", type=int, default=50000, required=False)
parser.add_argument("--num_examp", type=int, default=64, required=False)
parser.add_argument("--split", type=str, default="orig-test", required=False)
parser.add_argument("--batch_size", type=int, default=512, required=False)
parser.add_argument("--num_workers", type=int, default=8, required=False)
parser.add_argument("--seed", type=int, default=44, required=False)
args, args_extra = parser.parse_known_args()
log_path, _ = os.path.split(args.checkpoint)

# Load model config
conf = OmegaConf.load(os.path.join(log_path, "configuration.yaml"))

# Merge args into conf
args_sampler = []
args_other = []
for ae in args_extra:
    if ae.startswith("sampler."):
        args_sampler.append(ae.replace("sampler.", ""))
    else:
        args_other.append(ae)
conf = OmegaConf.merge(conf, OmegaConf.from_dotlist(args_other))

# Local variables
sampler_pars = OmegaConf.merge(conf.model.sampler, OmegaConf.from_dotlist(args_sampler))
samples_path = os.path.join(conf.path.logs, args.folder_out)

###############################################################################
# PyTorch/Fabric
###############################################################################

# Init pytorch
torch.backends.cudnn.benchmark = True  # seems it is same speed as False?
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
)
fabric.launch()
fabric.seed_everything(args.seed, workers=True)  # common seed same model in all GPUs

# Print config
fabric.print(print_utils.config_string(args, bar="=-"))
fabric.print(print_utils.config_string(sampler_pars, bar=" ="))

# Clear destination folders
if fabric.is_global_zero:
    if os.path.exists(samples_path):
        fabric.print("Clear samples folder...")
        fabric.print(f"  [{samples_path}]")
        os.system("rm -rf " + samples_path)
    os.makedirs(os.path.join(samples_path, "examples"), exist_ok=True)

# Save config
fabric.print("Save sampling parameters...")
if fabric.is_global_zero:
    with open(os.path.join(samples_path, "sampler_args.txt"), "w") as fh:
        fh.write(print_utils.config_string(args, bar=None))
    with open(os.path.join(samples_path, "sampler_pars.yaml"), "w") as fh:
        fh.write(OmegaConf.to_yaml(sampler_pars))

fabric.barrier()

###############################################################################
# Data
###############################################################################

# Datasets
fabric.print("Load data...")
ds_samples = flexdataset.Dataset(
    conf.data,
    args.split,
    seed=conf.seed,
    augment=False,
    return_extra=False,
    verbose=fabric.is_global_zero,
)
ds_samples.set_num_datapoints(args.num_gen, seed=args.seed)
ds_examples = flexdataset.Dataset(
    conf.data,
    args.split,
    seed=conf.seed,
    augment=False,
    return_extra=True,
    verbose=fabric.is_global_zero,
)
ds_examples.set_num_datapoints(args.num_examp, seed=args.seed)

# Dataloaders
dl_samples = torch.utils.data.DataLoader(
    ds_samples,
    batch_size=args.batch_size,
    shuffle=False,
    num_workers=args.num_workers,
    drop_last=False,
    persistent_workers=False,
    pin_memory=True,
)
dl_examples = torch.utils.data.DataLoader(
    ds_examples,
    batch_size=8,
    shuffle=False,
    num_workers=args.num_workers,
    drop_last=False,
    persistent_workers=False,
    pin_memory=True,
)

# Setup
dl_samples, dl_examples = fabric.setup_dataloaders(dl_samples, dl_examples)

###############################################################################
# Model
###############################################################################

# Init model
fabric.print("Init model...")
model_module = importlib.import_module("models." + conf.model.name)
with fabric.init_module():
    model = model_module.Model(conf.model, ds_samples.meta)
model = fabric.setup(model)
model.mark_forward_method("generate")
fabric.print(f"  [{pytorch_utils.count_model_parameters(model)*1e-6:.1f}M parameters]")
if conf.training.ema is not None and conf.training.ema > 0:
    ema = pytorch_utils.copy_model(model)
else:
    ema = None

# Load model
fabric.print("Load checkpoint...")
state = pytorch_utils.create_state(model=model, ema=ema)
fabric.load(args.checkpoint, state)
model, epoch, best = pytorch_utils.retrieve_state(state, [args.model, "epoch", "cost"])
fabric.print(f"  [epoch={epoch}, cost_best={best:.3f}]")
model.eval()

###############################################################################
# Generation
###############################################################################

# Inits
progbar = lambda it, desc=None: print_utils.myprogbar(
    it, desc=desc, leave=True, doit=fabric.is_global_zero
)
seeds_ex = torch.arange((args.num_examp // fabric.world_size + 1) * fabric.world_size)
seeds_ex = seeds_ex.view(fabric.world_size, -1)[fabric.global_rank]
seeds_gen = torch.arange((args.num_gen // fabric.world_size + 1) * fabric.world_size)
seeds_gen = seeds_gen.view(fabric.world_size, -1)[fabric.global_rank]

# Generate data
fabric.print("Generating...")
with torch.inference_mode():

    # Examples generation
    all_x = []
    fabric.barrier()
    i = 0
    for batch in progbar(dl_examples, desc="A few examples"):
        _, x, y, c = batch[:4]
        n = seeds_ex[i : i + len(x)]
        i += len(x)
        # Generate
        x = model.generate(
            y=y,
            rng=pytorch_utils.StackedRandomGenerator(seeds=n, device=x.device),
            num_samples=1,
            num_steps=sampler_pars.num_steps,
            cfg=sampler_pars.cfg,
            sigma_min=sampler_pars.sigma_min,
            sigma_max=sampler_pars.sigma_max,
            rho=sampler_pars.rho,
            S_churn=sampler_pars.S_churn,
            S_min=sampler_pars.S_min,
            S_max=sampler_pars.S_max,
            S_noise=sampler_pars.S_noise,
        )
        x = ds_samples.denormalize(x).cpu()
        all_x.append(x)
        fn = os.path.join(
            samples_path,
            "examples",
            str(n[0].item()).zfill(len(str(args.num_examp)))
            + "-"
            + str(n[-1].item()).zfill(len(str(args.num_examp)))
            + ".png",
        )
        image_utils.save_image_caption_list(c, x, fn)
    all_x = torch.cat(all_x, dim=0)
    fabric.barrier()
    all_x = pytorch_utils.gather_and_cat(fabric, all_x)
    if fabric.is_global_zero:
        fn = os.path.join(samples_path, "examples", "grid.png")
        image_utils.save_image_grid(all_x, fn)

    # Full bulk of samples generation
    samp_ref_x, samp_ref_y = [], []
    samp_gen_x, samp_gen_y = [], []
    fabric.barrier()
    i = 0
    for batch in progbar(dl_samples, desc="Full set"):
        _, x, y = batch
        n = seeds_gen[i : i + len(x)]
        i += len(x)
        # Real
        xu = ds_samples.denormalize(x, to_uint=True).cpu()
        yu = y.half().cpu()
        samp_ref_x.append(xu)
        samp_ref_y.append(yu)
        # Generated
        x = model.generate(
            y=y,
            rng=pytorch_utils.StackedRandomGenerator(seeds=n, device=x.device),
            num_samples=1,
            num_steps=sampler_pars.num_steps,
            cfg=sampler_pars.cfg,
            sigma_min=sampler_pars.sigma_min,
            sigma_max=sampler_pars.sigma_max,
            rho=sampler_pars.rho,
            S_churn=sampler_pars.S_churn,
            S_min=sampler_pars.S_min,
            S_max=sampler_pars.S_max,
            S_noise=sampler_pars.S_noise,
        )
        xu = ds_samples.denormalize(x, to_uint=True).cpu()
        yu = y.half().cpu()
        samp_gen_x.append(xu)
        samp_gen_y.append(yu)
    samp_ref_x = torch.cat(samp_ref_x, dim=0)
    samp_ref_y = torch.cat(samp_ref_y, dim=0)
    samp_gen_x = torch.cat(samp_gen_x, dim=0)
    samp_gen_y = torch.cat(samp_gen_y, dim=0)
    # Gather
    fabric.print("Gather...")
    fabric.barrier()
    samp_ref_x = pytorch_utils.gather_and_cat(fabric, samp_ref_x)
    samp_ref_y = pytorch_utils.gather_and_cat(fabric, samp_ref_y)
    samp_gen_x = pytorch_utils.gather_and_cat(fabric, samp_gen_x)
    samp_gen_y = pytorch_utils.gather_and_cat(fabric, samp_gen_y)
    # Save
    fabric.print("Save...")
    if fabric.is_global_zero:
        for suffix, xs, ys in zip(
            ["ref", "gen"], [samp_ref_x, samp_gen_x], [samp_ref_y, samp_gen_y]
        ):
            fn = os.path.join(samples_path, suffix + ".pt")
            torch.save([xs, ys], fn)

fabric.print("Done.")

###############################################################################
