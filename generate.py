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
parser.add_argument("--folder_out", type=str, default="attrib", required=False)
parser.add_argument("--num_examp", type=int, default=1000, required=False)
parser.add_argument("--num_gen", type=int, default=1000, required=False)
parser.add_argument("--split", type=str, default="orig-test", required=False)
parser.add_argument("--batch_size", type=int, default=128, required=False)
parser.add_argument("--num_workers", type=int, default=8, required=False)
parser.add_argument("--seed", type=int, default=44, required=False)
# parser.add_argument("--cfg", type=float, default=2.0, required=False)
# parser.add_argument("--num_steps", type=int, default=128, required=False)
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
# sampler_pars.cfg = args.cfg
# sampler_pars.num_steps = args.num_steps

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
    os.makedirs(samples_path, exist_ok=True)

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

# Setup
dl_samples = fabric.setup_dataloaders(dl_samples)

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

# for CIFAR10 now
labels = torch.arange(10)
labels = labels.repeat(1,100)[0]
targets = []
for ly in labels:
    y = torch.zeros(10, dtype=torch.float32)
    y[ly] = 1
    targets.append(y)
    
targets = torch.stack(targets)
# print(targets, targets.shape) 

# Generate data
fabric.print("Generating...")
with torch.inference_mode():
    # Examples generation
    all_x = []
    fabric.barrier()
    # Generate
    bs = 100
    for q in range(0, len(targets), bs):
        y_ = targets[q:q+bs]
        seeds_ = torch.arange(q,q+bs)
        x = model.generate(
            y=y_,
            rng=pytorch_utils.StackedRandomGenerator(seeds=seeds_, device="cuda"),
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
    all_x = torch.cat(all_x, dim=0)
    fabric.barrier()
    all_x = pytorch_utils.gather_and_cat(fabric, all_x)
    
    if fabric.is_global_zero:
        fn = os.path.join(samples_path, "grid_attrib.png")
        image_utils.save_image_grid(all_x[:100], fn)
        fn2 = os.path.join(samples_path, "grid_ref.png")
        image_utils.save_image_grid(all_x[100:], fn2)

        fn3 = os.path.join(samples_path, "gen_samples_attrib.pt")
        torch.save((all_x[:100],targets[:100]), fn3)
        fn4 = os.path.join(samples_path, "gen_samples_ref.pt")
        torch.save((all_x[100:],targets[100:]), fn4)

fabric.print("Done.")

###############################################################################
