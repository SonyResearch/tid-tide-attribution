import sys, os, argparse
import importlib
from omegaconf import OmegaConf
import torch, lightning
from tqdm import tqdm
from einops import rearrange

# import matplotlib.pyplot as plt

# sys.path.append(os.getcwd())
from lib import flexdataset
from utils import pytorch_utils, image_utils

# Load arguments
parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint1", type=str, default=None, required=True)
parser.add_argument("--checkpoint2", type=str, default=None, required=True)
parser.add_argument("--seed", type=int, default=44, required=True)
parser.add_argument("--model", type=str, default="ema", required=False)
parser.add_argument("--split", type=str, default="orig-test", required=False)
parser.add_argument(
    "--fn_out", type=str, default="pointer_to/plots/plot_dif.png", required=False
)
parser.add_argument("--num_samples", type=int, default=10, required=False)
# --- sampler
parser.add_argument("--num_steps", type=int, default=128, required=False)
parser.add_argument("--cfg", type=float, default=1.3, required=False)
parser.add_argument("--sigma_min", type=float, default=0.002, required=False)
parser.add_argument("--sigma_max", type=float, default=80.0, required=False)
parser.add_argument("--rho", type=float, default=7.0, required=False)
parser.add_argument("--S_churn", type=float, default=0.0, required=False)
parser.add_argument("--S_min", type=float, default=0.0, required=False)
parser.add_argument("--S_max", type=float, default=1000000000000.0, required=False)
parser.add_argument("--S_noise", type=float, default=1.0, required=False)
# Parse arguments
args, args_extra = parser.parse_known_args()

# Load model config
log_path, _ = os.path.split(args.checkpoint1)
conf1 = OmegaConf.load(os.path.join(log_path, "configuration.yaml"))
log_path, _ = os.path.split(args.checkpoint2)
conf2 = OmegaConf.load(os.path.join(log_path, "configuration.yaml"))

# Init pytorch
torch.backends.cudnn.benchmark = True  # seems it is same speed as False?
torch.backends.cudnn.deterministic = False
torch.set_float32_matmul_precision("medium")
torch.autograd.set_detect_anomaly(False)

# Init fabric
fabric = lightning.Fabric(
    accelerator="cuda",
    devices=1,
    num_nodes=1,
    strategy=lightning.fabric.strategies.DDPStrategy(broadcast_buffers=False),
    precision=conf1.slurm.precision,
)
fabric.launch()

# Init data
fabric.print("Init placeholder data...")
dataset = flexdataset.Dataset(
    conf1.data,
    args.split,
    seed=conf1.seed,
    augment=True,
    return_extra=True,
    verbose=fabric.is_global_zero,
)
dataset.set_num_datapoints(args.num_samples, seed=args.seed)
dataloader = torch.utils.data.DataLoader(
    dataset,
    batch_size=1,
    shuffle=False,
    num_workers=8,
    drop_last=False,
    persistent_workers=False,
    pin_memory=True,
)
dataloader = fabric.setup_dataloaders(dataloader)

# Init models
fabric.print("Init models...")
model_module1 = importlib.import_module("models." + conf1.model.name)
model_module2 = importlib.import_module("models." + conf2.model.name)
with fabric.init_module():
    model1 = model_module1.Model(conf1.model, dataset.meta)
    model2 = model_module2.Model(conf2.model, dataset.meta)
model1 = fabric.setup(model1)
model2 = fabric.setup(model2)
model1.mark_forward_method("generate")
model2.mark_forward_method("generate")
fabric.print(f"  [{pytorch_utils.count_model_parameters(model1)*1e-6:.1f}M parameters]")
fabric.print(f"  [{pytorch_utils.count_model_parameters(model2)*1e-6:.1f}M parameters]")
if conf1.training.ema is not None and conf1.training.ema > 0:
    ema1 = pytorch_utils.copy_model(model1)
else:
    ema1 = None
if conf2.training.ema is not None and conf2.training.ema > 0:
    ema2 = pytorch_utils.copy_model(model2)
else:
    ema2 = None

# Load model
fabric.print("Load checkpoints...")
state = pytorch_utils.create_state(model=model1, ema=ema1)
fabric.load(args.checkpoint1, state)
model1, epoch, best = pytorch_utils.retrieve_state(state, [args.model, "epoch", "cost"])
fabric.print(f"  [epoch={epoch}, cost_best={best:.3f}]")
model1.eval()
state = pytorch_utils.create_state(model=model2, ema=ema2)
fabric.load(args.checkpoint2, state)
model2, epoch, best = pytorch_utils.retrieve_state(state, [args.model, "epoch", "cost"])
fabric.print(f"  [epoch={epoch}, cost_best={best:.3f}]")
model2.eval()

# --- Aux funct ---


def get_tensor_and_collapse(extras, key):
    x = []
    for ex in extras:
        x.append(ex[key])
    return torch.cat(x, dim=0)


# -----------------

# ----- Generate ------
fabric.print("Sampling...")
with torch.inference_mode():
    captions = []
    samples = []
    seeds = args.seed + torch.arange(args.num_samples, dtype=torch.long)

    for name, model in zip(["model1", "model2a", "model2b"], [model1, model2, model2]):
        all_x = []
        all_c = []
        all_e = []
        i = 0
        for _, _, y, c in tqdm(dataloader, desc=name, ncols=80, ascii=True):
            n = seeds[i : i + len(y)]
            i += len(y)
            # Changes
            cfg = args.cfg
            Smin = args.S_min
            Smax = args.S_max
            rho = args.rho
            num_steps = args.num_steps
            if name == "model2a":
                y = y.roll(1, dims=-1)
            elif name == "model2b":
                cfg *= 1.5
                Smin *= 2
                Smax *= 0.1
                rho *= 1.2
                num_steps = num_steps // 2
            # Generate
            x, e = model.generate(
                y=y,
                rng=pytorch_utils.StackedRandomGenerator(seeds=n, device=y.device),
                num_samples=1,
                num_steps=args.num_steps,
                cfg=cfg,
                sigma_min=args.sigma_min,
                sigma_max=args.sigma_max,
                rho=args.rho,
                S_churn=args.S_churn,
                S_min=Smin,
                S_max=Smax,
                S_noise=args.S_noise,
                return_extra=True,
            )
            x = dataset.denormalize(x).cpu()
            all_c.append(c[0])
            all_x.append(x[0])
            all_e.append(e)
        all_x = torch.stack(all_x, dim=0)
        # all_exp = get_tensor_and_collapse(all_e, "expect1")
        captions.append(all_c)
        samples.append(all_x)

###############################################################################

# Plotting
fabric.print("Plotting...")
fn, ext = os.path.splitext(args.fn_out)
image_utils.save_image_tworows(samples[0], samples[1], "seed", "class", fn + "-c" + ext)
image_utils.save_image_tworows(samples[0], samples[2], "seed", "sched", fn + "-s" + ext)

###############################################################################

fabric.print("Done")
