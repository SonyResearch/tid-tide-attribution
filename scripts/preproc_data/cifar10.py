import sys, os, argparse
import torch, torchvision
from tqdm import tqdm

"""
Datasets are stored in a folder with a metadata file (see below) and a
subfolder named "pt", nested by the last two indices...
"""

parser = argparse.ArgumentParser()
parser.add_argument("--tmp_dir", type=str, default=None, required=True)
parser.add_argument("--dest_dir", type=str, default=None, required=True)
parser.add_argument("--percent_sample", type=float, default=0.1, required=False)
parser.add_argument("--images_folder", type=str, default="pt_files", required=False)
args, args_extra = parser.parse_known_args()

args.dest_dir = os.path.abspath(args.dest_dir)
args.dest_dir_images = os.path.join(args.dest_dir, args.images_folder)

# Create folder structure
if os.path.exists(args.dest_dir):
    print("Clean destination folder...")
    os.system("rm -rf " + args.dest_dir)
os.makedirs(args.dest_dir_images)

# Get datasets
print("Extracting data...")
download = not os.path.exists(os.path.join(args.tmp_dir, "cifar-10-batches-py"))
ds_train = torchvision.datasets.CIFAR10(
    root=args.tmp_dir,
    train=True,
    download=download,
    transform=torchvision.transforms.ToTensor(),
)
ds_test = torchvision.datasets.CIFAR10(
    root=args.tmp_dir,
    train=False,
    download=download,
    transform=torchvision.transforms.ToTensor(),
)
strlen_idx = len(str(len(ds_train) + len(ds_test) - 1))

# Create metadata
metadata = {
    "dataset_name": "cifar10",
    "image_size": None,
    "image_mean": None,
    "image_std": None,
    "label_type": "class_single",  # one of ["class_single", "class_multi", "caption"]
    "num_samples": len(ds_train) + len(ds_test),
    "filenames": {
        "train": [],
        "test": [],
    },
    "label_len": None,
}

# Loop dataloaders
idx = 0
image_sample = []
max_label = -1
for split, dataset in zip(["train", "test"], [ds_train, ds_test]):
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=4,
        drop_last=False,
        persistent_workers=True,
        pin_memory=True,
    )
    for x, y in tqdm(dataloader, desc=split, ascii=True, ncols=80):
        x = x[0]
        y = y[0].item()
        # Images to uint8
        x = (x * 255).round().to(torch.uint8)
        # Sample
        if split == "train" and torch.rand(1).item() < args.percent_sample:
            image_sample.append(x)
        if y > max_label:
            max_label = y
        # Save
        idx_str = str(idx).zfill(strlen_idx)
        fn = os.path.join(args.dest_dir_images, idx_str[-3:], idx_str + ".pt")
        os.makedirs(os.path.split(fn)[0], exist_ok=True)
        torch.save([idx, x, y], fn)
        metadata["filenames"][split].append(fn)
        # Increase counter
        idx += 1

# Fill in missing metadata info
image_sample = torch.stack(image_sample, dim=0)
image_sample = image_sample.float() / 255
metadata["image_size"] = image_sample.size()[1:]
metadata["image_mean"] = image_sample.mean((0, 2, 3), keepdim=True).squeeze(0)
metadata["image_std"] = image_sample.std((0, 2, 3), keepdim=True).squeeze(0)
metadata["label_len"] = max_label + 1

# Save metadata
fn = os.path.join(args.dest_dir, "metadata.pt")
torch.save(metadata, fn)

print("Done!")
