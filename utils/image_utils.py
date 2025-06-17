import sys
import torch, torchvision
import math
from matplotlib import pyplot as plt
from einops import rearrange

###############################################################################


def save_image_grid(images, filename, ncols=None):
    assert images.ndim == 4
    images = images.cpu()
    if images.dtype == torch.uint8:
        images = images.float() / 255
    if ncols is None:
        ncols = math.ceil(len(images) ** 0.5)
    torchvision.utils.save_image(images, filename, nrow=ncols)


###############################################################################


def save_image_caption_list(captions, images, filename):
    assert len(captions) == len(images)
    assert images.ndim == 4 or images.ndim == 5
    images = images.cpu()
    if images.ndim == 4:
        images = rearrange(images, "b c h w -> b h w c")
    else:
        images = rearrange(images, "b1 b2 c h w -> b1 b2 h w c")
    # get dims
    nrows = len(images)
    if images.ndim == 4:
        ncols = 1
    else:
        ncols = images.size(1)
    # plot
    fig, ax = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        sharey=True,
        figsize=(max(5, 1.5 * ncols), 1.05 * nrows),
    )
    for i in range(nrows):
        if ncols == 1:
            ax[i].imshow(images[i], origin="upper", interpolation="nearest")
            ax[i].axis("off")
            ax[i].set_title(captions[i], fontsize=9)
        else:
            for j in range(ncols):
                ax[i, j].imshow(images[i, j], origin="upper", interpolation="nearest")
                ax[i, j].axis("off")
            ax[i, ncols // 2].set_title(captions[i], fontsize=9)
    plt.tight_layout()
    plt.savefig(filename)


###############################################################################
