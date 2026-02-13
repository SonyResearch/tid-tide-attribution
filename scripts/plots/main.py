import sys

import dist_distrib

# Define global variables
cfg = {
    "path_out": "pointer_to/plots/",
    "ext_out": "png",
    "cm2i": 0.3937,
    "height": 5,
    "width": 6,
    "linewidth": 1,
    "labelsize": 6,
    "fontsize": 8,
}

# Call subscripts
dist_distrib.run(cfg)
