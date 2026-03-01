# PEP8
# Standard library imports
import argparse
import json
import os
# Related third party imports
import cartopy.crs as ccrs
import cartopy.feature as cf
from cmcrameri import cm
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm, BoundaryNorm
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
import matplotlib.patches as mpatches
import matplotlib.path as mpath
import matplotlib.ticker as mticker
import matplotlib.tri as tri
import numpy as np
import pandas as pd

plt.rcParams['ytick.major.pad'] = 10
plt.rcParams['xtick.major.pad'] = 10
plt.rc('text', usetex=True)
plt.rcParams.update({
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}",
    "font.family": "sans-serif",
    "font.size": 15
})
fig_width = 1.5*12/2.54
fig_height = 1.5*fig_width*2/(1+np.sqrt(5))
colors_cmap = cm.batlow(np.linspace(0, 1, 20))


def make_rgb_transparent(rgb, bg_rgb, alpha):
    return [alpha * c1 + (1 - alpha) * c2
            for (c1, c2) in zip(rgb, bg_rgb)]