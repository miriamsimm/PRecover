# --------------------------------PRecover: plot_radolan.py------------------------------- #
# Author: Miriam Simm                                                                      #
# Email: miriam.simm@kit.edu                                                               #
# Description: Plotting script for 24 h accumulated precipitation from DWD RADOLAN-SF data #
#              over the ICON-D2 domain as a spatial map.                                   #
#
# Note: This script requires wradlib (https://wradlib.org).
#
# ---------------------------------------------------------------------------------------- #
# Usage:
#   python -m plotting.plot_radolan \
#       --radolan_start  <path/to/raa01-sf_10000-2306222350-dwd---bin> \
#       --radolan_end    <path/to/raa01-sf_10000-2306232350-dwd---bin> \
#       --output_path    <output-directory>

# TODO: runscript schreiben

import argparse
import cartopy.crs as ccrs
import cartopy.feature as cf
from cmcrameri import cm
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.tri as tri
import numpy as np
import xarray as xr
try:
    import wradlib as wrl
except ImportError as exc:
    raise ImportError(
        "wradlib is required for plot_radolan.py. "
        "Install it with: pip install wradlib"
    ) from exc

plt.rcParams["ytick.major.pad"] = 10
plt.rcParams["xtick.major.pad"] = 10
plt.rcParams.update(
    {
        "text.usetex": True,
        "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}",
        "font.family": "sans-serif",
        "font.size": 16,
    }
)


def plot_radolan(args):
    """ Plot 24 h accumulated precipitation from RADOLAN-SF data over the ICON-D2 domain.
    Figure 2 in the manuscript.

    Parameters
    ----------
    args: command line arguments

    """
    # ---------------Read RADOLAN grid coordinates (900 × 900 grid, WGS84)--------------- #
    radolan_grid_xy = wrl.georef.get_radolan_grid(900, 900, wgs84=True, mode="radolan")
    lon = radolan_grid_xy[:, :, 0].flatten()
    lat = radolan_grid_xy[:, :, 1].flatten()

    # ---------------Read RADOLAN-SF data--------------- #
    # SF is the 24 h accumulated precipitation in 0.1 mm units.
    data = xr.open_mfdataset(args.radolan_file, engine="radolan", decode_cf=False)
    z = data.SF.values.flatten() * 0.1  # Scale factor 0.1 applied to convert to mm
    data.close()

    print(f"Precipitation range: [{z.min():.2f}, {z.max():.2f}] mm")
    print(f"Grid shape: lon={lon.shape}, lat={lat.shape}")

    boundaries = [0, 0.1, 1, 2, 3, 5, 8, 10, 15, 20, 30, 40, 50, 80, 100]
    norm = matplotlib.colors.BoundaryNorm(boundaries, ncolors=len(boundaries) - 1)
    cmap = cm.navia(np.linspace(0, 1.0, len(boundaries) - 1))[::-1]
    cmap = matplotlib.colors.ListedColormap(cmap)

    lon_min, lon_max = lon.min(), lon.max()
    lat_min, lat_max = lat.min(), lat.max()
    print(f"Domain — lon: [{lon_min:.2f}, {lon_max:.2f}], lat: [{lat_min:.2f}, {lat_max:.2f}]")

    fig_size = 12 / 2.54
    projection = ccrs.PlateCarree()

    fig, ax = plt.subplots(
        figsize=(fig_size, fig_size),
        subplot_kw={"projection": projection},
        layout="constrained",
    )
    ax.set_aspect("equal")

    im = ax.tricontourf(
        tri.Triangulation(lon, lat),
        z,
        transform=projection,
        cmap=cmap,
        levels=boundaries,
        norm=norm,
        zorder=2
    )
    ax.coastlines(resolution="10m")
    ax.add_feature(cf.COASTLINE, linewidth=0.8, zorder=3)

    gl = ax.gridlines(
        draw_labels=True,
        x_inline=False,
        y_inline=False,
        linewidth=0.5,
        color="k",
        linestyle="--",
        crs=ccrs.PlateCarree(),
        zorder=10,
    )
    gl.xlabel_style = {'color': 'black', 'rotation': 0, 'ha': 'center'}
    gl.right_labels = gl.top_labels = False

    cbar = fig.colorbar(im, ax=ax, orientation='horizontal', pad=0.05, ticks=boundaries)
    cbar.set_ticklabels(
        ["0", "0.1", "1", "2", "3", "5", "8", "10", "15", "20", "30", "40", "50", "80", "100"]
    )
    cbar.set_label("Accumulated precipitation amount / mm")
    ax.set_title("ICON-D2 domain")
    fig_name = "outputs/plots/radolan_icond2.png"  # TODO: unsure if this path works
    fig.savefig(fig_name, dpi=300, bbox_extra_artists=(gl,), bbox_inches="tight")
    plt.clf()
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="Plot 24 h accumulated precipitation from RADOLAN-SF data."
    )
    parser.add_argument(
        "--radolan_file", type=str, required=True,
        help="Path to the RADOLAN-SF file at the end of the 24 h period "
             "(e.g. raa01-sf_10000-2306232350-dwd---bin).",
    )
    parser.add_argument(
        "--output_path", type=str, required=True,
        help="Directory where the output PNG is saved.",
    )
    args = parser.parse_args()
    plot_radolan(args)


if __name__ == "__main__":
    main()
