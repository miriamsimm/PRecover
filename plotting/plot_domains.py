# ---------------------------PRecover: plot_domains.py--------------------------- #
# Author: Miriam Simm                                                             #
# Email: miriam.simm@kit.edu                                                      #
# Description: Plotting scripts for the spatial domains of the two case studies:  #
# - ICE-POP domain (accumulated precipitation, DOM02)                             #
# - MOSAiC domain (sea ice fraction, DOM01)                                       #
# Usage via scripts/create_plots.sh (adjust paths and parameters in the script).  #
# ------------------------------------------------------------------------------- #

import argparse
import cartopy.crs as ccrs
import cartopy.feature as cf
from cmcrameri import cm
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.path as mpath
import matplotlib.ticker as mticker
import numpy as np
import xarray as xr

plt.rcParams['ytick.major.pad'] = 10
plt.rcParams['xtick.major.pad'] = 10
plt.rcParams.update(
    {
        "text.usetex": True,
        "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}",
        "font.family": "sans-serif",
        "font.size": 16,
    }
)


def plot_domain(args):
    """ Plot ICEPOP and MOSAiC domains (accumulated precipitation, sea ice fraction).
    Figure 3 and 4 in the manuscript.

    Parameters
    ----------
    args: command line arguments

    """

    if args.domain == "icepop":
        icon_grid = xr.open_dataset(args.extpar_path)
        output = xr.open_mfdataset(f"{args.icon_input_path}/NWP_LAM_DOM02*Z.nc")
        z = output.tot_prec.values[-1, :] - output.tot_prec.values[0, :]
        boundaries = [0, 0.1, 1, 2, 3, 5, 8, 10, 15, 20, 30, 40, 50, 80, 100]
        norm = mpl.colors.BoundaryNorm(boundaries, ncolors=len(boundaries)-1)

    elif args.domain == "mosaic":
        icon_grid = xr.open_mfdataset(args.extpar_path)
        sea_ice_data = xr.open_dataset(f"{args.icon_input_path}/ICONCONST_icongrid_DOM01.nc")
        z = sea_ice_data.fr_seaice.values
        boundaries = [
            0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
            0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0,
        ]
        norm = mpl.colors.BoundaryNorm(boundaries, ncolors=len(boundaries) - 1)

    else:
        raise ValueError(f"Unknown domain: {args.domain}. Choose 'icepop' or 'mosaic'.")

    lon = np.rad2deg(icon_grid.clon.values)
    lat = np.rad2deg(icon_grid.clat.values)
    lon_min, lon_max = lon.min(), lon.max()
    lat_min, lat_max = lat.min(), lat.max()
    print(f"{args.domain} domain — lon: [{lon_min:.2f}, {lon_max:.2f}], lat: [{lat_min:.2f}, {lat_max:.2f}]")

    if args.domain == "icepop":
        if args.projection == "lambert":
            lon_center = 0.5 * (lon_min + lon_max)
            lat_center = 0.5 * (lat_min + lat_max)
            projection = ccrs.LambertConformal(
                central_longitude=lon_center,
                central_latitude=lat_center,
                standard_parallels=(lat_min, lat_max),
            )
        else:
            projection = ccrs.PlateCarree()
        cmap = mpl.colors.ListedColormap(cm.navia(np.linspace(0, 1.0, len(boundaries) - 1))[::-1])

    elif args.domain == "mosaic":
        lon, lat, z = (
            ccrs.NorthPolarStereo(central_longitude=0.0)
            .transform_points(ccrs.PlateCarree(), lon, lat, z)
            .T
        )
        projection = ccrs.NorthPolarStereo(central_longitude=0.0)
        cmap = mpl.colors.ListedColormap(cm.oslo(np.linspace(0, 0.9, len(boundaries) - 1)))

    fig_width = 12 / 2.54
    fig_height = 0.8 * fig_width if args.domain == "mosaic" else fig_width
    fig, ax = plt.subplots(
        figsize=(fig_width, fig_height),
        subplot_kw={"projection": projection},
        layout="constrained",
    )
    ax.set_aspect("equal")

    im = ax.tricontourf(lon, lat, z, cmap=cmap, levels=boundaries, norm=norm, zorder=2)
    ax.coastlines(resolution="10m")
    ax.add_feature(cf.COASTLINE, linewidth=0.8, zorder=3)

    if args.domain == "mosaic":
        gl = ax.gridlines(
            draw_labels=True,
            x_inline=False,
            y_inline=True,
            linewidth=0.5,
            color="k",
            linestyle="--",
            crs=ccrs.PlateCarree(),
            zorder=10,
        )
        gl.xlines = True
        gl.xlocator = mticker.FixedLocator([-120, -60, 0, 60, 120, 180])
        gl.xlabel_style = {"color": "black", "rotation": "horizontal", "ha": "center"}
        gl.xpadding = 8
        gl.ylines = True
        gl.ylocator = mticker.FixedLocator([85, 86, 87, 88, 89, 90])
        theta = np.linspace(0, 2*np.pi, 100)
        center, radius = [0.5, 0.5], 0.5
        verts = np.vstack([np.sin(theta), np.cos(theta)]).T
        circle = mpath.Path(verts * radius + center)
        ax.set_boundary(circle, transform=ax.transAxes)
        cbar = fig.colorbar(
            im,
            ax=ax,
            orientation="vertical",
            pad=0.05,
            ticks=boundaries[::2],
        )
        cbar.set_ticklabels(
            ["0.0", "0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "1.0"]
        )
        cbar.set_label("Sea ice fraction")
        ax.set_title("MOSAiC domain")

    elif args.domain == "icepop":
        gl = ax.gridlines(
            draw_labels=True,
            x_inline=False,
            y_inline=False,
            linewidth=0.5,
            color='k',
            linestyle='--',
            crs=ccrs.PlateCarree(),
            zorder=10
        )
        gl.xlabel_style = {'color': 'black', 'rotation': 0, 'ha': 'center'}
        gl.right_labels = gl.top_labels = False
        cbar = fig.colorbar(im, ax=ax, orientation='horizontal', pad=0.05, ticks=boundaries)
        cbar.set_ticklabels(
            ["0", "0.1", "1", "2", "3", "5", "8", "10", "15", "20", "30", "40", "50", "80", "100"]
        )
        cbar.set_label("Accumulated precipitation amount / mm")
        ax.set_title("ICE-POP domain")

    fig_name = f"{args.plot_path}/{args.domain}_domain.png"
    fig.savefig(fig_name, dpi=300, bbox_extra_artists=(gl,), bbox_inches="tight")
    plt.clf()
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", type=str)
    parser.add_argument("--domain", type=str)
    parser.add_argument("--extpar_path", type=str)
    parser.add_argument("--projection")
    parser.add_argument("--icon_input_path", type=str)
    parser.add_argument("--plot_path", type=str)
    args = parser.parse_args()
    plot_domain(args)


if __name__ == "__main__":
    main()
