# ---------------------------PRecover: plot_domains.py--------------------------- #
# Author: Miriam Simm                                                             #
# Email: miriam.simm@kit.edu                                                      #
# Description: Plotting scripts for the spatial domains of the two case studies:  #
# - ICE-POP domain (accumulated precipitation, DOM02)                             #
# - MOSAiC domain (sea ice fraction, DOM01)                                       #
# ------------------------------------------------------------------------------- #
# Usage:
#   python -m plotting.plot_domains \
#       --domain     icepop          # or: mosaic
#       --extpar     <path-to-extpar-file>
#       --data_path  <path-to-icon-run-directory>
#       --output_path <output-directory>
# =============================================================================

# TODO: runscript schreiben
# -needs name/path of grid file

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

    domain = args.domain
    # TODO: remove absolute paths -> link data repository and move data there
    # TODO: set --extpar to the extpar file for the ICEPOP domain:
    #       extpar_icon_grid_R19B07_DOM02_tiles.nc
    # TODO: add args.extpar_file
    # TODO: Add link to ICON directory? Should that be available on Zenodo? Then I dont have to add args.extpar_file and can just hardcode the path here.
    if domain == "icepop":
        # icon_grid = xr.open_dataset("/home/hk-project-aci/pz4990/extpar_dir_icepop/extpar_icon_grid_R19B07_DOM02_tiles.nc") # TODO: link data repository and move data there
        icon_grid = xr.open_dataset(args.extpar_file) # TODO: maybe change
        output = xr.open_mfdataset(f"{args.output_path}/NWP_LAM_DOM02*Z.nc") # TODO: add args.output_path -> ICON output
        z = output.tot_prec.values[-1, :] - output.tot_prec.values[0, :]
        boundaries = [0, 0.1, 1, 2, 3, 5, 8, 10, 15, 20, 30, 40, 50, 80, 100]
        norm = mpl.colors.BoundaryNorm(boundaries, ncolors=len(boundaries)-1)

    elif domain == "mosaic":
        icon_grid = xr.open_mfdataset(args.extpar_file) # TODO: maybe change
        # icon_grid = xr.open_mfdataset("/home/hk-project-aci/pz4990/extpar_dir_mosaic/extpar_iconR3B10_DOM01.nc")
        # ice_data = xr.open_dataset("/hkfs/work/workspace/scratch/pz4990-PRecover_case_studies/mosaic/icon_run_20200903_acc_10min/ICONCONST_icongrid_DOM01.nc")
        sea_ice_data = xr.open_dataset(f"{args.output_path}/ICONCONST_icongrid_DOM01.nc")
        z = sea_ice_data.fr_seaice.values
        boundaries = [
            0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
            0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0,
        ]
        norm = mpl.colors.BoundaryNorm(boundaries, ncolors=len(boundaries) - 1)

    else:
        raise ValueError(f"Unknown domain: {domain}. Choose 'icepop' or 'mosaic'.")

    lon = np.rad2deg(icon_grid.clon.values)
    lat = np.rad2deg(icon_grid.clat.values)
    lon_min, lon_max = lon.min(), lon.max()
    lat_min, lat_max = lat.min(), lat.max()
    print(f"{domain} domain — lon: [{lon_min:.2f}, {lon_max:.2f}], lat: [{lat_min:.2f}, {lat_max:.2f}]")

    if domain == "icepop":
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

        cmap = cm.navia.copy()
        cmap = cmap(np.linspace(0, 1.0, len(boundaries) - 1))
        cmap = mpl.colors.ListedColormap(cmap)

    elif domain == "mosaic":
        lon, lat, z = (
            ccrs.NorthPolarStereo(central_longitude=0.0)
            .transform_points(ccrs.PlateCarree(), lon, lat, z)
            .T
        )
        projection = ccrs.NorthPolarStereo(central_longitude=0.0)

        cmap = cm.oslo.copy()
        cmap = cmap(np.linspace(0, 0.9, len(boundaries) - 1))
        cmap = mpl.colors.ListedColormap(cmap)

    fig_width = 12 / 2.54
    fig, ax = plt.subplots(
        figsize=(fig_width, fig_width),
        subplot_kw={"projection": projection},
        layout="constrained",
    )
    ax.set_aspect("equal")

    im = ax.tricontourf(lon, lat, z, cmap=cmap, levels=boundaries, norm=norm, zorder=2)
    ax.coastlines(resolution="10m")
    ax.add_feature(cf.COASTLINE, linewidth=0.8, zorder=3)

    if domain == "mosaic":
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

    elif domain == "icepop":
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
        cbar = fig.colorbar(im, ax=ax, orientation='vertical', pad=0.05, ticks=boundaries)
        cbar.set_ticklabels(
            ["0", "0.1", "1", "2", "3", "5", "8", "10", "15", "20", "30", "40", "50", "80", "100"]
        )
        cbar.set_label("Accumulated precipitation amount / mm")
        ax.set_title("ICE-POP domain")

    fig_name = f"outputs/plots/{domain}_domain.png"
    fig.savefig(fig_name, dpi=300, bbox_extra_artists=(gl,), bbox_inches="tight")
    plt.clf()
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", type=str, required=True,
                        choices=["icepop", "mosaic"],
                        help="Case-study domain to plot.")
    parser.add_argument("--extpar", type=str, required=True,
                        help="Path to the extpar / ICON grid NetCDF file.")
    parser.add_argument("--data_path", type=str, required=True,
                        help="Path to the ICON run directory for the case study.")
    parser.add_argument("--output_path", type=str, required=True,
                        help="Directory where the output figure is saved.")
    parser.add_argument("--projection", type=str, default="plate",
                        choices=["plate", "lambert"],
                        help="Map projection (default: plate).")
    args = parser.parse_args()
    plot_domain(args)


if __name__ == "__main__":
    main()
