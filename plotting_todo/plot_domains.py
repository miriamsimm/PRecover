# PEP8
# Standard library imports
import argparse
from os.path import join
# Related third party imports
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


def plot_domain(args, domain, projection_type=None):
    # TODO: remove absolute paths -> link data repository and move data there
    if domain == "icepop":
        icon_grid = xr.open_dataset("/home/hk-project-aci/pz4990/extpar_dir_icepop/extpar_icon_grid_R19B07_DOM02_tiles.nc")
        path_output = "/hkfs/work/workspace/scratch/pz4990-PRecover_case_studies/icepop/icon_run_20180307_acc_10min/"
        output = xr.open_mfdataset(join(path_output + '/NWP_LAM_DOM02*Z.nc'))
        z = output.tot_prec.values[-1, :] - output.tot_prec.values[0, :]
        boundaries = [0, 0.1, 1, 2, 3, 5, 8, 10, 12, 16, 20, 25, 30, 40, 50, 60, 70, 100, 200]
        norm = mpl.colors.BoundaryNorm(boundaries, ncolors=len(boundaries)-1)
    elif domain == "mosaic":
        icon_grid = xr.open_mfdataset("/home/hk-project-aci/pz4990/extpar_dir_mosaic/extpar_iconR3B10_DOM01.nc")
        ice_data = xr.open_dataset("/hkfs/work/workspace/scratch/pz4990-PRecover_case_studies/mosaic/icon_run_20200903_acc_10min/ICONCONST_icongrid_DOM01.nc")
        z = ice_data.fr_seaice.values
        boundaries = [
            0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
            0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0
        ]
        norm = mpl.colors.BoundaryNorm(boundaries, ncolors=len(boundaries)-1)

    lon = np.rad2deg(icon_grid.clon.values)
    lat = np.rad2deg(icon_grid.clat.values)
    lon_min, lon_max = lon.min(), lon.max()
    lat_min, lat_max = lat.min(), lat.max()

    print(f"{domain} domain lon range: {lon_min} to {lon_max}")
    print(f"{domain} domain lat range: {lat_min} to {lat_max}")

    if domain == "icepop" or domain == "tracer":
        if projection_type == "lambert":
            lon_center = 0.5*(lon_min + lon_max)
            lat_center = 0.5*(lat_min + lat_max)
            std_parallels = (lat_min, lat_max)

            projection = ccrs.LambertConformal(
                central_longitude=lon_center,
                central_latitude=lat_center,
                standard_parallels=std_parallels
            )
            fig_name = f"{args.output_path}/{domain}_domain_lambert.png"
        else:
            projection = ccrs.PlateCarree()
            fig_name = f"{args.output_path}/{domain}_domain.png"
    elif domain == "mosaic":
        lon, lat, z = ccrs.NorthPolarStereo(central_longitude=0.0).transform_points(ccrs.PlateCarree(), lon, lat, z).T
        projection = ccrs.NorthPolarStereo(central_longitude=0.0)
        fig_name = f"{args.output_path}/{domain}_domain.png"

    fig_width = 12/2.54
    fig, ax = plt.subplots(figsize=(fig_width, fig_width), subplot_kw={'projection': projection}, layout='constrained')
    ax.set_aspect("equal")

    if domain == "icepop" or domain == "tracer":
        cmap = cm.navia.copy()
        cmap = cmap(np.linspace(0, 1.0, len(boundaries)-1))
        cmap = mpl.colors.ListedColormap(cmap)
    else:
        cmap = cm.oslo.copy()
        cmap = cmap(np.linspace(0, 0.9, len(boundaries)-1))
        cmap = mpl.colors.ListedColormap(cmap)

    im = ax.tricontourf(
        lon, lat,
        z,
        cmap=cmap,
        levels=boundaries,  # 20 if domain == "mosaic" else
        norm=norm,  # if domain == "icepop" else None,
        zorder=2
    )
    ax.coastlines(resolution="10m")
    ax.add_feature(cf.COASTLINE, linewidth=0.8, zorder=3)

    if domain == "mosaic":
        gl = ax.gridlines(
            draw_labels=True,
            x_inline=False,
            y_inline=True,
            linewidth=0.5,
            color='k',
            linestyle='--',
            crs=ccrs.PlateCarree(),
            zorder=10
        )
        gl.xlines = True
        gl.xlocator = mticker.FixedLocator([-120, -60, 0, 60, 120, 180])
        gl.xlabel_style = {
            'color': 'black',
            'rotation': "horizontal",
            'ha': 'center'
        }
        gl.xpadding = 8
        gl.ylines = True
        gl.ylocator = mticker.FixedLocator([85, 86, 87, 88, 89, 90])
        theta = np.linspace(0, 2*np.pi, 100)
        center, radius = [0.5, 0.5], 0.5
        verts = np.vstack([np.sin(theta), np.cos(theta)]).T
        circle = mpath.Path(verts*radius + center)
        ax.set_boundary(circle, transform=ax.transAxes)
        cbar = fig.colorbar(im, ax=ax, orientation='vertical', pad=0.05, shrink=0.633, ticks=boundaries[::2])
        cbar.set_ticklabels(["0.0", "0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "1.0"])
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
        cbar = fig.colorbar(im, ax=ax, orientation='vertical', pad=0.05, shrink=0.636, ticks=boundaries)
        cbar.set_ticklabels(
            ["0", "0.1", "1", "2", "3", "5", "8", "10", "12", "16", "20", "25", "30", "40", "50", "60", "70", "100", "200"]
        )
        cbar.set_label("Accumulated precipitation amount / mm")
        ax.set_title("ICE-POP domain")
    else:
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
        cbar = fig.colorbar(im, ax=ax, orientation='vertical', pad=0.05, shrink=0.64, ticks=boundaries)
        cbar.set_ticklabels(["0", "0.1", "1", "2", "3", "4", "6", "8", "10", "12", "14", "16", "18", "20", "23", "26", "30", "40", "50", "60", "70", "100", "200"])
        cbar.set_label("Accumulated precipitation amount / mm")
        ax.set_title("ICON-D2 domain")
    fig.savefig(fig_name, dpi=300, bbox_extra_artists=(gl,), bbox_inches="tight")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str)
    parser.add_argument("--output_path", type=str)
    parser.add_argument("--config")
    args = parser.parse_args()

    plot_domain(args, "icepop", projection_type="plate")
    plot_domain(args, "mosaic")


if __name__ == "__main__":
    main()