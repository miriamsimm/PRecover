# ------------------------------PRecover: visualisation.py------------------------------ #
# Author: Miriam Simm                                                                    #
# Email: miriam.simm@kit.edu                                                             #
# Description: Plotting scripts for visualisation of ML predictions vs ICON model output #
# - Vertical profile plots (Fig. 15, Fig. 17, Fig. 19, Appendix)                         #
# - Spatial distribution plots (Fig. 16, Fig. 18, Fig. 20, Appendix)                     #
# -------------------------------------------------------------------------------------- #

# TODO: implement plotting_only argument to skip computation and load existing data for plotting (if available)
# TODO: convert --plotting_only to a store_true flag and implement it in the code
# TODO: check data_path, output_path, etc


import argparse
from datetime import datetime, timedelta
import json
import math
import os
from pathlib import Path
import cartopy.crs as ccrs
import cartopy.feature as cf
from cmcrameri import cm
import matplotlib.colors as mcolors
from matplotlib.colors import SymLogNorm, BoundaryNorm
from matplotlib.lines import Line2D
import matplotlib.path as mpath
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.tri as tri
import numpy as np
import pandas as pd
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

PROCESS_RATE_NAMES = {
    "d_qr_ac":      "QR_AC",
    "d_qr_acc":     "QR_ACC",
    "d_qnc_sc":     "QNC_SC",
    "d_qnr_sc":     "QNR_SC",
    "d_qnr_sc_pos": "QNR_SC_POS",
    "d_qnr_sc_neg": "QNR_SC_NEG",
    "d_qr_evap":    "QR_EVAP",
    "d_qi_homhet":  "QI_HET",
    "d_qr_rf":      "QR_RF",
    "d_qr_melt":    "QR_MELT",
    "d_qx_riming":  "QX_RIMING",
    "d_qi_dep":     "QI_DEP",
}


# ---------------Helper functions--------------- #
def preprocess(x, level, selected_variables):
    """ Select variables and a single height level, used in xr.open_mfdataset().
    """

    return x[selected_variables].isel(height=level - 1)


def get_level_bounds(args, process_rates):
    """ Get the height level bounds for a given process rate from config.json.
    Levels below the level bound are set to zero for ML predictions.

    Parameters
    ----------
    args: command line arguments
    process_rates: list of process rates (list of str)

    Returns
    ----------
    level_bounds: dict (keys: process rates, values: height level bounds)

    """

    config_path = Path(args.config).resolve()
    with open(config_path, "r") as f:
        params = json.load(f)
    level_bounds = {}
    for process_rate in process_rates:
        level_bound = params[process_rate]["level_bound"]
        if args.domain == "mosaic":
            level_bound = (level_bound - 3) if level_bound in (15, 9) else 21
        level_bounds[process_rate] = level_bound
    print(f"Level bounds: {level_bounds}")
    return level_bounds


def get_time_list(args):
    """ Get a list of YYYYMMDD_HHMMSS time steps the date of the case study.
    """

    time_interval = {
        "1min": 60, "5min": 300, "10min": 600, "30min": 1800, "60min": 3600
    }[args.timestep]
    start = args.date + "040000" if args.domain == "mosaic" else args.date + "000000"
    duration = 12 * 3600 if args.domain == "mosaic" else 24 * 3600
    return [
        (datetime.strptime(start, "%Y%m%d%H%M%S") + timedelta(seconds=t))
        .strftime("%Y%m%d_%H%M%S")
        for t in range(0, duration, time_interval)
    ]


def get_ticks(boundaries):
    """ Format list of boundary values as LaTeX tick labels.
    """

    ticks = []
    for b in boundaries:
        if b == 0:
            ticks.append(r"$0$")
        else:
            exp = int(np.log10(abs(b)))
            sign = "-" if b < 0 else ""
            ticks.append(
                rf"${sign}1.0$" if exp == 0 else rf"${sign}10^{{{exp}}}$"
            )
    return ticks


# ---------------Vertical profiles--------------- #
def vertical_profiles(args):  # TODO: make this as store true flag
    """ Plot mean vertical profiles of ICON model output vs ML prediction.

    Intermediate results are saved to a .npz file so that interrupted runs can be
    resumed. With the "--plotting_only" flag, the computation can be skipped and
    loaded directly from an existing .npz file (if available).

    """

    dom = "DOM02" if args.domain == "icepop" else "DOM01"
    process_rates = [item for item in args.process_rates.split(" ") if item.strip()]
    list_of_times = get_time_list(args)
    level_bounds = get_level_bounds(args, process_rates)

    dataset_grid = xr.open_mfdataset(
        f"{args.data_path}/icon_run_{args.date}_{args.integration_mode}_{args.timestep}/ICONCONST_icongrid_{dom}.nc"
    )
    heights = dataset_grid.z_ifc.values
    ncells = dataset_grid.ncells.values
    dataset_grid.close()

    filename = (
        f"{args.output_path}/data/results_vertical_profiles_{args.integration_mode}_{args.timestep}_{args.date}.npz"
    )
    if os.path.exists(filename):
        saved = np.load(filename, allow_pickle=True)
        avg_icon = saved["average_values_icon"]
        avg_pred = saved["average_values_prediction"]
        heights = saved["heights"]
        process_rates = saved["process_rates"]
        if args.plotting_only == "True":
            start_level = heights.shape[0]
            print(f"Loading existing data from {filename}, plotting only and no computation.")
        else:
            start_level = np.max(
                [np.nonzero(avg_icon[i, :])[-1][-1] for i in range(len(process_rates))]
                + [np.nonzero(avg_pred[i, :])[-1][-1] for i in range(len(process_rates))]
            ) + 1
        print(f"Resuming computation from level {start_level}.")
    else:
        start_level = 0
        avg_icon = np.zeros((len(process_rates), heights.shape[0]))
        avg_pred = np.zeros((len(process_rates), heights.shape[0]))

    # Compute averages per level
    for level in range(start_level, heights.shape[0] - 1):
        print(f"Processing level {level}/{heights.shape[0] - 1}")  # TODO: check if this is correct, -1 or -2?
        avg_icon_level = np.zeros((len(process_rates), len(list_of_times), len(ncells)))
        avg_pred_level = np.zeros((len(process_rates), len(list_of_times), len(ncells)))

        for t, date_time in enumerate(list_of_times):
            date, time = date_time.split("_")
            ICON_data = xr.open_mfdataset(
                (
                    f"{args.data_path}/icon_run_{args.date}_{args.integration_mode}_{args.timestep}/"
                    f"NWP_LAM_{dom}_{date}T{time}Z_rates.nc",
                ),
                combine='by_coords',
                preprocess=lambda x: preprocess(
                    x, level=level, selected_variables=process_rates
                ),
                data_vars='minimal',
                coords='minimal',
                compat='override',
                chunks='auto',
                parallel=True
            )
            for i, process_rate in enumerate(process_rates):
                avg_icon_level[i, t, :] = ICON_data[process_rate].values.flatten()
                if level < level_bounds[process_rate]:
                    avg_pred_level[i, t, :] = np.zeros(len(ncells))
                else:
                    try:
                        data = pd.read_parquet(
                            f"{args.prediction_path}/{process_rate}_{args.integration_mode}_{args.timestep}"
                            f"_{date_time}_results.parquet"
                        )
                        avg_pred_level[i, t, :] = data.loc[data["height"] == level, f"{process_rate}_predicted"].values
                    except FileNotFoundError:
                        print(f"Prediction data not found for level {level}.")
                        avg_pred_level[i, t, :] = np.zeros(len(ncells))*np.nan
            ICON_data.close()
            del ICON_data
        avg_icon[:, level] = np.nanmean(avg_icon_level, axis=(1, 2))
        avg_pred[:, level] = np.nanmean(avg_pred_level, axis=(1, 2))
        np.savez(
            filename,
            average_values_icon=avg_icon,
            average_values_prediction=avg_pred,
            heights=heights,
            process_rates=process_rates,
        )
        print(f"Saved intermediate results to {filename} (level {level}).")

    # Plot
    cm_colors = cm.batlow(np.linspace(0, 1, len(process_rates)))
    fig_width = 36 / 2.54
    fig_height = 1.2 * fig_width / (1 + np.sqrt(5))
    cols = max(4, len(process_rates))  # 4 if len(process_rates) > 4 else len(process_rates)
    rows = math.ceil(len(process_rates) / cols)

    fig, ax = plt.subplots(
        rows, cols, figsize=(fig_width, fig_height), layout="constrained", sharey="row"
    )
    ax = ax.flatten() if len(process_rates) > 1 else [ax]

    for i, process_rate in enumerate(process_rates):
        print(f"Plotting {process_rate} in subplot {i+1} of {len(process_rates)}")
        ax[i].plot(
            avg_icon[i, :], heights[:, 0], '--', color=cm_colors[i], markersize=3, linewidth=1.5
        )
        ax[i].plot(
            avg_pred[i, :], heights[:, 0], ".-", color=cm_colors[i], markersize=3, linewidth=1.5
        )
        ax[i].set_xlabel(
            rf"{PROCESS_RATE_NAMES[process_rate]} / "
            rf"${{\mathrm{{kg}}\,\mathrm{{kg}}^{{-1}}\,(600\,\mathrm{{s}})^{{-1}}}}$"
        )
        if i % cols == 0:
            ax[i].set_ylabel("Height / m")
        ax[i].set_ylim(0, 13000) if process_rate == "d_qi_homhet" else ax[i].set_ylim(0, 10000)
        if len(process_rates) == 8:  # only for exactly eight subplots
            yticks = [0, 2000, 4000, 6000, 8000, 10000, 13000] if i < 4 else [0, 2000, 4000, 6000, 8000, 10000]
            ax[i].set_yticks(yticks)
        ax[i].ticklabel_format(
            axis='x', style='sci', scilimits=(0, 2), useMathText=True
        )
        ax[i].grid(alpha=0.25)

    if len(process_rates) < rows*cols:
        for j in range(i+1, rows*cols):
            fig.delaxes(ax[j])

    line_dotted = Line2D([0, 1], [0, 1], linestyle='--', marker='.', color='k', label='ICON output')
    line_dashed = Line2D([0, 1], [0, 1], linestyle='-.', marker='.', color='k', label='ML prediction')
    legend = fig.legend(
        handles=[line_dotted, line_dashed],
        handletextpad=0.4,
        columnspacing=1.0,
        ncol=2,
        handlelength=1.9,
        loc="lower center",
        frameon=True,
        bbox_to_anchor=(0.5, -0.12),
        fontsize=20,
    )
    title = fig.suptitle(
        f"{args.date[0:4]}-{args.date[4:6]}-{args.date[6:8]}", y=1.05, fontsize=20
    )
    plt.savefig(
        f"{args.output_path}/plots/vertical_profiles_{args.date}.pdf", bbox_extra_artists=(legend, title),
        bbox_inches='tight'
    )


# ---------------Spatial distribution--------------- #
def spatial_distribution(args):
    """ Plot spatial distribution (column-integrated, time-averaged) of process rates.
    """

    dom = "DOM02" if args.domain == "icepop" else "DOM01"
    process_rates = [item for item in args.process_rates.split(" ") if item.strip()]
    list_of_times = get_time_list(args)
    level_bounds = get_level_bounds(process_rates, args.date)

    dataset_grid = xr.open_mfdataset(
        f"{args.data_path}/icon_run_{args.date}_{args.integration_mode}_{args.timestep}/ICONCONST_icongrid_{dom}.nc"
    )
    heights = dataset_grid.z_ifc.values
    clon = dataset_grid.clon.values
    clat = dataset_grid.clat.values
    dataset_grid.close()

    # Lateral boundary data
    if args.domain == "mosaic":
        boundary = xr.open_dataset(
            f"{args.data_path}/icon_init_{args.date}/latBc_R3B08toR3B10.grid.nc"
        )
    elif args.domain == "icepop":
        boundary = xr.open_dataset(
            f"{args.data_path}/icon_init_{args.date}/ifs_remap_R19B07_DOM02_2018030700.nc"
        )
    else:
        boundary = xr.open_dataset(
            f"{args.data_path}/icon_init_{args.date}/latBc_ICOND2_R3B08toR19B07.grid.nc"
        )
    clon_boundary = np.rad2deg(np.float32(boundary.clon.values))
    clat_boundary = np.rad2deg(np.float32(boundary.clat.values))

    boundary.close()

    # Layer thicknesses for column integration
    dh = np.zeros(heights.shape)
    dh[1:, :] = np.diff(heights[::-1, :], axis=0)
    dh[0, :] = heights[-1]
    dh = np.flip(dh, axis=0)

    clon = np.rad2deg(clon)
    clat = np.rad2deg(clat)
    if args.domain == "mosaic":
        clon, clat, _ = (
            ccrs.NorthPolarStereo(central_longitude=0.0)
            .transform_points(ccrs.PlateCarree(), clon, clat)
            .T
        )
        clon_boundary, clat_boundary, _ = (
            ccrs.NorthPolarStereo(central_longitude=0.0)
            .transform_points(ccrs.PlateCarree(), clon_boundary, clat_boundary)
            .T
        )

    filepath = (
        f"{args.output_path}/data/results_spatial_distribution_"
        f"{args.integration_mode}_{args.timestep}_{args.date}_to_save.npz"
    )
    if args.plotting_only == "True" and os.path.exists(filepath):
        print(f"Loading existing data from {filepath}.")
        saved = np.load(filepath, allow_pickle=True)
        values_icon = saved["icon_values"]
        values_pred = saved["prediction_values"]
        process_rates = saved["process_rates"]
        diff = saved["diff"]
    else:
        avg_icon = np.zeros((len(process_rates), heights.shape[0], clon.shape[0]))
        avg_pred = np.zeros((len(process_rates), heights.shape[0], clon.shape[0]))
        for level in range(heights.shape[0] - 1):
            print(f"Processing level {level+1}/{heights.shape[0] - 1}")  # TODO: -1 or -2?
            avg_icon_level = np.zeros((len(process_rates), len(list_of_times), clon.shape[0]))
            avg_pred_level = np.zeros((len(process_rates), len(list_of_times), clon.shape[0]))

            for t, date_time in enumerate(list_of_times):
                date, time = date_time.split("_")
                ICON_data = xr.open_mfdataset(
                    (
                        f"{args.data_path}/icon_run_{args.date}_{args.integration_mode}_{args.timestep}/"
                        f"NWP_LAM_{dom}_{date}T{time}Z_rates.nc",
                    ),
                    combine='by_coords',
                    preprocess=lambda x: preprocess(
                        x, level=level, selected_variables=process_rates
                    ),
                    data_vars='minimal',
                    coords='minimal',
                    compat='override',
                    chunks='auto',
                    parallel=True
                )
                for i, process_rate in enumerate(process_rates):
                    avg_icon_level[i, t, :] = ICON_data[process_rate].values.flatten()
                    if level < level_bounds[process_rate]:
                        avg_pred_level[i, t, :] = np.zeros(clon.shape[0])
                    else:
                        try:
                            data = pd.read_parquet(
                                f"{args.prediction_path}/{process_rate}_{args.integration_mode}_{args.timestep}_"
                                f"{date_time}_results.parquet"
                            )
                            avg_pred_level[i, t, :] = data.loc[data["height"] == level+1, f"{process_rate}_predicted"]
                        except FileNotFoundError:
                            avg_pred_level[i, t, :] = np.zeros(clon.shape[0])
                ICON_data.close()
                del ICON_data

            avg_icon[:, level, :] = np.nanmean(avg_icon_level, axis=1) * dh[level]
            avg_pred[:, level, :] = np.nanmean(avg_pred_level, axis=1) * dh[level]

        values_icon = np.mean(avg_icon, axis=1)
        values_pred = np.mean(avg_pred, axis=1)
        diff = (values_pred - values_icon) / (
            np.abs(values_icon) + np.abs(values_pred) + 1e-16
        )
        np.savez(
            filepath,
            icon_values=values_icon,
            prediction_values=values_pred,
            diff=diff,
            heights=heights,
            process_rates=process_rates
        )

    # Generate plots for all process rates
    fig_width = 36 / 2.54
    fig_height = fig_width / (1 + np.sqrt(5))
    rows, cols = 1, 3

    for j, process_rate in enumerate(process_rates):
        # Set color scale boundaries based on non-zero values of ICON output and ML prediction
        values_icon_nz = values_icon[j, np.abs(values_icon[j, :]) > 0]  # non-zeros (nz) values (ICON)
        values_pred_nz = values_pred[j, np.abs(values_pred[j, :]) > 0]  # non-zeros (nz) values (prediction)

        # Negative (and positive) values: diverging color scale
        if np.nanmin(values_icon_nz) <= 0 or np.nanmin(values_pred_nz) <= 0:
            lims = [
                min(
                    int(np.floor(np.log10(np.nanmin(np.abs(values_icon[j, values_icon[j, :] < 0]))))),
                    int(np.floor(np.log10(np.nanmin(np.abs(values_pred[j, values_pred[j, :] < 0])))))
                ), max(
                    int(np.ceil(np.log10(np.nanmax(values_icon[j, values_icon[j, :] > 1e-15])))),
                    int(np.ceil(np.log10(np.nanmax(values_pred[j, values_pred[j, :] > 1e-15]))))
                )
            ]
            boundaries = np.concatenate(  # TODO: maybe this needs to be reverted? (neg. range)
                (
                    -np.logspace(lims[1], lims[0], num=(lims[1]-lims[0]) + 1)[::-1],
                    [0.0],
                    np.logspace(lims[0], lims[1], num=(lims[1]-lims[0]) + 1)
                )
            )
            cmap = mcolors.ListedColormap(
                np.vstack(
                    (
                        cm.batlow(np.linspace(0, 1, len(boundaries) // 2))[::-1],
                        cm.batlow(np.linspace(0, 1, len(boundaries) // 2)),
                    )
                )
            )
        # Positive values only: sequential color scale
        else:
            lims = [
                min(
                    int(np.floor(np.log10(np.nanmin(values_icon_nz)))),
                    int(np.floor(np.log10(np.nanmin(values_pred_nz))))
                ), max(
                    int(np.ceil(np.log10(np.nanmax(values_icon_nz)))),
                    int(np.ceil(np.log10(np.nanmax(values_pred_nz))))
                )
            ]
            if abs(lims[0]) > 15:
                lims[0] = -15
            boundaries = np.logspace(
                lims[0], lims[1], num=(lims[1]-lims[0]) + 1
            )
            cmap = cm.batlow

        # Normalized difference color scale boundaries and colormap
        diff_boundaries = [
            -1.0, -0.9, -0.8, -0.7, -0.6, -0.5, -0.4, -0.3, -0.2, -0.1,
            0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0
        ]
        cmap_diff = mcolors.ListedColormap(
            np.vstack(
                (
                    cm.vik(np.linspace(0.0, 0.5, (len(diff_boundaries) // 2))),
                    cm.vik(np.linspace(0.5, 1.0, (len(diff_boundaries) // 2)))
                )
            )
        )

        # Triangulation and projection
        triang = tri.Triangulation(clon, clat)
        if args.domain != "icepop":
            cond = (
                np.isin(clon, clon_boundary).astype(int)
                & np.isin(clat, clat_boundary).astype(int)
            )
            triang.set_mask(np.any(cond[triang.triangles], axis=1))

        if args.domain == "mosaic":
            projection = ccrs.NorthPolarStereo(central_longitude=0.0)
        else:
            projection = ccrs.PlateCarree()

        # Plot
        fig, ax = plt.subplots(
            rows, cols, figsize=(fig_width, fig_height), layout='constrained', subplot_kw={'projection': projection}
        )
        ax = ax.flatten() if rows*cols > 1 else [ax]

        ax[0].tricontourf(
            triang, values_icon[j, :], levels=boundaries, cmap=cmap,
            norm=SymLogNorm(linthresh=10**lims[0], linscale=1.0, vmin=boundaries[0], vmax=boundaries[-1])
        )
        im_2 = ax[1].tricontourf(
            triang, values_pred[j, :], levels=boundaries, cmap=cmap,
            norm=SymLogNorm(linthresh=10**lims[0], linscale=1.0, vmin=boundaries[0], vmax=boundaries[-1])
        )
        im_3 = ax[2].tricontourf(
            triang, diff[j, :], levels=diff_boundaries, cmap=cmap_diff,
            norm=BoundaryNorm(diff_boundaries, ncolors=cmap_diff.N)
        )

        for i in range(3):  # iterate over all three subplots
            ax[i].set_aspect("equal", adjustable='box')
            ax[i].coastlines(resolution='10m', linewidth=0.4)
            ax[i].add_feature(cf.COASTLINE, linewidth=0.4)
            if args.domain == "mosaic":
                gl = ax[i].gridlines(
                    draw_labels=True, x_inline=False, y_inline=True, linewidth=0.5, color='gray', linestyle='--',
                    crs=ccrs.PlateCarree(), zorder=1
                )
                gl.xlines = True
                gl.xlocator = mticker.FixedLocator([-120, -60, 0, 60, 120, 180])
                gl.xlabel_style = {
                    'color': 'black', 'rotation': "horizontal", 'ha': 'center',
                }
                gl.xpadding = 8
                theta = np.linspace(0, 2*np.pi, 100)
                center, radius = [0.5, 0.5], 0.47
                verts = np.vstack([np.sin(theta), np.cos(theta)]).T
                circle = mpath.Path(verts*radius + center)
                ax[i].set_boundary(circle, transform=ax[i].transAxes)
            else:
                gl = ax[i].gridlines(
                    draw_labels=True, linewidth=0.4, color='gray', linestyle='--'
                )
                gl.rotate_labels = False
                gl.left_labels = (i != 1)
                gl.bottom_labels = True
                gl.right_labels = gl.top_labels = False
                if args.domain == "icepop":
                    ax[i].set_extent(
                        [
                            clon_boundary.min() + 0.15, clon_boundary.max() - 0.15,
                            clat_boundary.min() + 0.15, clat_boundary.max() - 0.15,
                        ],
                        crs=ccrs.PlateCarree(),
                    )

        if args.domain == "icond2":   # TODO: check/verify that these values are still up to date
            shrink = 0.01, 0.55
        else:
            shrink = 0.76

        cbar_2 = fig.colorbar(im_2, ax=ax[1], orientation='vertical', shrink=shrink)
        cbar_3 = fig.colorbar(im_3, ax=ax[2], orientation='vertical', shrink=shrink)

        arr_boundaries = np.array(boundaries)
        if args.domain == "icond2":
            cbar_2.set_ticks(ticks=boundaries[::2], labels=get_ticks(arr_boundaries[::2]), fontsize=14)  # is fontsize correct?
        else:
            cbar_2.set_ticks(ticks=boundaries, labels=get_ticks(arr_boundaries))
        if process_rate == "d_qi_dep" and args.domain != "icepop":
            cbar_2.set_ticks(ticks=boundaries[::3], labels=get_ticks(arr_boundaries[::3]))
        ticks_diff = [
            r"$-1.0$", r"$-0.8$", r"$-0.6$", r"$-0.4$", r"$-0.2$", r"$0.0$",
            r"$0.2$", r"$0.4$", r"$0.6$", r"$0.8$", r"$1.0$"
        ]
        cbar_3.set_ticks(ticks=diff_boundaries[::2], labels=ticks_diff)
        cbar_2.set_label(
            rf"{PROCESS_RATE_NAMES[process_rate]} / $\mathrm{{kg}}\,\mathrm{{kg}}^{{-1}}\,(600\,\mathrm{{s}})^{{-1}}$"
        )
        cbar_3.set_label("Normalized difference")

        ax[0].set_title("ICON output")
        ax[1].set_title("ML prediction")
        ax[2].set_title("ML prediction - ICON output")
        fig.savefig(
            f"{args.output_path}/plots/spatial_distribution_{args.date}_{process_rate}.png",
            dpi=300, bbox_inches='tight'
        )
        plt.clf()
        plt.close()


def main():
    parser = argparse.ArgumentParser()  # TODO: could be used from utils.py
    parser.add_argument(
        "--plot_type", type=str, required=True,
        choices=["vertical_profiles", "spatial_distribution"],
    )
    parser.add_argument(
        "--process_rates", type=str, required=True,
    )
    parser.add_argument(
        "--date", type=str, required=True,
    )
    parser.add_argument(
        "--domain", type=str, default="icond2",
        choices=["icond2", "icepop", "mosaic"],
    )
    parser.add_argument(
        "--data_path", type=str, required=True,
        help="Path to the directory containing ICON output files",
    )
    parser.add_argument(
        "--output_path", type=str, required=True,
        help="Directory for output figures and .npz files",
    )
    parser.add_argument(
        "--prediction_path", type=str, required=True,
        help="Path to the directory containing ML prediction parquet files",
    )
    parser.add_argument(
        "--config", type=str, required=True,
        help="Path to configs/config.json.",
    )
    parser.add_argument(
        "--integration_mode", type=str
    )
    parser.add_argument(
        "--timestep", type=str
    )
    parser.add_argument(
        "--plotting_only", action='store_true'
    )
    args = parser.parse_args()

    if args.plot_type == "vertical_profiles":
        vertical_profiles(args)
    elif args.plot_type == "spatial_distribution":
        spatial_distribution(args)


if __name__ == "__main__":
    main()
