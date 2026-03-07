# PEP8
# Standard library imports
import argparse
from datetime import datetime, timedelta
import json
import math
import os
from os.path import join
import sys
from pathlib import Path
# Related third party imports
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
plt.rc('text', usetex=True)
plt.rcParams.update({
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}",
    "font.family": "sans-serif",
    "font.size": 15
})
fig_width = 1.5*12/2.54
fig_height = 1.5*fig_width*2/(1+np.sqrt(5))
cm_colors = cm.batlow(np.linspace(0, 1, 10))
red_blue_colors = cm.berlin(np.linspace(0, 1, 10))

process_rate_names = {
    "d_qr_ac": "QR_AC",  # "Autoconversion"
    "d_qr_acc": "QR_ACC",  # "Accretion",
    "d_qnc_sc": "QNC_SC",
    "d_qnr_sc": "QNR_SC",
    "d_qnr_sc_pos": "QNR_SC_POS",
    "d_qnr_sc_neg": "QNR_SC_NEG",
    "d_qr_evap": "QR_EVAP",  # "Rain evaporation",
    "d_qi_homhet": "QI_HET",  # "Het. ice nuc.",
    "d_qr_rf": "QR_RF",  # "Rain freezing",
    "d_qr_melt": "QR_MELT",  # "Rain melting",
    "d_qx_riming": "QX_RIMING",  # "Total riming",
    "d_qi_dep": "QI_DEP",  # "Ice deposition",
}


def _preprocess(x, level, selected_variables):
    return x[selected_variables].isel(height=level-1)


def get_level_bounds(args, process_rates):
    config_path = Path(args.config).resolve()
    with open(config_path, "r") as f:
        params = json.load(f)
    level_bounds = {}
    for process_rate in process_rates:
        inputs = params[process_rate]
        level_bound = inputs["level_bound"]
        if args.domain == "mosaic":
            if level_bound == 15 or level_bound == 9:
                level_bound -= 3
            else:
                level_bound = 21
        level_bounds[process_rate] = level_bound
    print(level_bounds)
    return level_bounds


def create_ticks(boundaries):
    ticks = []
    for b in boundaries:
        if b == 0:
            ticks.append(r"$0$")
        else:
            exp = int(np.log10(abs(b)))
            if b < 0:
                if exp == 0:
                    ticks.append(r"$-1.0$")
                else:
                    ticks.append(rf"$-10^{{{exp}}}$")
            else:
                if exp == 0:
                    ticks.append(r"$1.0$")
                else:
                    ticks.append(rf"$10^{{{exp}}}$")
    return ticks


def vertical_profiles(args):
    time_interval = {"1min": 60, "5min": 300, "10min": 600, "30min": 1800, "60min": 3600}[args.timestep]
    if args.domain == "mosaic":
        duration = 12*3600
        list_of_times = [
            (datetime.strptime(args.date + "040000", "%Y%m%d%H%M%S") + timedelta(seconds=t)).strftime("%Y%m%d_%H%M%S")
            for t in range(0, duration, time_interval)
        ]
    else:
        duration = 24*3600
        list_of_times = [
            (datetime.strptime(args.date + "000000", "%Y%m%d%H%M%S") + timedelta(seconds=t)).strftime("%Y%m%d_%H%M%S")
            for t in range(0, duration, time_interval)
        ]

    dom = "DOM02" if args.domain == "icepop" else "DOM01"
    dataset = xr.open_mfdataset(
        join(
            args.data_path + '/icon_run_' + args.date + '_' +
            args.integration_mode + '_' + args.timestep + '/'
            + 'ICONCONST_icongrid_' + dom + '.nc')
    )
    heights = dataset.z_ifc.values
    ncells = dataset.ncells.values
    dataset.close()
    process_rates = [item for item in args.process_rates.split(" ") if item.strip()]
    level_bounds = get_level_bounds(args, process_rates)

    cm_colors = cm.batlow(np.linspace(0, 1, len(process_rates)))

    filename = f"{args.output_path}/data/results_vertical_profiles_{args.integration_mode}_{args.timestep}_{args.date}.npz"
    if os.path.exists(filename):
        data = np.load(filename)
        average_values_icon = data["average_values_icon"]
        average_values_prediction = data["average_values_prediction"]
        heights = data["heights"]
        process_rates = data["process_rates"]
        # if args.plotting_only == "True":
        #     start_level = heights.shape[0]
        #     print(f"Loading existing data from {filename}, no computation.")
        # else:
        start_level = np.max(  # TODO: implement args.plotting only
            [np.nonzero(average_values_icon[i, :])[-1][-1] for i in range(len(process_rates))]
            + [np.nonzero(average_values_prediction[i, :])[-1][-1] for i in range(len(process_rates))]
        ) + 1
        print(f"Resuming existing computation from level {start_level}.")
    else:
        start_level = 0
        average_values_icon = np.zeros((len(process_rates), heights.shape[0]))
        average_values_prediction = np.zeros((len(process_rates), heights.shape[0]))
    for level in range(start_level, heights.shape[0]-1):
        print(f"Processing level {level} of {heights.shape[0]-1}")
        average_values_icon_level = np.zeros((len(process_rates), len(list_of_times), len(ncells)))
        average_values_prediction_level = np.zeros((len(process_rates), len(list_of_times), len(ncells)))
        for t, date_time in enumerate(list_of_times):
            print(f"Processing time step {t+1} of {len(list_of_times)}: {date_time}")
            date = date_time.split("_")[0]
            time = date_time.split("_")[1]
            data_path = join(
                args.data_path + '/icon_run_' + args.date + '_'
                + args.integration_mode + '_' + args.timestep + '/'
                + 'NWP_LAM_' + dom + '_' + date + 'T' + time + 'Z_rates.nc'
            )
            ICON_data = xr.open_mfdataset(
                data_path,
                combine='by_coords',
                preprocess=lambda x: _preprocess(x, level=level, selected_variables=process_rates),
                data_vars='minimal',
                coords='minimal',  # see Xarray note: https://docs.xarray.dev/en/stable/user-guide/io.html#reading-multi-file-datasets
                compat='override',
                chunks='auto',
                parallel=True
            )
            for i, process_rate in enumerate(process_rates):
                average_values_icon_level[i, t, :] = ICON_data[process_rate].values.flatten()
                if level < level_bounds[process_rate]:
                    average_values_prediction_level[i, t, :] = np.zeros(len(ncells))
                else:
                    try:
                        data = pd.read_parquet(
                            f"{args.prediction_path}/{process_rate}_{args.integration_mode}_{args.timestep}_{date_time}_results.parquet"
                        )
                        data = data[data["height"] == level]
                        average_values_prediction_level[i, t, :] = data[f"{process_rate}_predicted"]
                    except FileNotFoundError:
                        print(f"Prediction data not found for level {level}.")
                        average_values_prediction_level[i, t, :] = np.zeros(len(ncells))*np.nan
            ICON_data.close()
            del ICON_data
        average_values_icon[:, level] = np.nanmean(average_values_icon_level, axis=(1, 2))
        average_values_prediction[:, level] = np.nanmean(average_values_prediction_level, axis=(1, 2))
        np.savez(filename,
                 average_values_icon=average_values_icon,
                 average_values_prediction=average_values_prediction,
                 heights=heights,
                 process_rates=process_rates
                 )
        print(f"Saved intermediate results to {filename} for level {level}.")

    fig_width = 36/2.54
    fig_height = 1.2*fig_width/(1+np.sqrt(5))
    cols = 4 if len(process_rates) > 4 else len(process_rates)
    rows = math.ceil(len(process_rates)/cols)

    fig, ax = plt.subplots(rows, cols, figsize=(fig_width, fig_height), layout='constrained', sharey="row")
    ax = ax.flatten() if len(process_rates) > 1 else [ax]

    for i, process_rate in enumerate(process_rates):
        print(f"Plotting {process_rate} in subplot {i+1} of {len(process_rates)}")
        ax[i].plot(
            average_values_icon[i, :], heights[:, 0], '--', color=cm_colors[i], markersize=3, linewidth=1.5
        )
        ax[i].plot(
            average_values_prediction[i, :], heights[:, 0], ".-", color=cm_colors[i], markersize=3, linewidth=1.5
        )
        ax[i].set_xlabel(
            rf"{process_rate_names[process_rate]} / ${{\mathrm{{kg}}\,\mathrm{{kg}}^{{-1}}\,(600\,\mathrm{{s}})^{{-1}}}}$"
        )
        ax[i].set_ylabel("Height / m") if i % cols == 0 else None
        if process_rate == "d_qi_homhet":
            ax[i].set_ylim(0, 13000)
        else:
            ax[i].set_ylim(0, 10000)
        if len(process_rates) == 8:  # only for exactly eight subplots
            if i in [0, 1, 2, 3]:
                ax[i].set_yticks([0, 2000, 4000, 6000, 8000, 10000, 13000])
            else:
                ax[i].set_yticks([0, 2000, 4000, 6000, 8000, 10000])
        ax[i].ticklabel_format(axis='x', style='sci', scilimits=(0, 2), useMathText=True)
        ax[i].grid(alpha=0.25)

    if len(process_rates) < rows*cols:
        for j in range(i+1, rows*cols):
            fig.delaxes(ax[j])

    line_dotted = Line2D([0, 1], [0, 1], linestyle='--', marker='.', color='k', label='ICON output')
    line_dashed = Line2D([0, 1], [0, 1], linestyle='-.', marker='.', color='k', label='ML Prediction')
    legend = fig.legend(
        handles=[line_dotted, line_dashed], ncol=2, handlelength=1.9, loc='lower center', frameon=True,
        bbox_to_anchor=(0.5, -0.12), fontsize=20
    )
    title = fig.suptitle(f"{args.date[0:4]}-{args.date[4:6]}-{args.date[6:8]}", y=1.05, fontsize=20)
    plt.savefig(
        f"{args.output_path}/plots/vertical_profiles_{args.date}.pdf", bbox_extra_artists=(legend, title),
        bbox_inches='tight'
    )


def spatial_distribution(args):
    dom = "DOM02" if args.domain == "icepop" else "DOM01"
    time_interval = {"1min": 60, "5min": 300, "10min": 600, "30min": 1800, "60min": 3600}[args.timestep]
    if args.domain == "mosaic":
        duration = 12*3600
        list_of_times = [
            (datetime.strptime(args.date + "040000", "%Y%m%d%H%M%S") + timedelta(seconds=t)).strftime("%Y%m%d_%H%M%S")
            for t in range(0, duration, time_interval)
        ]
    else:
        duration = 24*3600
        list_of_times = [
            (datetime.strptime(args.date + "000000", "%Y%m%d%H%M%S") + timedelta(seconds=t)).strftime("%Y%m%d_%H%M%S")
            for t in range(0, duration, time_interval)
        ]

    if args.domain == "mosaic":
        dataset = xr.open_mfdataset(
            join(
                args.data_path + '/icon_run_' + args.date + '_' + args.integration_mode + '_'
                + args.timestep + '/' + 'ICONCONST_icongrid_' + dom + '.nc'
            )
        )
        boundary = xr.open_dataset(join(args.data_path + '/icon_init' + '/' + 'latBc_R3B08toR3B10.grid.nc'))
    elif args.domain == "icepop":
        dataset = xr.open_mfdataset(
            join(
                args.data_path + '/icon_run_' + args.date + '_' + args.integration_mode + '_'
                + args.timestep + '/' + 'ICONCONST_icongrid_' + dom + '.nc'
            )
        )
        boundary = xr.open_dataset(join(args.data_path + '/icon_init' + '/' + 'ifs_remap_R19B07_DOM02_2018030700.nc'))
    else:
        dataset = xr.open_mfdataset(
            join(
                args.data_path + '/icon_run_' + args.date + '_' + args.integration_mode + '_'
                + args.timestep + '/' + 'ICONCONST_icongrid_' + dom + '.nc'
            )
        )
        boundary = xr.open_dataset(
            join(args.data_path + '/icon_init_' + args.date + '/' + 'latBc_ICOND2_R3B08toR19B07.grid.nc')
        )
    clon_boundary = boundary.clon.values
    clat_boundary = boundary.clat.values
    boundary.close()
    heights = dataset.z_ifc.values
    clon = dataset.clon.values
    clat = dataset.clat.values
    dataset.close()
    process_rates = [item for item in args.process_rates.split(" ") if item.strip()]
    level_bounds = get_level_bounds(process_rates, args.date)

    dh = np.zeros(heights.shape)
    dh[1:, :] = np.diff(heights[::-1, :], axis=0)
    dh[0, :] = heights[-1]
    dh = np.flip(dh, axis=0)
    clon = np.rad2deg(clon)
    clat = np.rad2deg(clat)
    clon_boundary = np.rad2deg(np.float32(clon_boundary))
    clat_boundary = np.rad2deg(np.float32(clat_boundary))
    if args.domain == "mosaic":
        clon, clat, _ = ccrs.NorthPolarStereo(central_longitude=0.0).transform_points(ccrs.PlateCarree(), clon, clat).T
        clon_boundary, clat_boundary, _ = ccrs.NorthPolarStereo(central_longitude=0.0).transform_points(ccrs.PlateCarree(), clon_boundary, clat_boundary).T

    filepath = f"{args.output_path}/data/results_spatial_distribution_{args.integration_mode}_{args.timestep}_{args.date}_to_save.npz"
    if os.path.exists(filepath):  # TODO: implement args.plotting_only == "True"
        data = np.load(filepath, allow_pickle=True)
        icon_values = data["icon_values"]
        prediction_values = data["prediction_values"]
        process_rates = data["process_rates"]
        diff = data["diff"]
    else:
        average_values_icon = np.zeros((len(process_rates), heights.shape[0], clon.shape[0]))
        average_values_prediction = np.zeros((len(process_rates), heights.shape[0], clon.shape[0]))
        for level in range(heights.shape[0]-1):
            print(f"Processing level {level+1} of {heights.shape[0]}")
            average_values_icon_level = np.zeros((len(process_rates), len(list_of_times), clon.shape[0]))
            average_values_prediction_level = np.zeros((len(process_rates), len(list_of_times), clon.shape[0]))
            for t, date_time in enumerate(list_of_times):
                print(f"Processing time step {t+1} of {len(list_of_times)}: {date_time}")
                date = date_time.split("_")[0]
                time = date_time.split("_")[1]
                data_path = join(
                    args.data_path + '/icon_run_' + args.date + '_' + args.integration_mode + '_'
                    + args.timestep + '/' + 'NWP_LAM_' + dom + '_' + date + 'T' + time + 'Z_rates.nc'
                )
                ICON_data = xr.open_mfdataset(
                    data_path,
                    combine='by_coords',
                    preprocess=lambda x: _preprocess(x, level=level, selected_variables=process_rates),
                    data_vars='minimal',
                    coords='minimal',
                    compat='override',
                    chunks='auto',
                    parallel=True
                )
                for i, process_rate in enumerate(process_rates):
                    average_values_icon_level[i, t, :] = ICON_data[process_rate].values.flatten()
                    if level < level_bounds[process_rate]:
                        average_values_prediction_level[i, t, :] = np.zeros(clon.shape[0])
                    else:
                        try:
                            data = pd.read_parquet(
                                f"{args.prediction_path}/{process_rate}_{args.integration_mode}_{args.timestep}_{date_time}_results.parquet"
                            )
                            data = data[data["height"] == level+1]
                            average_values_prediction_level[i, t, :] = data[f"{process_rate}_predicted"]
                        except FileNotFoundError:
                            print(f"Prediction data not found for level {level+1}.")
                            average_values_prediction_level[i, t, :] = np.zeros(clon.shape[0])
                ICON_data.close()
                del ICON_data
            average_values_icon[:, level, :] = np.nanmean(average_values_icon_level, axis=1) * dh[i]
            average_values_prediction[:, level, :] = np.nanmean(average_values_prediction_level, axis=1) * dh[i]

        icon_values = np.mean(average_values_icon, axis=1)
        prediction_values = np.mean(average_values_prediction, axis=1)
        diff = (prediction_values - icon_values)/(np.abs(icon_values) + np.abs(prediction_values) + 1e-16)

        np.savez(
            filepath,
            icon_values=icon_values,
            prediction_values=prediction_values,
            diff=diff,
            heights=heights,
            process_rates=process_rates
        )

    fig_width = 36/2.54
    fig_height = fig_width/(1+np.sqrt(5))
    rows, cols = 1, 3

    for j, process_rate in enumerate(process_rates):
        icon_values_g0 = icon_values[j, np.abs(icon_values[j, :]) > 0]
        prediction_values_g0 = prediction_values[j, np.abs(prediction_values[j, :]) > 0]

        if np.nanmin(icon_values_g0) <= 0 or np.nanmin(prediction_values_g0) <= 0:
            icon_values_pos = icon_values[j, icon_values[j, :] > 1e-15]
            icon_values_neg = np.abs(icon_values[j, icon_values[j, :] < 0])
            icon_values_neg = icon_values_neg[icon_values_neg > 1e-15]
            prediction_values_pos = prediction_values[j, prediction_values[j, :] > 1e-15]
            prediction_values_neg = np.abs(prediction_values[j, prediction_values[j, :] < 0])
            prediction_values_neg = prediction_values_neg[prediction_values_neg > 1e-15]
            boundaries_lims = [
                min(
                    int(np.floor(np.log10(np.nanmin(icon_values_neg)))),
                    int(np.floor(np.log10(np.nanmin(prediction_values_neg))))
                ), max(
                    int(np.ceil(np.log10(np.nanmax(icon_values_pos)))),
                    int(np.ceil(np.log10(np.nanmax(prediction_values_pos))))
                )
            ]
            boundaries_neg = -np.logspace(
                boundaries_lims[1], boundaries_lims[0], num=(boundaries_lims[1]-boundaries_lims[0]) + 1
            )[::-1]
            boundaries_pos = np.logspace(
                boundaries_lims[0], boundaries_lims[1], num=(boundaries_lims[1]-boundaries_lims[0]) + 1
            )
            boundaries = np.concatenate((boundaries_neg[::-1], [0.0], boundaries_pos))
            cmap_pos = cm.batlow.copy()
            cmap_neg = cm.batlow.copy()
            cmap = np.vstack(
                (cmap_neg(np.linspace(0, 1, len(boundaries_neg)))[::-1],
                 cmap_pos(np.linspace(0, 1, len(boundaries_pos))))
            )
            cmap = mcolors.ListedColormap(cmap)
        else:
            boundaries_lims = [
                min(
                    int(np.floor(np.log10(np.nanmin(icon_values_g0)))),
                    int(np.floor(np.log10(np.nanmin(prediction_values_g0))))
                ), max(
                    int(np.ceil(np.log10(np.nanmax(icon_values_g0)))),
                    int(np.ceil(np.log10(np.nanmax(prediction_values_g0))))
                )
            ]
            if abs(boundaries_lims[0]) > 15:
                boundaries_lims[0] = -15
            boundaries = np.logspace(
                boundaries_lims[0], boundaries_lims[1], num=(boundaries_lims[1]-boundaries_lims[0]) + 1
            )
            cmap = cm.batlow

        if args.domain == "mosaic":
            projection = ccrs.NorthPolarStereo(central_longitude=0.0)
        else:
            projection = ccrs.PlateCarree()

        fig, ax = plt.subplots(
            rows, cols, figsize=(fig_width, fig_height), layout='constrained', subplot_kw={'projection': projection}
        )
        ax = ax.flatten() if rows*cols > 1 else [ax]

        diff_boundaries = [
            -1.0, -0.9, -0.8, -0.7, -0.6, -0.5, -0.4, -0.3, -0.2, -0.1,
            0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0
        ]
        cmap_diff = cm.vik.copy()
        cmap_diff_pos = cmap_diff(np.linspace(0.5, 1.0, (len(diff_boundaries)//2)))
        cmap_diff_neg = cmap_diff(np.linspace(0.0, 0.5, (len(diff_boundaries)//2)))
        cmap_diff = np.vstack((cmap_diff_neg, cmap_diff_pos))
        cmap_diff = mcolors.ListedColormap(cmap_diff)

        triang = tri.Triangulation(clon, clat)
        if args.domain != "icepop":
            cond = np.isin(clon, clon_boundary).astype(int) & np.isin(clat, clat_boundary).astype(int)
            mask = np.any(cond[triang.triangles], axis=1)
            triang.set_mask(mask)

        ax[0].tricontourf(
            triang, icon_values[j, :], levels=boundaries, cmap=cmap,
            norm=SymLogNorm(linthresh=10**boundaries_lims[0], linscale=1.0, vmin=boundaries[0], vmax=boundaries[-1])
        )
        im_2 = ax[1].tricontourf(
            triang, prediction_values[j, :], levels=boundaries, cmap=cmap,
            norm=SymLogNorm(linthresh=10**boundaries_lims[0], linscale=1.0, vmin=boundaries[0], vmax=boundaries[-1])
        )
        im_3 = ax[2].tricontourf(
            triang, diff[j, :], levels=diff_boundaries, cmap=cmap_diff,
            norm=BoundaryNorm(diff_boundaries, ncolors=cmap_diff.N)
        )

        for i in range(3):
            ax[i].set_aspect("equal", adjustable='box')
            ax[i].coastlines(resolution='10m', linewidth=0.4)
            ax[i].add_feature(cf.COASTLINE, linewidth=0.4)
            if args.domain == "mosaic":
                gl = ax[i].gridlines(
                    draw_labels=True,
                    x_inline=False,
                    y_inline=True,
                    linewidth=0.5,
                    color='gray',
                    linestyle='--',
                    crs=ccrs.PlateCarree(),
                    zorder=1
                )
                gl.xlines = True
                gl.xlocator = mticker.FixedLocator([-120, -60, 0, 60, 120, 180])
                gl.xlabel_style = {
                    'color': 'black',
                    'rotation': "horizontal",
                    'ha': 'center'
                }
                gl.xpadding = 8
                theta = np.linspace(0, 2*np.pi, 100)
                center, radius = [0.5, 0.5], 0.47
                verts = np.vstack([np.sin(theta), np.cos(theta)]).T
                circle = mpath.Path(verts*radius + center)
                ax[i].set_boundary(circle, transform=ax[i].transAxes)
            else:
                gl = ax[i].gridlines(draw_labels=True, linewidth=0.4, color='gray', linestyle='--')
                gl.rotate_labels = False
                if i == 0 or i == 2:
                    gl.left_labels = gl.bottom_labels = True
                else:
                    gl.left_labels = False
                    gl.bottom_labels = True
                gl.right_labels = gl.top_labels = False
                if args.domain == "icepop":
                    ax[i].set_extent(
                        [
                            clon_boundary.min()+0.15, clon_boundary.max()-0.15,
                            clat_boundary.min()+0.15, clat_boundary.max()-0.15
                        ], crs=ccrs.PlateCarree()
                    )

        arr_boundaries = np.array(boundaries)
        if args.domain == "icond2":  # 20230623: 0.525, pad=0.01 (0.519 for d_qi_dep)
            pad = 0.01
            shrink = 0.521
        elif args.domain == "icepop":  # 20180307: 0.768, 0.761 for d_qi_dep, no pad
            pad = 0.01
            if process_rate == "d_qi_dep":
                shrink = 0.761
            else:
                shrink = 0.767
        else:  # 20200903: 0.767, (0.761 for d_qi_dep), no pad
            pad = 0.00
            if process_rate == "d_qi_dep":
                shrink = 0.761
            else:
                shrink = 0.767

        cbar_2 = fig.colorbar(im_2, ax=ax[1], orientation='vertical', shrink=shrink, pad=pad)
        cbar_3 = fig.colorbar(im_3, ax=ax[2], orientation='vertical', shrink=shrink, pad=pad)
        if args.domain == "icond2":
            cbar_2.set_ticks(ticks=boundaries[::2], labels=create_ticks(arr_boundaries[::2]))
        else:
            cbar_2.set_ticks(ticks=boundaries, labels=create_ticks(arr_boundaries))
        if process_rate == "d_qi_dep" and args.domain != "icepop":
            cbar_2.set_ticks(ticks=boundaries[::3], labels=create_ticks(arr_boundaries[::3]))
        ticks_diff = [
            r"$-1.0$", r"$-0.8$", r"$-0.6$", r"$-0.4$", r"$-0.2$", r"$0.0$",
            r"$0.2$", r"$0.4$", r"$0.6$", r"$0.8$", r"$1.0$"
        ]
        cbar_3.set_ticks(ticks=diff_boundaries[::2], labels=ticks_diff)
        cbar_2.set_label(
            rf"{process_rate_names[process_rate]} / $\mathrm{{kg}}\,\mathrm{{kg}}^{{-1}}\,(600\,\mathrm{{s}})^{{-1}}$"
        )
        cbar_3.set_label(r"Normalized difference")

        ax[0].set_title("ICON Output")
        ax[1].set_title("ML Prediction")
        ax[2].set_title("ML prediction - ICON output")
        fig.savefig(
            f"{args.output_path}/plots/spatial_distribution_{args.date}_{process_rate}.png",
            dpi=300, bbox_inches='tight'
        )
        plt.clf()
    sys.exit(0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot_type", type=str)
    parser.add_argument("--data_path", type=str)
    parser.add_argument("--output_path", type=str)
    parser.add_argument("--prediction_path", type=str)
    parser.add_argument("--config")
    parser.add_argument("--date", type=str)
    parser.add_argument("--timestep", type=str)
    parser.add_argument("--integration_mode", type=str)
    parser.add_argument("--domain", type=str, default="icond2")
    args = parser.parse_args()

    if args.plot_type == "vertical_profiles":
        vertical_profiles(args)
    elif args.plot_type == "spatial_distribution":
        spatial_distribution(args)
    else:
        raise ValueError(f"Invalid plot type: {args.plot_type}")


if __name__ == "__main__":
    main()
