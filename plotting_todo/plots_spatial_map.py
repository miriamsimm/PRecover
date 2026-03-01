# PEP8
# Standard library imports
from datetime import datetime, timedelta
import json
import os
from os.path import join
import sys
# Related third party imports
import cartopy.crs as ccrs
import cartopy.feature as cf
from cmcrameri import cm
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm, BoundaryNorm
import matplotlib.colors as mcolors
import matplotlib.path as mpath
import matplotlib.ticker as mticker
import matplotlib.tri as tri
import numpy as np
import pandas as pd
import xarray as xr
# Local application/library specific imports
from PRecover.utils import get_args, set_seed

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

# ----------Compute domain-averaged values----------
def _preprocess(x, level, selected_variables):
    return x[selected_variables].isel(height=level-1)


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


def get_level_bounds(process_rates, date):
    with open("/hkfs/home/project/hk-project-aci/pz4990/PRecover_development/config.json", "r") as f:
        input_file = json.load(f)
    level_bounds = {}
    for process_rate in process_rates:
        inputs = input_file[process_rate]
        level_bound = inputs["level_bound"]
        if date == "20200903":
            if level_bound == 22:
                level_bound = 21
            else:
                level_bound = 12
        level_bounds[process_rate] = level_bound
    print(level_bounds)
    return level_bounds


def integrate_data(args):
    process_rate_names = {
        "d_qr_ac": "Autoconversion",  # "QR_AC",
        "d_qr_acc": "Accretion",  # "QR_ACC",
        "d_qnc_sc": "QNC_SC",
        "d_qnr_sc": "QNR_SC",
            "d_qnr_sc_pos": "QNR_SC_POS",
            "d_qnr_sc_neg": "QNR_SC_NEG",
        "d_qr_evap": "Rain evaporation",  # "QR_EVAP",
        "d_qi_homhet": "Het. ice nucleation",  # QI_HET",
        "d_qr_rf": "Rain freezing",  # "QR_RF",
        "d_qr_melt": "Rain melting",  # "QR_MELT",
        "d_qx_riming": "Total riming",  # "QX_RIMING",
        "d_qi_dep": "Ice deposition",  # "QI_DEP",
    }

    dom = "DOM02" if args.date == "20180307" else "DOM01"
    time_interval = {"1min": 60, "5min": 300, "10min": 600, "30min": 1800, "60min": 3600}[args.timestep]
    if args.date == "20200903": 
        duration = 12*3600  # 12
        list_of_times = [
            (datetime.strptime(args.date + "040000", "%Y%m%d%H%M%S") + timedelta(seconds=t)).strftime("%Y%m%d_%H%M%S")
            for t in range(0, duration, time_interval)
        ]
    else:
        duration = 24*3600  # 24
        list_of_times = [
            (datetime.strptime(args.date + "000000", "%Y%m%d%H%M%S") + timedelta(seconds=t)).strftime("%Y%m%d_%H%M%S") 
            for t in range(0, duration, time_interval)
        ]

    if args.date == "20200903":
        dataset = xr.open_mfdataset(join(args.icon_input_dir + '/icon_run_' + args.date + '_' + args.integration_mode + '_' + args.timestep + '/' + 'ICONCONST_icongrid_' + dom + '.nc'))
        boundary = xr.open_dataset(join(args.icon_input_dir + '/icon_init' + '/' + 'latBc_R3B08toR3B10.grid.nc'))
    elif args.date == "20180307":
        dataset = xr.open_mfdataset(join(args.icon_input_dir + '/icon_run_' + args.date + '_' + args.integration_mode + '_' + args.timestep + '/' + 'ICONCONST_icongrid_' + dom + '.nc'))
        boundary = xr.open_dataset(join(args.icon_input_dir + '/icon_init' + '/' + 'ifs_remap_R19B07_DOM02_2018030700.nc'))
    else:
        dataset = xr.open_mfdataset(join(args.icon_input_dir + '/icon_run_' + args.date + '_' + args.integration_mode + '_' + args.timestep + '/' + 'ICONCONST_icongrid_' + dom + '.nc'))
        boundary = xr.open_dataset(join(args.icon_input_dir + '/icon_init_' + args.date + '/' + 'latBc_ICOND2_R3B08toR19B07.grid.nc'))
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
    print("Types: ", clon_boundary.dtype, clat_boundary.dtype)
    clon_boundary = np.float32(clon_boundary)
    clat_boundary = np.float32(clat_boundary)
    clon_boundary = np.rad2deg(clon_boundary)
    clat_boundary = np.rad2deg(clat_boundary)
    print("Clon: ", clon_boundary)
    print("Clat: ", clat_boundary)
    print("Types: ", clon_boundary.dtype, clat_boundary.dtype)
    print("Clon, clat: ", clon.shape, clat.shape)
    print("Clon, clat boundary: ", clon_boundary.shape, clat_boundary.shape)
    print("Clon/Clat boundary ranges: ", np.min(clon_boundary), np.max(clon_boundary), np.min(clat_boundary), np.max(clat_boundary))
    print("Clon/Clat ranges: ", np.min(clon), np.max(clon), np.min(clat), np.max(clat))
    if args.date == "20200903":
        clon, clat, _ = ccrs.NorthPolarStereo(central_longitude=0.0).transform_points(ccrs.PlateCarree(), clon, clat).T
        clon_boundary, clat_boundary, _ = ccrs.NorthPolarStereo(central_longitude=0.0).transform_points(ccrs.PlateCarree(), clon_boundary, clat_boundary).T

    filepath = f"PRecover_development/figures/data/results_2d_plot_{args.integration_mode}_{args.timestep}_{args.date}_to_save.npz"
    if args.plotting_only == "True" and os.path.exists(filepath):
        data = np.load(filepath, allow_pickle=True)
        icon_values = data["icon_values"]
        prediction_values = data["prediction_values"]
        process_rates = data["process_rates"]
        diff = data["diff"]
    else:
        average_values_icon, average_values_prediction = np.zeros((len(process_rates), heights.shape[0], clon.shape[0])), np.zeros((len(process_rates), heights.shape[0], clon.shape[0]))
        for level in range(heights.shape[0]-1):
            print(f"Processing level {level+1} of {heights.shape[0]}")
            average_values_icon_level, average_values_prediction_level = np.zeros((len(process_rates), len(list_of_times), clon.shape[0])), np.zeros((len(process_rates), len(list_of_times), clon.shape[0]))
            for t, date_time in enumerate(list_of_times):
                print(f"Processing time step {t+1} of {len(list_of_times)}: {date_time}")
                date = date_time.split("_")[0]
                time = date_time.split("_")[1]

                data_path = join(args.icon_input_dir + '/icon_run_' + args.date + '_' + args.integration_mode + '_' + args.timestep + '/' + 'NWP_LAM_' + dom + '_' + date + 'T' + time + 'Z_rates.nc')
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
                        average_values_prediction_level[i, t, :] = np.zeros(clon.shape[0])
                    else:
                        try:
                            data = pd.read_parquet(f"/hkfs/work/workspace/scratch/pz4990-output_prediction/{args.date}/results/{process_rate}_{args.integration_mode}_{args.timestep}_{date_time}_results.parquet")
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

    fig_width = 36/2.54  # width in inches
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
            boundaries_lims = [min(int(np.floor(np.log10(np.nanmin(icon_values_neg)))), int(np.floor(np.log10(np.nanmin(prediction_values_neg))))), max(int(np.ceil(np.log10(np.nanmax(icon_values_pos)))), int(np.ceil(np.log10(np.nanmax(prediction_values_pos)))))]
            boundaries_neg = -np.logspace(boundaries_lims[1], boundaries_lims[0], num=(boundaries_lims[1]-boundaries_lims[0]) + 1)[::-1]
            boundaries_pos = np.logspace(boundaries_lims[0], boundaries_lims[1], num=(boundaries_lims[1]-boundaries_lims[0]) + 1)
            boundaries = np.concatenate((boundaries_neg[::-1], [0.0], boundaries_pos))
            cmap_pos = cm.batlow.copy()
            cmap_neg = cm.batlow.copy()
            cmap = np.vstack((cmap_neg(np.linspace(0, 1, len(boundaries_neg)))[::-1], cmap_pos(np.linspace(0, 1, len(boundaries_pos)))))
            cmap = mcolors.ListedColormap(cmap)
        else:
            boundaries_lims = [min(int(np.floor(np.log10(np.nanmin(icon_values_g0)))), int(np.floor(np.log10(np.nanmin(prediction_values_g0))))), max(int(np.ceil(np.log10(np.nanmax(icon_values_g0)))), int(np.ceil(np.log10(np.nanmax(prediction_values_g0)))))]
            if abs(boundaries_lims[0]) > 15:
                boundaries_lims[0] = -15
            boundaries = np.logspace(boundaries_lims[0], boundaries_lims[1], num=(boundaries_lims[1]-boundaries_lims[0]) + 1)
            cmap = cm.batlow
        print(f"Boundaries limits for {process_rate}: {boundaries_lims}")
        print(f"Boundaries for {process_rate}: {boundaries}")

        # diff_neg = np.abs(diff[j, diff[j,:] < 0])
        # diff_neg = diff_neg[diff_neg > 1e-15]
        # diff_pos = diff[j, diff[j,:] > 1e-15]
        # sym_boundaries_lims = [min(int(np.floor(np.log10(np.nanmin(diff_neg)))), int(np.floor(np.log10(np.nanmin(diff_pos))))), max(int(np.ceil(np.log10(np.nanmax(diff_neg)))), int(np.ceil(np.log10(np.nanmax(diff_pos)))))]
        # sym_boundaries_neg = -np.logspace(sym_boundaries_lims[1], sym_boundaries_lims[0], num=(sym_boundaries_lims[1]-sym_boundaries_lims[0]) + 1)[::-1]
        # sym_boundaries_pos = np.logspace(sym_boundaries_lims[0], sym_boundaries_lims[1], num=(sym_boundaries_lims[1]-sym_boundaries_lims[0]) + 1)
        # sym_boundaries = np.concatenate((sym_boundaries_neg[::-1], sym_boundaries_pos))
        # print(f"Symmetric boundaries limits for {process_rate}: {sym_boundaries_lims}")
        # print(f"Symmetric boundaries for {process_rate}: {sym_boundaries}")

        if args.domain == "mosaic":
            projection = ccrs.NorthPolarStereo(central_longitude=0.0)
        else:
            projection = ccrs.PlateCarree()

        fig, ax = plt.subplots(rows, cols, figsize=(fig_width, fig_height), layout='constrained', subplot_kw={'projection': projection})
        ax = ax.flatten() if rows*cols > 1 else [ax]

        diff_boundaries = [-1.0, -0.9, -0.8, -0.7, -0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]  # [-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0] # [-1.0, -0.5, -0.2, -0.1, -0.05, -0.02, -0.01, 0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0] # 
        cmap_diff = cm.vik.copy()
        cmap_diff_pos = cmap_diff(np.linspace(0.5, 1.0, (len(diff_boundaries)//2)))
        cmap_diff_neg = cmap_diff(np.linspace(0.0, 0.5, (len(diff_boundaries)//2)))
        cmap_white = cmap_diff(np.linspace(0.5, 0.5, 1))
        cmap_diff = np.vstack((cmap_diff_neg, cmap_diff_pos))  # cmap_white,
        # cmap_diff = cmap_diff(np.linspace(0.0, 1.0, len(diff_boundaries)-1))
        print(cmap_diff)
        # cmap_diff = cmap_diff(np.linspace(0, 1.0, len(diff_boundaries)))    # cmap_diff(np.linspace(0, 1.0, len(sym_boundaries)-1+10))[5:-5]
        cmap_diff = mcolors.ListedColormap(cmap_diff)
        print(cmap_diff)

        triang = tri.Triangulation(clon, clat)
        if args.domain != "icepop":
            cond = np.isin(clon, clon_boundary).astype(int) & np.isin(clat, clat_boundary).astype(int)
            mask = np.any(cond[triang.triangles], axis=1)
            triang.set_mask(mask)

        ax[0].tricontourf(triang, icon_values[j, :], levels=boundaries, cmap=cmap, norm=SymLogNorm(linthresh=10**boundaries_lims[0], linscale=1.0, vmin=boundaries[0], vmax=boundaries[-1]))
        im_2 = ax[1].tricontourf(triang, prediction_values[j, :], levels=boundaries, cmap=cmap, norm=SymLogNorm(linthresh=10**boundaries_lims[0], linscale=1.0, vmin=boundaries[0], vmax=boundaries[-1]))
        # im_3 = ax[2].tricontourf(clon, clat, diff_j, levels=sym_boundaries, cmap=cmap_diff, norm=SymLogNorm(linthresh=10**sym_boundaries_lims[0], linscale=1.0, vmin=sym_boundaries[0], vmax=sym_boundaries[-1]))
        im_3 = ax[2].tricontourf(triang, diff[j, :], levels=diff_boundaries, cmap=cmap_diff, norm=BoundaryNorm(diff_boundaries, ncolors=cmap_diff.N))  # cmap=cm.vik, norm=TwoSlopeNorm(vmin=-1.0, vmax=1.0, vcenter=0)) # cm.vik

        for i in range(3):
            ax[i].set_aspect("equal", adjustable='box')
            ax[i].coastlines(resolution='10m', linewidth=0.4)
            ax[i].add_feature(cf.COASTLINE, linewidth=0.4)
            if args.date == "20200903":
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
                    ax[i].set_extent([clon_boundary.min()+0.15, clon_boundary.max()-0.15, clat_boundary.min()+0.15, clat_boundary.max()-0.15], crs=ccrs.PlateCarree())

        arr_boundaries = np.array(boundaries)
        # if args.date == "20230623" :
        #    pad=0.01
        #    shrink=0.521
        # elif args.date == "20180307":
        #    pad=0.01
        #    if process_rate == "d_qi_dep":
        #       shrink=0.761
        #    else:
        #       shrink=0.767
        # else:
        #    pad=0.01
        #    if process_rate == "d_qi_dep":
        #       shrink=0.761
        #    else:
        #       shrink=0.767
        # 20230623: 0.525, pad=0.01 (0.519 for d_qi_dep)
        # 20200903: 0.767, (0.761 for d_qi_dep), no pad
        # 20180307: 0.768, 0.761 for d_qi_dep, no pad

        cbar_2 = fig.colorbar(im_2, ax=ax[1], orientation='vertical', shrink=0.767)  # , pad=0.01) # 20180307: 0.767, 20230623: 0.521 (0.515), pad=0.01
        cbar_3 = fig.colorbar(im_3, ax=ax[2], orientation='vertical', shrink=0.767)  # , pad=0.01) # 20180307: 0.767, 20230623: 0.521, pad=0.01 # 0.761
        if args.domain == "icond2":
            cbar_2.set_ticks(ticks=boundaries[::2], labels=create_ticks(arr_boundaries[::2]))
        else:
            cbar_2.set_ticks(ticks=boundaries, labels=create_ticks(arr_boundaries))
        if process_rate == "d_qi_dep" and args.date != "20180307":
            cbar_2.set_ticks(ticks=boundaries[::3], labels=create_ticks(arr_boundaries[::3]))
        ticks_diff = [r"$-1.0$", r"$-0.8$", r"$-0.6$", r"$-0.4$", r"$-0.2$", r"$0.0$", r"$0.2$", r"$0.4$", r"$0.6$", r"$0.8$", r"$1.0$"]
        cbar_3.set_ticks(ticks=diff_boundaries[::2], labels=ticks_diff)  # [rf"{b:.2f}" for b in diff_boundaries][::2]) #[f"{b:.2f}" for b in diff_boundaries]
        cbar_2.set_label(rf"{process_rate_names[process_rate]}")  # / $\mathrm{{kg}}\,\mathrm{{kg}}^{{-1}}\,(600\,\mathrm{{s}})^{{-1}}$")
        cbar_3.set_label(r"Normalized difference")

        ax[0].set_title(r"ICON Output")
        ax[1].set_title(r"ML Prediction")
        ax[2].set_title(r"ML prediction - ICON output")
        fig.savefig(f"PRecover_development/figures/figures/2d_plots/plot_2d_integriert_mean_{args.date}_{process_rate}_talk_TRO.png", dpi=300, bbox_inches='tight')
        plt.clf()
    sys.exit(0)


if __name__ == "__main__":
    args = get_args()
    integrate_data(args)
