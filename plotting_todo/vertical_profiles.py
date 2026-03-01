# PEP8
# Standard library imports
from datetime import datetime, timedelta
import json
import math
import os
from os.path import join
from pathlib import Path
# Related third party imports
from cmcrameri import cm
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import xarray as xr
# Local application/library specific imports
# from PRecover.utils import get_args, set_seed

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


def vertical_profiles(args):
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
        join(args.data_path + '/icon_run_' + args.date + '_' + args.integration_mode + '_' + args.timestep + '/' + 'ICONCONST_icongrid_' + dom + '.nc')
    )
    heights = dataset.z_ifc.values
    ncells = dataset.ncells.values
    dataset.close()
    process_rates = [item for item in args.process_rates.split(" ") if item.strip()]
    level_bounds = get_level_bounds(process_rates, args.date)
    
    cm_colors = cm.batlow(np.linspace(0, 1, len(process_rates)))

    filename = f"{args.data_path}"
    filepath = f"PRecover_development/figures/data/results_vertical_profiles_{args.integration_mode}_{args.timestep}_{args.date}.npz"
    if os.path.exists(filepath):
        data = np.load(filepath)
        average_values_icon = data["average_values_icon"]
        average_values_prediction = data["average_values_prediction"]
        heights = data["heights"]
        process_rates = data["process_rates"]
        if args.plotting_only == "True":
            start_level = heights.shape[0]
            print(f"Loading existing data from {filepath}, no computation.")
        else:
            start_level = np.max([np.nonzero(average_values_icon[i, :])[-1][-1] for i in range(len(process_rates))] + [np.nonzero(average_values_prediction[i, :])[-1][-1] for i in range(len(process_rates))]) + 1
            print(f"Resuming existing computation from level {start_level}.")
    else:
        start_level = 0
        average_values_icon, average_values_prediction = np.zeros((len(process_rates), heights.shape[0])), np.zeros((len(process_rates), heights.shape[0]))
    for level in range(start_level, heights.shape[0]-1):
        print(f"Processing level {level} of {heights.shape[0]-1}")
        average_values_icon_level, average_values_prediction_level = np.zeros((len(process_rates), len(list_of_times), len(ncells))), np.zeros((len(process_rates), len(list_of_times), len(ncells)))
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
                    average_values_prediction_level[i, t, :] = np.zeros(len(ncells))
                else:
                    try:
                        data = pd.read_parquet(f"{args.results_dir}/{process_rate}_{args.integration_mode}_{args.timestep}_{date_time}_results.parquet")
                        data = data[data["height"] == level]
                        average_values_prediction_level[i, t, :] = data[f"{process_rate}_predicted"]
                    except FileNotFoundError:
                        print(f"Prediction data not found for level {level}.")
                        average_values_prediction_level[i, t, :] = np.zeros(len(ncells))*np.nan
            ICON_data.close()
            del ICON_data
        average_values_icon[:, level] = np.nanmean(average_values_icon_level, axis=(1, 2))
        average_values_prediction[:, level] = np.nanmean(average_values_prediction_level, axis=(1, 2))
        np.savez(filepath,
                 average_values_icon=average_values_icon,
                 average_values_prediction=average_values_prediction,
                 heights=heights,
                 process_rates=process_rates
                 )
        print(f"Saved intermediate results to {filepath} for level {level}.")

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
    plt.savefig(f"PRecover_development/figures/figures/vertical_profiles/plots_vertical_profiles_{args.date}.pdf", bbox_extra_artists=(legend, title), bbox_inches='tight')


def main():
    # TODO: define own args or reuse from utils

    # needed args: config, data_path (= path to ICON data), output_path (=path to save results, needs to be base path for saving/loading data and saving plots)


    vertical_profiles(args)
    spatial_map(args)


if __name__ == "__main__":
    main()
