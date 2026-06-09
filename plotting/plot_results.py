# ----------------------------PRecover: plot_results.py---------------------------- #
# Author: Miriam Simm                                                               #
# Email: miriam.simm@kit.edu                                                        #
# Description: Generates all result figures:                                        #
# - Bar charts (Fig. 5 and 6): bar_plots()                                          #
# - Bar charts combined-evaluation (Fig. 9 and 12): bar_plots_combined_evaluation() #
# - Time-step comparison line plots (Fig. 7 and 8): plot_timesteps()                #
# - Histograms (true vs predicted) (Fig. 10 and 11): plot_histograms()              #
# - Bar chart of PICP (Fig. 13): bar_plots_combined_evaluation()                    #
# - Time step comparison for NMPIW (Fig. 14): plot_nmpiw()                          #
# - Feature importance bar charts (Fig. A3): feature_importance()                   #
# --------------------------------------------------------------------------------- #

import argparse
import json
import os
from pathlib import Path
from cmcrameri import cm
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

plt.rcParams["ytick.major.pad"] = 10
plt.rcParams["xtick.major.pad"] = 10
plt.rcParams.update(
    {
        "text.usetex": True,
        "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}",
        "font.family": "sans-serif",
        "font.size": 16,
        "hatch.linewidth": 0.1,
    }
)
colors_cmap = cm.batlow(np.linspace(0, 1, 20))


# ---------------Helper functions--------------- #
def make_rgb_transparent(rgb, bg_rgb, alpha):
    return [alpha * c1 + (1 - alpha) * c2 for (c1, c2) in zip(rgb, bg_rgb)]


# ---------------Process rate names--------------- #
PROCESS_RATE_NAMES = {
    "QR_AC":  "Autoconversion",
    "QR_ACC": "Accretion",
    "QNC_SC": "Cloud droplet self-collection",
    "QNC_SC_POS": "Cloud droplet self-collection (pos.)",
    "QNC_SC_NEG": "Cloud droplet self-collection (neg.)",
    "QNR_SC": "Raindrop self-collection",
    "QNR_SC_POS": "Raindrop self-collection (pos.)",
    "QNR_SC_NEG": "Raindrop self-collection (neg.)",
    "QR_EVAP": "Rain evaporation",
    "QR_EVAP_AVG": "Rain evap. (averaged)",
    "QR_EVAP_THR": "Rain evap. (adaptive threshold)",
    "QSGH_EVAP": "Evaporation of melting snow, graupel, hail",
    "QI_HOM": "Homogeneous ice nucleation",
    "QI_HOMHET": "Heterogeneous ice nucleation",
    "QI_HOMHET_SCP": "Heterogeneous ice nucleation (SCP)",
    "QC_MELT": "Ice melting to cloud droplets",
    "QI_HOM_WIND": r"Homogeneous ice nucleation (with $u,v,w$)",
    "QI_HOMHET_WIND": r"Heterogeneous ice nucleation (with $u,v,w$)",
    "QC_MELT_WIND": r"Ice melting to cloud droplets (with $u,v,w$)",
    "QR_MELT": "Rain production by melting",
    "QR_RF": "Rain freezing to snow, graupel and hail",
    "QR_AC_AVG": "Autoconversion (averaged)",
    "QR_AC_THR": "Autoconversion (adaptive threshold)",
    "QR_ACC_AVG": "Accretion (averaged)",
    "QR_ACC_THR": "Accretion (adaptive threshold)",
    "QI_RF": "Rain freezing to ice",
    "QG_RF": "Rain freezing to graupel",
    "QH_RF": "Rain freezing to hail",
    "QX_RIMING": "Total riming",
    "QC_RIME_I": "Riming of ice with cloud droplets",
    "QR_RIME_I": "Riming of ice with raindrops",
    "QC_RIME_S": "Riming of snow with cloud droplets",
    "QR_RIME_S": "Riming of snow with raindrops",
    "QC_RIME_GH": "Riming of graupel or hail with cloud droplets",
    "QR_RIME_GH": "Riming of graupel or hail with raindrops",
    "QI_DEP": "Vapor deposition on ice",
    "QI_DEP_POS": "Vapor deposition on ice (pos.)",
    "QI_DEP_NEG": "Vapor deposition on ice (neg.)",
    "QS_DEP": "Vapor deposition on snow",
    "QS_DEP_POS": "Vapor deposition on snow (pos.)",
    "QS_DEP_NEG": "Vapor deposition on snow (neg.)",
    "QG_DEP": "Vapor deposition on graupel",
    "QG_DEP_POS": "Vapor deposition on graupel (pos.)",
    "QG_DEP_NEG": "Vapor deposition on graupel (neg.)",
    "QH_DEP": "Vapor deposition on hail",
    "QH_DEP_POS": "Vapor deposition on hail (pos.)",
    "QH_DEP_NEG": "Vapor deposition on hail (neg.)",
}

PROCESS_RATES_NAMEBREAK = {
    "QR_AC": "QR_AC", "QR_ACC": "QR_ACC", "QNC_SC": "QNC_SC", "QNR_SC": "QNR_SC", "QNR_SC_POS": "QNR_SC\n_POS",
    "QNR_SC_NEG": "QNR_SC\n_NEG", "QR_EVAP": "QR_EVAP", "QI_HOMHET": "QI_HET", "QI_HOMHET_SCP": "QI_HET\n(SCP)",
    "QR_RF": "QR_RF", "QR_MELT": "QR_MELT", "QX_RIMING": "QX\n_RIMING", "QI_DEP": "QI_DEP",
    "QI_DEP_POS": "QI_DEP\n(POS)", "QI_DEP_NEG": "QI_DEP\n(NEG)", "QSGH_EVAP": "QSGH\n_EVAP", "QI_HOM": "QI_HOM",
    "QC_MELT": "QC_MELT", "QI_RF": "QI_RF", "QG_RF": "QG_RF", "QH_RF": "QH_RF", "QC_RIME_I": "QC\n_RIME_I",
    "QR_RIME_I": "QR\n_RIME_I", "QC_RIME_S": "QC\n_RIME_S", "QR_RIME_S": "QR\n_RIME_S",
    "QC_RIME_GH": "QC\n_RIME_GH", "QR_RIME_GH": "QR\n_RIME_GH", "QS_DEP": "QS_DEP", "QS_DEP_POS": "QS_DEP\n(POS)",
    "QS_DEP_NEG": "QS_DEP\n(NEG)", "QG_DEP": "QG_DEP", "QG_DEP_POS": "QG_DEP\n(POS)", "QG_DEP_NEG": "QG_DEP\n(NEG)",
    "QH_DEP": "QH_DEP", "QH_DEP_POS": "QH_DEP\n(POS)", "QH_DEP_NEG": "QH_DEP\n(NEG)",
    # Appendix comparison variants
    "QI_HOM_WIND":    r"QI\_HOM, with $u,v,w$",
    "QI_HOMHET_WIND": r"QI\_HET, with $u,v,w$",
    "QC_MELT_WIND":   r"QC\_MELT, with $u,v,w$",
    "QR_AC_AVG": "QR\\_AC\n(avg.)", "QR_AC_THR": "QR\\_AC\n(thr.)",
    "QR_ACC_AVG": "QR\\_ACC\n(avg.)", "QR_ACC_THR": "QR\\_ACC\n(thr.)",
    "QR_EVAP_AVG": "QR\\_EVAP\n(avg.)", "QR_EVAP_THR": "QR\\_EVAP\n(thr.)",
}

PROCESS_RATES_NAMEBREAK_LONG = {
    "QR_AC": "Autoconversion\n(QR\\_AC)",
    "QR_ACC": "Accretion\n(QR\\_ACC)",
    "QNC_SC": "Cloud self-coll.\n(QNC\\_SC)",
    "QNR_SC": "Raindrop self-coll.\n(QNR\\_SC)",
    "QR_EVAP": "Rain evap.\n(QR\\_EVAP)",
    "QI_HOMHET": "Het. ice nuc.\n(QI\\_HET)",
    "QI_HOMHET_CQR": "Het. ice nuc.\n(QI\\_HET), CQR",
    "QI_HOMHET_SCP": "Het. ice nuc.\n(QI\\_HET), SCP",
    "QR_RF": "Rain freezing\n(QR\\_RF)",
    "QR_MELT": "Rain melting\n(QR\\_MELT)",
    "QX_RIMING": "Tot. riming\n(QX\\_RIMING)",
    "QI_DEP": "Ice dep.\n(QI\\_DEP)",
}

# TIME_STEP_NAMES = {
#     "inst_10min": "Inst., 10 min",
#     "acc_1min":   "Acc., 1 min",
#     "acc_10min":  "Acc., 10 min",
#     "acc_30min":  "Acc., 30 min",
# }
TIME_STEP_NAMES = {
    "inst_10min": f"Instantaneous process rates, 10 min output time step",
    "acc_1min": f"Accumulated process rates, 1 min output time step",
    "acc_10min": f"Accumulated process rates, 10 min output time step",
    "acc_30min": f"Accumulated process rates, 30 min output time step",
}


# ---------------Process rate group definitions--------------- #
SELECTED_CLASS = [
    "QR_AC", "QR_ACC", "QNC_SC", "QNR_SC", "QR_EVAP", "QI_HOMHET", "QR_RF", "QR_MELT", "QX_RIMING", "QI_DEP",
]
SELECTED_REG = [
    "QR_AC", "QR_ACC", "QNC_SC", "QNR_SC_POS", "QNR_SC_NEG", "QR_EVAP", "QI_HOMHET", "QR_RF", "QR_MELT", "QX_RIMING",
    "QI_DEP_POS", "QI_DEP_NEG",
]
REMAINING = [
    "QSGH_EVAP", "QI_HOM", "QC_MELT", "QI_RF", "QG_RF", "QH_RF", "QS_DEP", "QG_DEP", "QH_DEP", "QC_RIME_I", "QC_RIME_S",
    "QC_RIME_GH", "QR_RIME_I", "QR_RIME_S", "QR_RIME_GH",
]


def bar_plots_evaluation_results(args, plot_type):
    """ Plot metric values (R², PICP) for different process rates and models for the combined evaluation.

    Parameters
    ----------
    plot_type:
        - selected: only selected process rates, all four time steps
        - remaining: all other process rates, 10 minute output time step (inst. and acc.)
        - conformal_prediction: only selected process rates, 10 minute output time step (inst. and acc.),
            with conformal prediction results (PICP)
    """

    if plot_type == "selected":
        process_rates = SELECTED_CLASS
        time_steps = ["inst_10min", "inst_10min_log", "acc_10min", "acc_10min_log"]
        bar_width, offset = 0.2, 0.2
    elif plot_type == "remaining":
        process_rates = REMAINING
        time_steps = ["inst_10min", "inst_10min_log", "acc_10min", "acc_10min_log"]
        bar_width, offset = 0.3, 0.3
    elif plot_type == "conformal_prediction":
        process_rates = [
            "QR_AC", "QR_ACC", "QNC_SC", "QNR_SC", "QR_EVAP", "QI_HOMHET", "QI_HOMHET_SCP", "QR_RF",
            "QR_MELT", "QX_RIMING", "QI_DEP"
        ]
        time_steps = ["inst_10min", "inst_10min_log", "acc_10min", "acc_10min_log"]
        bar_width, offset = 0.2, 0.2

    colors = {
        "INST_10Min": make_rgb_transparent(colors_cmap[1], (1, 1, 1), 1.0),
        "ACC_10Min": make_rgb_transparent(colors_cmap[7], (1, 1, 1), 1.0),
    }
    facecolors = [
        make_rgb_transparent(colors["INST_10Min"], (1, 1, 1), 1.0),
        make_rgb_transparent(colors["INST_10Min"], (1, 1, 1), 0.5),
        make_rgb_transparent(colors["ACC_10Min"], (1, 1, 1), 1.0),
        make_rgb_transparent(colors["ACC_10Min"], (1, 1, 1), 0.5),
    ]

    fig_width = 24 / 2.54
    fig_height = 1.2**2 * fig_width / (1 + np.sqrt(5))
    fig, ax = plt.subplots(
        1, 1, figsize=(fig_width, 1.2 * fig_height), layout="constrained"
    )

    x = np.arange(len(process_rates))
    values = [[], [], [], []]

    for _, process_rate in enumerate(process_rates):
        for t, time_step in enumerate(time_steps):
            if time_step in ["inst_10min_log", "acc_10min_log"]:
                ts = time_step[:-4]
            else:
                ts = time_step
            if plot_type == "conformal_prediction":
                suffix = "_scp" if process_rate == "QI_HOMHET_SCP" else "_cqr_qnn"
                process_rate = process_rate.replace("QI_HOMHET_SCP", "QI_HOMHET")
            else:
                suffix = ""
            filename = (
                f"{args.output_path}/{ts}/results/evaluation/d_{process_rate.lower()}"
                + "_combined_evaluation"
                + suffix
                + ".txt"
            )
            try:
                with open(filename, "r") as f:
                    *_, last_line = f.readlines()
                results = last_line.split()
                if time_step in ["inst_10min", "acc_10min"] and plot_type != "conformal_prediction":
                    values[t].append(float(results[-1]))
                elif time_step in ["inst_10min", "acc_10min"] and plot_type == "conformal_prediction":
                    values[t].append(float(results[-4]))
                else:
                    values[t].append(float(results[-2]))
            except FileNotFoundError:
                values[t].append(np.nan)
    if plot_type == "conformal_prediction":
        ax.bar(x + bar_width*0, values[0], bar_width, color=facecolors[0], hatch="//", edgecolor='black', linewidth=0.5)
        ax.bar(x + bar_width*1, values[1], bar_width, color=facecolors[1], hatch="/", edgecolor='black', linewidth=0.5)
        ax.bar(x + bar_width*2, values[2], bar_width, color=facecolors[2], hatch="//", edgecolor='black', linewidth=0.5)
        ax.bar(x + bar_width*3, values[3], bar_width, color=facecolors[3], hatch="/", edgecolor='black', linewidth=0.5)
    else:
        for t, time_step in enumerate(time_steps):
            if time_step in ["inst_10min_log", "acc_10min_log"]:
                ax.bar(
                    x + offset*t, values[t], bar_width, color=facecolors[t],
                    label='$R^2$', edgecolor='black', hatch="\\\\"
                )
            else:
                ax.bar(
                    x + offset*t, values[t], bar_width,
                    color=facecolors[t], label='$R^2$', edgecolor='black',
                )

    ax.grid(alpha=0.25, axis='y')

    if plot_type != "conformal_prediction":
        ax.set_ylim(0, 1)
        ax.set_yticks(np.arange(0, 1.1, 0.1))
        ax.set_ylabel(r"$R^2$")
        ax2 = ax.twinx()
        ax2.set_ylim(0, 1)
        ax2.set_yticks(np.arange(0, 1.1, 0.1))
        ax2.set_ylabel(r"$R^2_\mathrm{{log}}$")
        ax.set_xlim(-bar_width, len(process_rates)-bar_width)

        inst_patch = mpatches.Patch(color=facecolors[0], label="Inst., 10 min")
        acc10_patch = mpatches.Patch(color=facecolors[2], label="Acc., 10 min")
        inst_log_patch = mpatches.Patch(
            facecolor=facecolors[1],
            edgecolor="black",
            hatch="\\\\",
            label="Inst., 10 min (log)",
        )
        acc10_log_patch = mpatches.Patch(
            facecolor=facecolors[3],
            edgecolor="black",
            hatch="\\\\",
            label="Acc., 10 min (log)",
        )

    else:
        ax.set_xlim(-0.3, len(process_rates)-0.3)
        ax.set_ylim(0, 100)
        ax.set_yticks(np.arange(0, 110, 10))
        ax.set_ylabel(r"PICP / \%")
        ax.axhline(90, color='k', linestyle='--')

        inst_patch = mpatches.Patch(facecolor=facecolors[0], edgecolor='black', hatch='/', label="Inst., 10 min")
        acc10_patch = mpatches.Patch(facecolor=facecolors[2], edgecolor='black', hatch='/', label="Acc., 10 min")
        inst_log_patch = mpatches.Patch(
            facecolor=facecolors[1], edgecolor='black', hatch='//', label="Inst., 10 min (rounded)"
        )
        acc10_log_patch = mpatches.Patch(
            facecolor=facecolors[3], edgecolor='black', hatch='//', label="Acc., 10 min (rounded)"
        )

    handles = [inst_patch, inst_log_patch, acc10_patch, acc10_log_patch]

    if plot_type == "selected":
        ax.set_xticks(
            x + 0.18,
            [PROCESS_RATES_NAMEBREAK_LONG[pr] for pr in process_rates],
            rotation=-50,
            fontsize=14,
            y=0.01,
        )
    elif plot_type == "conformal_prediction":
        ax.set_xlim(-0.3, len(process_rates)-0.3)
        ax.set_xticks(
            x + 0.15,
            [
                (
                    PROCESS_RATES_NAMEBREAK_LONG["QI_HOMHET_CQR"]
                    if pr == "QI_HOMHET"
                    else PROCESS_RATES_NAMEBREAK_LONG[pr]
                )
                for pr in process_rates
            ],
            rotation=-50,
            fontsize=14,
            y=0.01,
        )
    else:
        ax.set_xlim(-0.3, len(process_rates)-0.3)
        ax.set_xticks(
            x + 0.15,
            process_rates,
            rotation=-50,
            fontsize=14,
            y=0.01,
        )

    legend_pad = -0.08 if plot_type == "selected" else -0.12
    legend = fig.legend(
        handles=handles, handlelength=1.2, handletextpad=0.4, columnspacing=1.0, ncol=len(handles),
        loc='lower center', frameon=True, bbox_to_anchor=(0.5, legend_pad), bbox_transform=plt.gcf().transFigure
    )
    if plot_type == "conformal_prediction":
        suptitle = fig.suptitle(r"Combined evaluation, prediction intervals ($\alpha=0.1$)", y=1.05, fontsize=20)
    else:
        suptitle = fig.suptitle("Combined evaluation, deterministic performance", y=1.05, fontsize=20)
    fig.savefig(
        f"{args.plot_path}/bar_plot_combined_evaluation_{plot_type}.pdf",
        bbox_extra_artists=(legend, suptitle), bbox_inches='tight'
    )
    plt.clf()


def bar_plots_training_results(args, model_task):
    """ Plot metric values (F1, MCC for classification; RMSE, R² for regression) for each process rates
    and model for the training results.

    Parameters
    ----------
    plot_type : "selected", "remaining" (str)
        - relates to the process rates shown in the plot

    """

    if model_task == "classification":
        process_rates = SELECTED_CLASS
        id_metric_1, id_metric_2 = "F1", "MCC"
    else:
        process_rates = SELECTED_REG
        id_metric_1, id_metric_2 = "RMSE", "R2"
    time_steps = ["inst_10min", "acc_1min", "acc_10min", "acc_30min"]
    models = ['baseline', 'rf', 'xgb', 'nn']

    colors = {
        f"BASELINE_{id_metric_1}": make_rgb_transparent(colors_cmap[16], (1, 1, 1), 0.6),
        f"BASELINE_{id_metric_2}": make_rgb_transparent(colors_cmap[16], (1, 1, 1), 1.0),
        f"RF_{id_metric_1}": make_rgb_transparent(colors_cmap[18], (1, 1, 1), 0.6),
        f"RF_{id_metric_2}": make_rgb_transparent(colors_cmap[18], (1, 1, 1), 1.0),
        f"XGB_{id_metric_1}": make_rgb_transparent(colors_cmap[6], (1, 1, 1), 0.6),
        f"XGB_{id_metric_2}": make_rgb_transparent(colors_cmap[6], (1, 1, 1), 1.0),
        f"NN_{id_metric_1}": make_rgb_transparent(colors_cmap[2], (1, 1, 1), 0.6),
        f"NN_{id_metric_2}": make_rgb_transparent(colors_cmap[2], (1, 1, 1), 1.0),
    }

    fig_width = 24 / 2.54
    fig_height = fig_width * 4 / (1 + np.sqrt(5))
    rows, cols = 4, 1
    fig, ax = plt.subplots(
        rows, cols, figsize=(fig_width, fig_height), layout="constrained", sharey="row"
    )
    ax = ax.flatten()
    x = np.arange(len(process_rates))

    for t, time_step in enumerate(time_steps):
        values = {}
        for model in models:
            metric_1_vals, metric_2_vals = [], []
            for _, process_rate in enumerate(process_rates):
                filename = f"{args.output_path}/{time_step}/results/{model_task}/{model}_d_{process_rate.lower()}.txt"
                try:
                    with open(filename, "r") as f:
                        *_, last_line = f.readlines()
                    results = last_line.split()
                    if results[1] == "Error":
                        print(f"Error for {process_rate} with {model}, time step {time_step}")
                    if model_task == "classification":
                        (
                            metric_1_vals.append(float(results[2]))
                            if results[1] != "Error"
                            else metric_1_vals.append(np.nan)
                        )
                    (
                        metric_2_vals.append(float(results[-1]))
                        if (results[1]) != "Error"
                        else metric_2_vals.append(np.nan)
                    )
                except FileNotFoundError:
                    if model_task == "classification":
                        metric_1_vals.append(np.nan)
                    metric_2_vals.append(np.nan)
            if model_task == "classification":
                values[f"{model.upper()}_{id_metric_1}"] = metric_1_vals
            values[f"{model.upper()}_{id_metric_2}"] = metric_2_vals

        bar_width = 0.1 if model_task == "classification" else 0.2
        multiplier = 0.0
        for model, value in values.items():
            offset = bar_width * multiplier
            ax[t].bar(
                x + offset, value, bar_width, color=colors[model], label=model,
                hatch="//" if model.endswith(id_metric_1) else "", edgecolor='black', linewidth=0.5
            )
            multiplier += 1

        bar_width_offset = (
            3.5 * bar_width if model_task == "classification" else 1.5 * bar_width
        )
        ticks_process_rates = [PROCESS_RATES_NAMEBREAK[pr] for pr in process_rates]
        ax[t].set_xlim(-bar_width, len(process_rates)-bar_width)
        ax[t].set_ylim(0, 1)
        ax[t].set_xticks(x + bar_width_offset, ticks_process_rates, ha="center", fontsize=14)
        ax[t].set_yticks(np.arange(0, 1.1, 0.1))
        (
            ax[t].set_ylabel(
                "Classification scores" if model_task == "classification" else r"$R^2$"
            )
            if t % cols == 0
            else None
        )
        ax[t].grid(alpha=0.25, axis="y")
        ax[t].set_title(f"{TIME_STEP_NAMES[time_step]}")

    bl_patch = mpatches.Patch(color=colors[f"BASELINE_{id_metric_2}"], label='Baseline')
    rf_patch = mpatches.Patch(color=colors[f"RF_{id_metric_2}"], label='Random forest')
    xgb_patch = mpatches.Patch(color=colors[f"XGB_{id_metric_2}"], label='Gradient boosting')
    nn_patch = mpatches.Patch(color=colors[f"NN_{id_metric_2}"], label='Neural network')

    if model_task == "classification":
        hatch_1_patch = mpatches.Patch(facecolor='white', edgecolor='black', hatch='//', label='$F_1$')
        hatch_2_patch = mpatches.Patch(facecolor='white', edgecolor='black', label='MCC')
        legend = fig.legend(
            handles=[bl_patch, rf_patch, xgb_patch, nn_patch, hatch_1_patch, hatch_2_patch], handlelength=1.2,
            handletextpad=0.4, columnspacing=1.0, ncol=6, loc='lower center', frameon=True,
            bbox_to_anchor=(0.5, -0.05), bbox_transform=plt.gcf().transFigure
        )
    else:
        legend = fig.legend(
            handles=[bl_patch, rf_patch, xgb_patch, nn_patch], handlelength=1.2, handletextpad=0.4, columnspacing=1.0,
            ncol=4, loc='lower center', frameon=True, bbox_to_anchor=(0.5, -0.05), bbox_transform=plt.gcf().transFigure
        )
    suptitle = fig.suptitle(f"{model_task.capitalize()}", y=1.03, fontsize=20)
    fig.savefig(
        f"{args.plot_path}/bar_plot_results_{model_task}.pdf", bbox_extra_artists=(legend, suptitle),
        bbox_inches='tight'
    )


def bar_plots_appendix_results(args, plot_type):
    """ Plot metric values (R²) for different process rates and models for the appendix comparison plots.

    Parameters
    ----------
    plot_type: Type of plot to generate (str)
        - wind_fields: Fig. A3
        - compare_average: Fig. A5
        - compare_threshold: Fig. A6

    """

    if plot_type == "wind":
        process_rates = ["QI_HOM", "QI_HOM_WIND", "QI_HOMHET", "QI_HOMHET_WIND", "QC_MELT", "QC_MELT_WIND"]
        process_rate_names = {
            "QI_HOM": "QI_HOM",
            "QI_HOMHET": "QI_HET",
            "QC_MELT": "QC_MELT",
            "QI_HOM_WIND": r"QI_HOM, with $u$, $v$, $w$",
            "QI_HOMHET_WIND": r"QI_HET, with $u$, $v$, $w$",
            "QC_MELT_WIND": r"QC_MELT, with $u$, $v$, $w$",
        }
        time_step = "acc_1min"
    elif plot_type == "compare_average":
        process_rates = ["QR_AC", "QR_AC_AVG", "QR_ACC", "QR_ACC_AVG", "QR_EVAP", "QR_EVAP_AVG"]
        time_step = "acc_30min"
    elif plot_type == "compare_threshold":
        process_rates = ["QR_AC", "QR_AC_THR", "QR_ACC", "QR_ACC_THR", "QR_EVAP", "QR_EVAP_THR"]
        time_step = "acc_30min"
    models = ['rf', 'xgb', 'nn']

    colors = {
        "BASELINE_R2": make_rgb_transparent(colors_cmap[16], (1, 1, 1), 1.0),
        "RF_R2": make_rgb_transparent(colors_cmap[18], (1, 1, 1), 1.0),
        "XGB_R2": make_rgb_transparent(colors_cmap[6], (1, 1, 1), 1.0),
        "NN_R2": make_rgb_transparent(colors_cmap[2], (1, 1, 1), 1.0),
    }

    values = {}
    for model in models:
        R2 = []
        for _, process_rate in enumerate(process_rates):
            filename = f"{args.output_path}/{time_step}/results/regression/{model}_d_{process_rate.lower()}.txt"
            try:
                with open(filename, "r") as f:
                    *_, last_line = f.readlines()
                results = last_line.split()
                if results[1] == "Error":
                    print(f"Error for {process_rate} with {model}")
                R2.append(float(results[-1])) if results[1] != "Error" else R2.append(np.nan)
            except FileNotFoundError:
                print(f"File not found: {filename}")
                R2.append(np.nan)
        values[f"{model.upper()}_R2"] = R2

    fig_width = 24 / 2.54
    fig_height = 1.2 * fig_width / (1 + np.sqrt(5))
    fig, ax = plt.subplots(figsize=(fig_width, fig_height), layout="constrained")

    x = np.arange(len(process_rates))
    bar_width = 0.2
    multiplier = 0.0
    for model, value in values.items():
        offset = bar_width * multiplier
        ax.bar(x + offset, value, bar_width, color=colors[model], label=model)
        multiplier += 1
    ax.axhline(0, color='gray', linewidth=1)

    ax.set_ylim(-0.05, 1.0)
    ax.grid(alpha=0.25, axis='y')
    ax.set_xlim(-bar_width, len(process_rates)-bar_width)
    ax.set_xticks(x + bar_width, [process_rate_names[i] for i in process_rates])
    ax.set_yticks(np.arange(0, 1.1, 0.1))
    ax.set_ylabel(r"$R^2$")

    rf_patch = mpatches.Patch(color=colors["RF_R2"], label='Random forest')
    xgb_patch = mpatches.Patch(color=colors["XGB_R2"], label='Gradient boosting')
    nn_patch = mpatches.Patch(color=colors["NN_R2"], label='Neural network')
    legend = fig.legend(
        handles=[rf_patch, xgb_patch, nn_patch], handlelength=1.2, handletextpad=0.4, columnspacing=1.0, ncol=3,
        loc='lower center', frameon=True, bbox_to_anchor=(0.5, -0.05), bbox_transform=plt.gcf().transFigure
    )
    fig.savefig(
        f"{args.plot_path}/bar_plot_results_appendix_{plot_type}.pdf", bbox_extra_artists=(legend,),
        bbox_inches='tight'
    )


def plot_timesteps(args, task, plot_type):
    """ Plot metric values (MCC, R²) for different output time steps per process rate.
    """

    if plot_type == "main_text":
        process_rates = ["QR_AC", "QR_ACC", "QR_EVAP", "QI_HOMHET"]
    else:
        process_rates = ["QR_RF", "QR_MELT", "QX_RIMING"] + (
            ["QI_DEP"] if task == "classification" else ["QI_DEP_POS", "QI_DEP_NEG"]
        )
    time_steps = ["inst_10min", "acc_1min", "acc_2min", "acc_5min", "acc_10min", "acc_30min", "acc_60min"]
    time_step_labels = {
        "inst_10min": "Inst.",
        "acc_1min": "1 min",
        "acc_2min": "2 min",
        "acc_5min": "5 min",
        "acc_10min": "10 min",
        "acc_30min": "30 min",
        "acc_60min": "60 min"
    }
    models = ['baseline', 'rf', 'xgb', 'nn']
    id_metric = "R2" if task == "regression" else "MCC"

    colors = {
        f"BASELINE_{id_metric}": make_rgb_transparent(colors_cmap[16], (1, 1, 1), 1.0),
        f"RF_{id_metric}": make_rgb_transparent(colors_cmap[18], (1, 1, 1), 1.0),
        f"XGB_{id_metric}": make_rgb_transparent(colors_cmap[6], (1, 1, 1), 1.0),
        f"NN_{id_metric}": make_rgb_transparent(colors_cmap[2], (1, 1, 1), 1.0),
    }

    fig_width = 24 / 2.54
    fig_height = 2 * fig_width / (1 + np.sqrt(5))
    rows, cols = 2, 2
    fig, ax = plt.subplots(
        rows, cols, figsize=(fig_width, fig_height), layout='constrained', sharey="row", sharex="col"
    )
    ax = ax.flatten()

    for i, process_rate in enumerate(process_rates):
        all_values = {}
        for model in models:
            metric_values = []
            for time_step in time_steps:
                filename = f"{args.output_path}/{time_step}/results/{task}/{model}_d_{process_rate.lower()}.txt"
                try:
                    with open(filename, "r") as f:
                        *_, last_line = f.readlines()
                    results = last_line.split()
                    if results[1] == "Error":
                        print(f"Error for {process_rate} with {model}, time step {time_step}")
                        metric_values.append(np.nan)
                    elif float(results[-1]) < -1.0:
                        metric_values.append(-1.0)
                    else:
                        metric_values.append(float(results[-1]))
                except FileNotFoundError:
                    metric_values.append(np.nan)
            all_values[f"{model.upper()}_{id_metric}"] = metric_values

        if process_rate == "QI_DEP_NEG":
            i -= 1
        # Check if there are negative values and if they form a sequence at the beginning or end of the time steps
        # If so, they get a different line style
        for model, values in all_values.items():
            if sum(1 for v in values if v < 0) > 0:
                neg = [idx for idx, val in enumerate(values) if val < 0]
                check_sequence = all(neg[j] == neg[0] + j for j in range(len(neg)))
                if check_sequence:
                    if neg[0] == 0:
                        ax[i].plot(
                            np.arange(len(neg)+1), values[:len(neg)+1], linestyle=(0, (5, 12)), linewidth=1.0,
                            color=colors[model]
                        )
                        ax[i].plot(
                            np.arange(len(values))[len(neg):], values[len(neg):], '--', linewidth=1.5,
                            color=colors[model]
                        )
                        ax[i].plot(values, '.', markersize=8, label=model, color=colors[model])
                    elif neg[-1] == len(values)-1:
                        ax[i].plot(
                            np.arange(len(values))[-len(neg)-1:], values[-len(neg)-1:], linestyle=(0, (5, 12)),
                            linewidth=1.0, color=colors[model]
                        )
                        ax[i].plot(
                            np.arange(len(values))[:-len(neg)], values[:-len(neg)], '--', linewidth=1.5,
                            color=colors[model]
                        )
                        ax[i].plot(values, '.', markersize=8, label=model, color=colors[model])
                    else:
                        ax[i].plot(
                            np.arange(len(values))[neg[0]-1:neg[-1]+2], values[neg[0]-1:neg[0]+2],
                            linestyle=(0, (5, 12)), linewidth=1.0, color=colors[model]
                        )
                        ax[i].plot(
                            np.arange(len(values))[:neg[0]-1], values[:neg[0]-1], '--', linewidth=1.5,
                            color=colors[model]
                        )
                        ax[i].plot(
                            np.arange(len(values))[neg[0]+1:], values[neg[0]+1:], '--', linewidth=1.5,
                            color=colors[model]
                        )
                        ax[i].plot(values, '.', markersize=8, label=model, color=colors[model])
                else:
                    pass  # this case hopefully does not occur
            else:
                ax[i].plot(
                    values, ':.' if process_rate == "QI_DEP_POS" else '--.', markersize=8, linewidth=1.5, label=model,
                    color=colors[model]
                )

        ax[i].set_ylim(-0.1, 1.05)
        ax[i].set_xticks(
            np.arange(len(time_steps)), [time_step_labels[time_step] for time_step in time_steps], y=-0.01, fontsize=14
        )
        ax[i].set_ylabel(r"$R^2$" if task == "regression" else "MCC") if i % cols == 0 else None
        ax[i].axhline(0.0, linestyle='--', color='gray', linewidth=1)
        ax[i].axhline(1.0, linestyle='--', color='gray', linewidth=1)
        ax[i].grid(alpha=0.25)

        if process_rate == "QI_DEP_POS":
            ax[i].set_title(f"{PROCESS_RATE_NAMES['QI_DEP']} (pos. and neg. values)")
            line_dotted = Line2D([0, 1], [0, 1], linestyle=':', marker='.', color='k', label='Positive values')
            line_dashed = Line2D([0, 1], [0, 1], linestyle='--', marker='.', color='k', label='Negative values')
            ax[i].legend(
                handles=[line_dotted, line_dashed], ncol=1, handlelength=1.9, loc='upper right', frameon=True,
                bbox_to_anchor=(1.0, 0.95)
            )
        elif process_rate == "QI_DEP_NEG":
            continue
        else:
            ax[i].set_title(f"{PROCESS_RATE_NAMES[process_rate]}")

    if len(process_rates) < len(ax):
        for j in range(len(process_rates), len(ax)):
            fig.delaxes(ax[j])
        if task == "regression":
            fig.delaxes(ax[len(process_rates)-1])

    bl_patch = mpatches.Patch(color=colors[f"BASELINE_{id_metric}"], label='Baseline')
    rf_patch = mpatches.Patch(color=colors[f"RF_{id_metric}"], label='Random forest')
    xgb_patch = mpatches.Patch(color=colors[f"XGB_{id_metric}"], label='Gradient boosting')
    nn_patch = mpatches.Patch(color=colors[f"NN_{id_metric}"], label='Neural network')
    legend = fig.legend(
        handles=[bl_patch, rf_patch, xgb_patch, nn_patch], handlelength=1.2, handletextpad=0.4, columnspacing=1.0,
        ncol=4, loc='lower center', frameon=True, bbox_to_anchor=(0.5, -0.1), bbox_transform=plt.gcf().transFigure
    )
    suptitle = fig.suptitle(f"{task.capitalize()}", y=1.05, fontsize=20)
    fig.savefig(
        f"{args.plot_path}/plot_time_steps_{task}_{plot_type}.pdf",
        bbox_extra_artists=(legend, suptitle), bbox_inches='tight'
    )


def plot_nmpiw(args):
    """ Plot NMPIW values for different output time steps per process rate for conformal prediction.
    """

    process_rates = ["QR_AC", "QR_ACC", "QR_EVAP", "QR_MELT"]
    time_steps = ["inst_10min", "acc_1min", "acc_10min", "acc_30min"]
    time_step_labels = {
        "inst_10min": "Inst.",
        "acc_1min": "1 min",
        "acc_10min": "10 min",
        "acc_30min": "30 min",
    }
    colors = {
        "NMPIW": make_rgb_transparent(colors_cmap[2], (1, 1, 1), 1.0),
        "ROUNDED": make_rgb_transparent(colors_cmap[6], (1, 1, 1), 1.0),
    }

    fig_width = 24 / 2.54
    fig_height = 2 * fig_width / (1 + np.sqrt(5))
    rows, cols = 2, 2
    fig, ax = plt.subplots(
        rows, cols, figsize=(fig_width, fig_height), layout='constrained', sharey="row", sharex="col"
    )
    ax = ax.flatten()

    for i, process_rate in enumerate(process_rates):
        nmpiw, nmpiw_rounded = [], []
        for time_step in time_steps:
            filename = (
                f"{args.output_path}/{time_step}/results/evaluation/"
                f"d_{process_rate.lower()}_combined_evaluation_cqr_qnn.txt"
            )
            try:
                with open(filename, "r") as f:
                    *_, last_line = f.readlines()
                results = last_line.split()
                nmpiw.append(float(results[-3]))
                nmpiw_rounded.append(float(results[-1]))
            except FileNotFoundError:
                nmpiw.append(np.nan)
                nmpiw_rounded.append(np.nan)

        ax[i].plot(nmpiw, '--.', markersize=8, linewidth=1.5, color=colors["NMPIW"])
        ax[i].plot(nmpiw_rounded, '--.', markersize=8, linewidth=1.5, color=colors["ROUNDED"])

        ax[i].set_yscale("log")
        ax[i].set_xticks(
            np.arange(len(time_steps)), [time_step_labels[time_step] for time_step in time_steps], y=-0.01, fontsize=14
        )
        ax[i].set_ylabel("NMPIW") if i % 2 == 0 else None
        ax[i].grid(alpha=0.25)
        ax[i].set_title(f"{PROCESS_RATE_NAMES[process_rate]}")

    legend = fig.legend(
        handles=[
            mpatches.Patch(color=colors["NMPIW"], label="NMPIW"),
            mpatches.Patch(color=colors["ROUNDED"], label=r'$\mathrm{NMPIW}_\mathrm{rounded}$')
        ], handlelength=1.2, handletextpad=0.4, columnspacing=1.0,
        ncol=4, loc='lower center', frameon=True, bbox_to_anchor=(0.5, -0.1), bbox_transform=plt.gcf().transFigure
    )
    fig.savefig(
        f"{args.plot_path}/plot_time_steps_nmpiw.pdf",
        bbox_extra_artists=(legend,), bbox_inches='tight'
    )


def feature_importances(args):
    """ Plot RF feature importances for the three process rates with wind fields as inputs (Fig. A3).
    """

    process_rates = ["d_qi_hom_wind", "d_qi_homhet_wind", "d_qc_melt_wind"]
    input_variables = [
        "qnc", "qnr", "qni", "qns", "qng", "qnh", "qc", "qr", "qi", "qs", "qg", "qh", "qv", "rho", "temp", "pres"
    ]
    input_variables_prev_t = [
        "qnc_prev", "qnr_prev", "qni_prev", "qns_prev", "qng_prev", "qnh_prev",
        "qc_prev", "qr_prev", "qi_prev", "qs_prev", "qg_prev", "qh_prev"
    ]
    PROCESS_RATE_NAMES_WIND = {
        "QI_HOM_WIND": "Homogeneous ice nucleation",
        "QI_HOMHET_WIND": "Heterogenous ice nucleation",
        "QC_MELT_WIND": "Ice melting to cloud droplets",
    }

    variable_labels = {
        "qnc": r"$n_{c}$", "qnr": r"$n_{r}$", "qni": r"$n_{i}$", "qns": r"$n_{s}$", "qng": r"$n_{g}$",
        "qnh": r"$n_{h}$", "qnc_prev": r"$n_{c}^{t-1}$", "qnr_prev": r"$n_{r}^{t-1}$", "qni_prev": r"$n_{i}^{t-1}$",
        "qns_prev": r"$n_{s}^{t-1}$", "qng_prev": r"$n_{g}^{t-1}$", "qnh_prev": r"$n_{h}^{t-1}$",
        "qc": r"$q_{c}$", "qr": r"$q_{r}$", "qi": r"$q_{i}$", "qs": r"$q_{s}$", "qg": r"$q_{g}$", "qh": r"$q_{h}$",
        "qv": r"$q_{v}$", "qc_prev": r"$q_{c}^{t-1}$", "qr_prev": r"$q_{r}^{t-1}$", "qi_prev": r"$q_{i}^{t-1}$",
        "qs_prev": r"$q_{s}^{t-1}$", "qg_prev": r"$q_{g}^{t-1}$", "qh_prev": r"$q_{h}^{t-1}$",
        "qv_prev": r"$q_{v}^{t-1}$", "rho": r"$\rho$", "temp": r"$T$", "pres": r"$p$", "u": r"\boldmath $u$",
        "v": r"\boldmath $v$", "w": r"\boldmath $w$", "u_prev": r"\boldmath $u^{t-1}$",
        "v_prev": r"\boldmath $v^{t-1}$", "w_prev": r"\boldmath $w^{t-1}$",
    }
    indices = variable_labels.values()

    config_path = Path(args.config).resolve()
    with open(f"{config_path}/config.json", "r") as f:
        params = json.load(f)
    print(params)

    fig_width = 24 / 2.54
    fig_height = 1.2 * fig_width / (1 + np.sqrt(5))
    rows, cols = 1, 3
    fig, ax = plt.subplots(
        rows, cols, figsize=(fig_width, fig_height), layout="constrained"
    )
    ax = ax.flatten()

    for i, process_rate in enumerate(process_rates):
        params = params[process_rate]
        variables = params["input_variables"] + [f"{var}_prev" for var in params["variables_previous_timestep"]]

        filename = f"{args.output_path}/acc_1min/results/regression/rf_feature_importance_d_{process_rate.lower()}.npz"
        if not os.path.exists(filename):
            print(f"Feature importance file not found: {filename}")
            continue
        data = np.load(filename, allow_pickle=True)

        importances = data["importances"]
        std = data["std"]

        allvars = input_variables + ["u", "v", "w"] + input_variables_prev_t + ["u_prev", "v_prev", "w_prev"]
        indices = [var for var in allvars if var in variables]
        index_labels = [variable_labels[i] for i in indices]
        timestep_indices = [var for var in input_variables_prev_t if var in variables]
        timestep_index_labels = [variable_labels[i] for i in timestep_indices]

        features_importances = pd.Series(
            importances, index=index_labels
        ).drop(labels=timestep_index_labels).sort_values(ascending=True)
        std = pd.Series(
            std, index=index_labels
        ).drop(labels=timestep_index_labels).reindex(index=features_importances.index)

        features_importances.plot.barh(
            xerr=std, ax=ax[i],
            color=cm.batlow(features_importances/features_importances.max()),
            width=0.8, edgecolor='black', error_kw=dict(ecolor='black', linewidth=1.5, capsize=1.5, capthick=1.5)
        )
        ax[i].set_xlim(0, 0.6)
        ax[i].grid(visible=True, which='both', axis='x', linestyle='--', color='lightgrey', linewidth=0.5)

        ax[i].set_title(f"{PROCESS_RATE_NAMES_WIND[process_rate.replace('d_', '').upper()]}")
    xlabel = fig.text(0.5, -0.04, "Mean decrease in impurity", ha='center', va='center')
    fig.savefig(f"{args.plot_path}/feature_importances.pdf", bbox_extra_artists=(xlabel,), bbox_inches='tight')


def plot_histograms(args, integration_mode, time_step):
    """ Plot true vs predicted histograms from pre-computed CSV files.

    The CSV files are generated during evaluation in combined_evaluation.py with src/utils.py/histograms()
    and are stored in ${OUTPUT_PATH}/results/evaluation/histograms.

    """

    process_rates = [
        "d_qr_ac", "d_qr_acc", "d_qr_evap", "d_qi_homhet", "d_qnc_sc", "d_qr_rf", "d_qr_melt",
        "d_qx_riming", "d_qi_dep", "d_qnr_sc"
    ]  # this order needs to be maintained for the order of the subplots (shared x-axis)

    config_path = Path(args.config).resolve()
    with open(f"{config_path}/config.json", "r") as f:
        params = json.load(f)

    fig_width = 24 / 2.54
    fig_height = 1.8 * fig_width / (1 + np.sqrt(5))
    rows, cols = 2, 5
    fig, ax = plt.subplots(
        rows, cols, figsize=(fig_width, fig_height), layout="constrained", sharex="col", sharey="row",
    )
    ax = ax.flatten()

    for i, process_rate in enumerate(process_rates):
        if process_rate.endswith("_pos") or process_rate.endswith("_neg"):
            process_rate_base = process_rate[:-4]
        else:
            process_rate_base = process_rate
        lims = params[process_rate_base]["axis_limits"]

        for input_type, color in [("true_values", colors_cmap[0]), ("predicted_values", colors_cmap[13])]:
            csv_file = (
                f"{args.output_path}/{integration_mode}_{time_step}/results/evaluation/histograms/"
                f"{process_rate}_logscale_histogram_{input_type}.csv"
            )
            if not os.path.exists(csv_file):
                continue
            data = pd.read_csv(csv_file)
            data.loc[data.index[-1], 'hist'] = 0
            label = "True values" if input_type == "true_values" else "ML prediction"
            ax[i].step(
                data['bins_left'], data['hist'], where='post', alpha=1.0, linewidth=1.0, color=color, linestyle='-',
                antialiased=False, label=label
            )

        ax[i].set_xlim(lims) if process_rate in ("d_qnc_sc", "d_qnr_sc") else ax[i].set_xlim(lims[0], 1e-1)
        ax[i].set_xscale('symlog', linthresh=lims[0], linscale=0.5)
        ax[i].set_yscale('log')
        xtick_labels = []
        for tick in ax[i].get_xticks():
            if tick == 0:
                xtick_labels.append("0")
            elif tick == 1.0:
                xtick_labels.append("1.0")
            else:
                xtick_labels.append(rf"$10^{{{int(np.log10(abs(tick)))}}}$")
        ax[i].set_xticks(ax[i].get_xticks()[::3], xtick_labels[::3], fontsize=8)
        ax[i].minorticks_on()
        ax[i].grid(alpha=0.25)
        ax[i].set_title(f"{PROCESS_RATES_NAMEBREAK_LONG[process_rate.replace('d_', '').upper()]}")
        ax[i].set_ylabel("Counts") if i % cols == 0 else None
        if i > cols * (rows - 1) - 1:
            ax[i].set_xlabel(r"$|\partial_t n_k^X|$") if i == 9 else ax[i].set_xlabel(r"$|\partial_t q_k^X|$")

    legend_handles, _ = ax[0].get_legend_handles_labels()
    legend = fig.legend(
        handles=legend_handles, handlelength=1.2, handletextpad=0.4, columnspacing=1.0, ncol=2, loc='lower center',
        frameon=True, bbox_to_anchor=(0.5, -0.12), bbox_transform=plt.gcf().transFigure
    )
    os.makedirs(f"{args.plot_path}/histograms", exist_ok=True)
    plt.savefig(
        f"{args.plot_path}/histograms/logscale_combined_evaluation_{integration_mode}_{time_step}.pdf",
        bbox_extra_artists=(legend,), bbox_inches='tight'
    )
    plt.clf()
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument("--plot_path", type=str, required=True, default="./outputs/plots")
    parser.add_argument("--config", type=str, required=True, default="./configs")
    args = parser.parse_args()
    os.makedirs(args.plot_path, exist_ok=True)

    # ----------Main figures---------- #
    # Fig. 5 (classification), Fig. 6 (regression)
    bar_plots_training_results(args, "classification")
    bar_plots_training_results(args, "regression")
    # Fig. 7 (classification), Fig. 8 (regression)
    plot_timesteps(args, "classification", "main_text")
    plot_timesteps(args, "regression", "main_text")
    # Fig. 9 , Fig. 12
    bar_plots_evaluation_results(args, "selected")
    bar_plots_evaluation_results(args, "remaining")
    # Fig. 10, Fig. 11
    plot_histograms(args, "inst", "10min")
    plot_histograms(args, "acc", "10min")
    # Fig. 13
    bar_plots_evaluation_results(args, "conformal_prediction")
    # Fig. 14
    plot_nmpiw(args)

    # ----------Appendix figures---------- #
    # Fig. A1 (classification), Fig. A2 (regression)
    plot_timesteps(args, "classification", "appendix")
    plot_timesteps(args, "regression", "appendix")
    # Fig. A3
    bar_plots_appendix_results(args, "wind")
    # Fig. A4
    feature_importances(args)
    # Fig. A5 (averaged), Fig. A6 (threshold)
    bar_plots_appendix_results(args, "compare_average")
    bar_plots_appendix_results(args, "compare_threshold")
    # Fig. A7, Fig. A8
    plot_histograms(args, "acc", "1min")
    plot_histograms(args, "acc", "30min")


if __name__ == "__main__":
    main()
