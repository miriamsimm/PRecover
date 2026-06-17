# -------------ConformalMPR: plots.py------------- #
# Author: Miriam Simm                              #
# Email: miriam.simm@kit.edu                       #
# Description: Plotting functions for SCP and CQR. #
# ------------------------------------------------ #

from cmcrameri import cm
import matplotlib.pyplot as plt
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
cm_colors = cm.batlow(np.linspace(0, 1, 16))
red_blue_colors = cm.berlin(np.linspace(0, 1, 10))

process_rate_names = {
   "d_qr_ac": "Autoconversion",
   "d_qr_acc": "Accretion",
   "d_qr_evap": "Rain evaporation",
   "d_qi_homhet": "Heterogeneous ice nucleation",
   "d_qr_rf": "Rain freezing",
   "d_qr_melt": "Melting to rain",
   "d_qx_riming": "Riming",
   "d_qnr_sc": "Raindrop self-collection",
   "d_qnc_sc": "Cloud droplet self-collection",
   "d_qi_dep": "Vapor deposition on ice",
}

method_name = {
    "scp": "Split Conf. Prediction",
    "cqr": "Conf. Quantile Regression"
}


def binned_residuals(
    y_true, y_pred, n_bins, path, process_rate, method
):
    """ Plot spread of residuals (IQR and 90%), binned by true values, for SCP and CQR.
    Not shown in the manuscript.

    Parameters
    ----------
    y_true: true target values (numpy array)
    y_pred: predicted target values (numpy array)
    n_bins: number of bins to use for binning (int)
    path: file path to save the plot (str)
    process_rate: key for the process rate name (str)
    method: "scp" or "cqr" (str)

    """

    residuals = np.abs(y_true - y_pred)/np.abs(y_true)
    bins = np.logspace(
        np.log10(np.nanpercentile(y_true, 1)),
        np.log10(np.nanpercentile(y_true, 99)),
        n_bins + 1
    )
    index = np.digitize(y_true, bins) - 1
    bin_centers = []
    spread_iqr, spread_p90 = [], []
    for i in range(n_bins):
        mask = index == i
        if len(mask) > 0:
            bin_centers.append(np.nanmean(y_true[mask]))
            spread_iqr.append(np.nanpercentile(residuals[mask], 75) - np.nanpercentile(residuals[mask], 25))
            spread_p90.append(np.nanpercentile(residuals[mask], 95) - np.nanpercentile(residuals[mask], 5))
    bin_centers = np.array(bin_centers)
    spread_iqr = np.array(spread_iqr)
    spread_p90 = np.array(spread_p90)
    plt.figure(figsize=(5, 5))
    plt.plot(
        bin_centers, spread_iqr, marker='o', label=r'IQR spread', color=red_blue_colors[8], markersize=3, linewidth=2
    )
    plt.plot(
        bin_centers, spread_p90, marker='o', label=r'90\% spread', color=red_blue_colors[-9], markersize=3, linewidth=2
    )
    plt.gca().set_xscale("log")
    if (
        np.log10(np.max(spread_iqr)) - np.log10(np.min(spread_iqr))
    ) >= 2 or (
        np.log10(np.max(spread_p90)) - np.log10(np.min(spread_p90))
    ) >= 2:
        plt.gca().set_yscale("log")
    plt.xlim([min(bin_centers), max(bin_centers)])
    plt.ylim([min(spread_iqr.min(), spread_p90.min())*0.9, max(spread_iqr.max(), spread_p90.max())*1.1])
    plt.xlabel(r"True values / ${{\mathrm{{kg}}\,\mathrm{{kg}}^{{-1}}\,\mathrm{{t}}_\mathrm{{fast}}^{{-1}}}}$")
    plt.ylabel("Normalized spread of residuals")
    plt.title(f"{process_rate_names[process_rate]}, {method_name[method]}")
    plt.legend(fontsize=12)
    plt.grid(alpha=0.25)
    plt.savefig(path, bbox_inches='tight')
    plt.clf()
    plt.close()


def binned_PICP_NMPIW(
    y_true, lower, upper, lower_rounded, upper_rounded, n_bins, path, process_rate, method,
    q_hat=None
):
    """ Plot PICP and NMPIW, binned by true values, for SCP and CQR.
    Not shown in the manuscript.

    Parameters
    ----------
    y_true: true target values (numpy array)
    lower: lower bounds of prediction intervals (numpy array)
    upper: upper bounds of prediction intervals (numpy array)
    lower_rounded: lower bounds of rounded prediction intervals (numpy array)
    upper_rounded: upper bounds of rounded prediction intervals (numpy array)
    n_bins: number of bins to use for binning (int)
    path: file path to save the plot (str)
    process_rate: name of the process rate (str)
    method: "scp" or "cqr" (str)
    q_hat: optional, specify q_hat (only used for SCP) (list of floats)

    """

    print(f"Length of y_true before masking: {len(y_true)}")
    df = pd.DataFrame({
        'y_true': y_true,
        'lower': lower,
        'upper': upper,
        'lower_rounded': lower_rounded,
        'upper_rounded': upper_rounded
    })
    df_masked = df[df['y_true'] >= 1e-12]
    y_true = df_masked['y_true'].values
    lower = df_masked['lower'].values
    upper = df_masked['upper'].values
    lower_rounded = df_masked['lower_rounded'].values
    upper_rounded = df_masked['upper_rounded'].values
    print(f"Length of y_true after masking: {len(y_true)}")

    bins = 10.0**np.arange(
        int(np.floor(np.log10(np.nanpercentile(y_true, 1)))),
        int(np.ceil(np.log10(np.nanpercentile(y_true, 99)))) + 1,
    )
    print(f"Bins: {bins}, number of bins: {len(bins)-1}")
    index = np.digitize(y_true, bins) - 1
    bin_centers, PICP, NMPIW, PICP_rounded, NMPIW_rounded = [], [], [], [], []
    for i in range(len(bins)-1):
        mask = index == i
        if len(mask) > 0:
            try:
                min_val, max_val = np.min(y_true[mask]), np.max(y_true[mask])
                print(f"Min and max values: {min_val}, {max_val}")
                bin_centers.append(np.nanmedian(y_true[mask]))
                PICP.append(
                    (np.sum((y_true[mask] >= lower[mask]) & (y_true[mask] <= upper[mask])) / len(y_true[mask]))*100
                )
                NMPIW.append(
                    np.mean(abs(upper[mask] - lower[mask])) / (np.max(y_true[mask]) - np.min(y_true[mask]))
                )
                PICP_rounded.append(
                    (np.sum(
                        (y_true[mask] >= lower_rounded[mask]) & (y_true[mask] <= upper_rounded[mask])
                    ) / len(y_true[mask]))*100
                )
                NMPIW_rounded.append(
                    np.mean(abs(upper_rounded[mask] - lower_rounded[mask])) / (np.max(y_true[mask]) - np.min(y_true[mask]))
                )
            except Exception as e:
                print(f"Error processing bin {i} with mask {mask}: {e}")
                PICP.append(0.0)
                NMPIW.append(0.0)
                PICP_rounded.append(0.0)
                NMPIW_rounded.append(0.0)
    bin_centers = np.array(bin_centers)
    PICP = np.array(PICP)
    NMPIW = np.array(NMPIW)
    PICP_rounded = np.array(PICP_rounded)
    NMPIW_rounded = np.array(NMPIW_rounded)

    _, ax1 = plt.subplots(figsize=(5, 5))
    ax1.plot(
        bin_centers, NMPIW, marker='o', linestyle='-', color=cm_colors[0], markersize=3, label='NMPIW', linewidth=2
    )
    ax1.plot(
        bin_centers, NMPIW_rounded, marker='o', linestyle='-', color=cm_colors[3], markersize=3, label='NMPIW - Rounded',
        linewidth=2
    )
    ax2 = ax1.twinx()
    ax2.plot(
        bin_centers, PICP, marker='o', linestyle='-', color=cm_colors[12], markersize=3, label='PICP', linewidth=2
    )
    ax2.plot(
        bin_centers, PICP_rounded, marker='o', linestyle='-', color=cm_colors[15], markersize=3, label='PICP - Rounded',
        linewidth=2
    )
    ax1.set_xscale("log")
    if (
        np.log10(np.max(NMPIW)) - np.log10(np.min(NMPIW))
    ) >= 2 or (
        np.log10(np.max(NMPIW_rounded)) - np.log10(np.min(NMPIW_rounded))
    ) >= 2:
        ax1.set_yscale("log")
    if q_hat is not None:
        for i, q in enumerate(q_hat):
            ax2.axvline(x=q, color=cm_colors[9 + (i*3)], linestyle='--', label=r"$Q_{{1-\alpha}}$")
    ax2.axhline(90, color='darkgray', linestyle='--')
    ax2.annotate(
        r'Target coverage (90\%)', xy=(0.99, 93), xycoords=('axes fraction', 'data'), horizontalalignment='right',
        color='darkgray'
    )
    ax1.set_xlim([min(bin_centers), max(bin_centers)])
    ax2.set_ylim(0, 100)
    ax1.set_xlabel(r"True values / ${{\mathrm{{kg}}\,\mathrm{{kg}}^{{-1}}\,\mathrm{{t}}_\mathrm{{fast}}^{{-1}}}}$")
    ax1.set_ylabel(r"NMPIW")
    ax2.set_ylabel(r"PICP / \%")
    plt.title(f"{process_rate_names[process_rate]}, {method_name[method]}")
    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    handles = handles1 + handles2
    labels = labels1 + labels2
    if method == "cqr":
        loc = "center right"
    else:
        loc = "lower left"
    plt.legend(
        handles, labels, ncol=1, handlelength=1.0, handletextpad=0.4, borderpad=0.3, columnspacing=1.0,
        loc=loc, fontsize=10
    )
    plt.grid(alpha=0.25)
    plt.savefig(path, bbox_inches='tight')
    plt.clf()
    plt.close()


def plot_intervals(
    y_true, y_pred, lower, upper, path, process_rate, method, q_hat=None
):
    """ Plot calibrated prediction intervals for SCP and CQR.
    Not shown in the manuscript.

    Parameters
    ----------
    y_true: true target values (numpy array)
    y_pred: predicted target values (numpy array)
    lower: lower bounds of prediction intervals (numpy array)
    upper: upper bounds of prediction intervals (numpy array)
    path: file path to save the plot (str)
    process_rate: name of the process rate (str)
    method: "scp" or "cqr" (str)
    q_hat: optional, specify q_hat (only used for SCP) (float)

    """

    if len(y_true) > 5000:  # Random sampling for better visualization
        sample_indices = np.random.choice(len(y_true), size=5000, replace=False)
        y_true = y_true[sample_indices]
        y_pred = y_pred[sample_indices]
        lower = lower[sample_indices]
        upper = upper[sample_indices]
    if method == "cqr":
        label_scatter = "Midpoint"
    else:
        label_scatter = "Predicted values"
    plt.figure(figsize=(5, 5))
    plt.scatter(y_true, y_pred, color='black', s=1.0, alpha=1.0, marker='o', lw=0, zorder=10, label=label_scatter)
    correct = (y_true >= lower) & (y_true <= upper)
    yerr_lower_correct = y_pred[correct] - lower[correct]
    if min(yerr_lower_correct) < 0:
        for i in range(len(yerr_lower_correct)):
            if yerr_lower_correct[i] < 0:
                yerr_lower_correct[i] = 0
    yerr_upper_correct = upper[correct] - y_pred[correct]
    if min(yerr_upper_correct) < 0:
        for i in range(len(yerr_upper_correct)):
            if yerr_upper_correct[i] < 0:
                yerr_upper_correct[i] = 0
    yerr_lower_incorrect = y_pred[~correct] - lower[~correct]
    if min(yerr_lower_incorrect) < 0:
        for i in range(len(yerr_lower_incorrect)):
            if yerr_lower_incorrect[i] < 0:
                yerr_lower_incorrect[i] = 0
    yerr_upper_incorrect = upper[~correct] - y_pred[~correct]
    if min(yerr_upper_incorrect) < 0:
        for i in range(len(yerr_upper_incorrect)):
            if yerr_upper_incorrect[i] < 0:
                yerr_upper_incorrect[i] = 0
    plt.errorbar(
        y_true[correct],
        y_pred[correct],
        yerr=[yerr_lower_correct, yerr_upper_correct],
        color='green',
        alpha=1.0,
        linestyle='None',
        elinewidth=0.5,
        capsize=1.0,
        label='Inside prediction interval'
    )
    plt.errorbar(
        y_true[~correct],
        y_pred[~correct],
        yerr=[yerr_lower_incorrect, yerr_upper_incorrect],
        color='red',
        alpha=1.0,
        linestyle='None',
        elinewidth=0.5,
        capsize=1.0,
        label='Outside prediction interval'
    )
    # lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    lims = [1e-12, 1e-4]
    plt.xlim(lims)
    plt.ylim(lims)
    plt.plot(lims, lims, "--", color="k")
    plt.xlabel(r"True values / ${{\mathrm{{kg}}\,\mathrm{{kg}}^{{-1}}\,\mathrm{{t}}_\mathrm{{fast}}^{{-1}}}}$")
    if method == "cqr":
        plt.ylabel(
            r"Midpoint of ${{\hat{{Q}}_{{0.05}}}}$ and ${{\hat{{Q}}_{{0.95}}}}$ / ${{\mathrm{{kg}}\,\mathrm{{kg}}^{{-1}}\,\mathrm{{t}}_\mathrm{{fast}}^{{-1}}}}$"
        )
    else:
        plt.ylabel(r"Predicted values / ${{\mathrm{{kg}}\,\mathrm{{kg}}^{{-1}}\,\mathrm{{t}}_\mathrm{{fast}}^{{-1}}}}$")
    if q_hat is not None:
        plt.axvline(x=q_hat, color="gray", linestyle='--')
        plt.axhline(y=q_hat, color="gray", label=r"$Q_{1-\alpha}$", linestyle='--')
    plt.legend(loc="upper left", markerscale=5, fontsize=12)
    plt.gca().set_xscale("log")
    plt.gca().set_yscale("log")
    plt.title(f"{process_rate_names[process_rate]}, {method_name[method]}")
    plt.savefig(path, bbox_inches='tight')
    plt.clf()
    plt.close()
