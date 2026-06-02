# ----------------------------PRecover: plot_training.py--------------------------- #
# Author: Miriam Simm                                                               #
# Email: miriam.simm@kit.edu                                                        #
# Description: Plots for training results and diagnostics (not shown in manuscript) #
# --------------------------------------------------------------------------------- #

from cmcrameri import cm
import matplotlib as mpl
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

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
fig_width = 1.5 * 12 / 2.54
fig_height = 1.5 * fig_width * 2 / (1 + np.sqrt(5))
cm_colors = cm.batlow(np.linspace(0, 1, 10))


def pdf_plot(args, y_true, y_pred):
    """ Plot histograms of true and predicted values on a logarithmic scale.
    """

    # os.makedirs(f"{args.output_path}/plots/{args.model_task}", exist_ok=True)  TODO: do I need this? Check paths
    plt.figure(figsize=(fig_width, fig_height), layout='constrained')
    plt.hist(
        y_true, 100, log=True, histtype="step",
        color=cm_colors[0], fill=False, label="True values"
    )
    plt.hist(
        y_pred, 100, log=True, histtype="step",
        color=cm_colors[0], fill=True, alpha=0.2, label="Predicted values"
    )
    plt.legend(loc="best")
    plt.title(f"{args.process_rate_name}")
    plt.savefig(
        f"{args.output_path}/plots/{args.model_task}/{args.process_rate}_pdf_plot.pdf",
        dpi=300, bbox_inches="tight"
    )
    plt.clf()
    plt.close()


def scatter_plot(args, y_true, y_pred):
    """ Scatter plot of true vs predicted values with a 1-1 reference line and logarithmic axes.
    """

    # os.makedirs(f"{args.output_path}/plots/{args.model_task}", exist_ok=True)  TODO: do I need this? Check paths
    _, ax = plt.subplots(figsize=(fig_height, fig_height), layout="constrained")
    ax.set_aspect("equal")
    ax.scatter(y_true, y_pred, s=0.5, color=cm_colors[2])
    ax.set_xlabel("True Values")
    ax.set_ylabel("Predicted Values")

    x_min, x_max = np.percentile(y_true, [5, 95])
    y_min, y_max = np.percentile(y_pred, [5, 95])
    axis_limits = [min(x_min, y_min), max(x_max, y_max)]
    ax.plot(axis_limits, axis_limits, "--", color="k")
    try:
        ax.set_xscale("log")
        ax.set_yscale("log")
        x_major = mpl.ticker.LogLocator(base=10.0, numticks=4)
        y_major = mpl.ticker.LogLocator(base=10.0, numticks=4)
        ax.xaxis.set_major_locator(x_major)
        ax.yaxis.set_major_locator(y_major)
        ax.set_xlim(axis_limits)
        ax.set_ylim(axis_limits)
    except Exception:
        pass
    ax.set_title(f"{args.process_rate_name}")
    plt.savefig(
        f"{args.output_path}/plots/{args.model_task}/{args.current_process_rate}_scatter_plot.png",
        dpi=300, bbox_inches="tight"
    )
    plt.clf()
    plt.close()


def hexbin_scatter_plot(args, y_true, y_pred):
    """" Hexbin scatter plot of true vs predicted values with a 1-1 reference line and logarithmic axes.
    """

    # os.makedirs(f"{args.output_path}/plots/{args.model_task}", exist_ok=True)  TODO: do I need this? Check paths
    try:
        fig, ax = plt.subplots(figsize=(fig_height, fig_height), layout='constrained')

        values = pd.DataFrame({'true_values': y_true, 'predicted_values': y_pred})
        values_to_plot = values[values['true_values'] > 0]
        print(f"Shapes of true and predicted values: {y_true.shape}, {y_pred.shape}")

        ax.set_aspect('equal')
        hb = ax.hexbin(
            values_to_plot["true_values"], values_to_plot["predicted_values"],
            gridsize=1000, bins='log', cmap=cm.navia, mincnt=1,
            xscale='log', yscale='log'
        )
        divider = make_axes_locatable(ax)
        fig.colorbar(hb, cax=divider.append_axes("right", size="5%", pad=0.1))
        ax.set_xlabel(r'True Values')
        ax.set_ylabel(r'Predicted Values')

        x_min, x_max = np.percentile(y_true, [5, 95])
        y_min, y_max = np.percentile(y_pred, [5, 95])
        axis_limits = [min(x_min, y_min), max(x_max, y_max)]
        ax.set_xlim(axis_limits)
        ax.set_ylim(axis_limits)
        ax.plot(axis_limits, axis_limits, '--', color='k')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.xaxis.set_major_locator(mpl.ticker.LogLocator(base=10.0, numticks=4))
        ax.yaxis.set_major_locator(mpl.ticker.LogLocator(base=10.0, numticks=4))
        ax.set_title(f"{args.process_rate_name}")
        plt.savefig(
            f"{args.output_path}/plots/{args.model_task}/{args.process_rate}_hexbin_plot.png",
            dpi=300, bbox_inches="tight"
        )
        plt.clf()
        plt.close()
    except Exception:
        pass


def confusion_matrix_plot(args, y_true, y_pred):
    """ Confusion matrix plot for classification tasks, showing the counts of true vs predicted classes.
    """

    # os.makedirs(f"{args.output_path}/plots/classification", exist_ok=True)  TODO: do I need this? Check paths
    cmatrix = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(
        cmatrix, display_labels=[i for i in range(args.num_outputs)]
    )
    _, ax = plt.subplots(figsize=(fig_height, fig_height), layout='constrained')
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"{args.process_rate_name}")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    plt.savefig(
        f"{args.output_path}/plots/{args.model_task}/{args.process_rate}_confmat.pdf",
        dpi=300, bbox_inches="tight"
    )
    plt.clf()
    plt.close()
