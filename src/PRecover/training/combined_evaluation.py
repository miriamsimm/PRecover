# -------------------PRecover: combined_evaluation.py------------------- #
# Author: Miriam Simm                                                    #
# Email: miriam.simm@kit.edu                                             #
# Description: Combined evaluation on second test set                    #
# Classification on evaluation data → regression on the non-zero subset  #
#   → optionally:  evaluates conformal prediction intervals (CQR or SCP) #
# ---------------------------------------------------------------------- #

import argparse
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
from PRecover.utils import (
    compute_metrics, histograms, ml_prediction, set_seed, transform_features, cqr_prediction
)
from PRecover.training.plot_training import hexbin_scatter_plot
from ConformalMPR.utils import (
    compute_PICP_NMPIW, prediction_intervals_scp
)
from ConformalMPR.plots import (
    plot_intervals, binned_residuals, binned_PICP_NMPIW
)


def main():
    """ Run the full combined-evaluation pipeline for one process rate.

    Steps:
    1. Load or create the preprocessed evaluation dataset (.npz)
    2. Run classification to split grid points into zero / non-zero classes
    3. Run regression on the non-zero subset
    4. Merge results and compute combined metrics
    5. Optionally evaluate SCP or CQR prediction intervals

    Note: The script assumes that the preprocessed .nc files for the evaluation dates already exist.
    """

    # ---------------Argument parsing--------------- #
    parser = argparse.ArgumentParser()
    # Runscript flags
    parser.add_argument("--model_task", type=str)
    parser.add_argument("--timestep", type=str)
    parser.add_argument("--integration_mode", type=str)
    parser.add_argument("--transform", type=str)
    parser.add_argument("--scaling_method", type=str)
    parser.add_argument("--sample_size", type=float)
    parser.add_argument("--method", type=str)
    parser.add_argument("--cqr_model", type=str, default="nn")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--process_rate", type=str)
    parser.add_argument("--config_path", type=str)
    parser.add_argument("--data_path", type=str)
    parser.add_argument("--model_path", type=str)
    parser.add_argument("--output_path", type=str)
    parser.add_argument("--plot_path", type=str)
    parser.add_argument("--results_path", type=str)
    parser.add_argument("--config", type=str)
    # Extra flags
    parser.add_argument("--process_rate_name", type=str)
    parser.add_argument("--num_outputs", type=int)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--use_old_models", action='store_true')
    args = parser.parse_args()
    set_seed(args.seed)

    config_path = Path(args.config).resolve()
    with open(config_path, "r") as f:
        params = json.load(f)
    params = params[args.process_rate]
    print(f"Process rate: {args.process_rate}, Parameters: {params}")

    if args.integration_mode == "acc":
        variables = (
            params["input_variables"]
            + [f"{var}_prev" for var in params["variables_previous_timestep"]]
            + [args.process_rate]
        )
    else:
        variables = params["input_variables"] + [args.process_rate]
    args.process_rate_name = params["full_name"]

    # ----------Load and preprocess data---------- #
    eval_dir = f"{args.output_path}/preprocessed_data/evaluation"
    os.makedirs(eval_dir, exist_ok=True)
    filename = f"{eval_dir}/{args.process_rate}_combined_evaluation.npz"

    date_list = ["20230121", "20230223", "20230325", "20230423", "20230522", "20230623", "20230723"]

    if not os.path.exists(filename) and all(
        os.path.exists(
            f"{args.data_path}/{args.process_rate}_{date}_{args.integration_mode}_{args.timestep}.nc"
        )
        for date in date_list
    ):
        data = pd.concat(
            [
                xr.open_dataset(
                    f"{args.data_path}/{args.process_rate}_{date}_{args.integration_mode}_{args.timestep}.nc"
                )
                .to_dataframe()
                .reset_index(drop=True)[variables]
                for date in date_list
            ],
        ).to_numpy()

        if args.process_rate == "d_qnc_sc":
            data[:, -1] = np.abs(data[:, -1])

        print(f"Total number of samples before sampling: {len(data[:, -1])}")
        sampling_indices = np.random.choice(len(data[:, -1]), size=int(args.sample_size), replace=False)
        data = data[sampling_indices]

        data[:, :-1] = transform_features(
            args, data[:, :-1], variables, model_task="classification", direction="apply"
        )

        if params["num_classes"] == 3:
            labels_class = (
                np.where(
                    data[:, -1] > params["threshold"],
                    2,
                    np.where(data[:, -1] < -params["threshold"], 0, 1),
                )
            ).astype(int)
        elif params["num_classes"] == 2:
            labels_class = (np.where(data[:, -1] > params["threshold"], 1, 0)).astype(
                int
            )

        np.savez(
            filename,
            features=data[:, :-1],
            labels=data[:, -1],
            labels_class=labels_class,
        )
        X = data[:, :-1]
        y = data[:, -1]
        y_class = labels_class

    elif os.path.exists(filename) and all(
        os.path.exists(
            f"{args.data_path}/{args.process_rate}_{date}_{args.integration_mode}_{args.timestep}.nc"
        )
        for date in date_list
    ):
        data = np.load(filename)
        X = data["features"]
        y = data["labels"]
        y_class = data["labels_class"]
        data.close()
    else:
        raise FileNotFoundError("Data does not yet exist.")

    # ----------Classification step---------- #
    args.num_outputs = params["num_classes"]
    df = pd.DataFrame(X, columns=[f"{var}" for var in variables[:-1]])
    df["true_values"] = y
    df["true_class"] = y_class
    df["predicted_class"] = ml_prediction(
        args, X, model_task="classification", model_type=params["classifier"]
    )

    if params["num_classes"] == 2:  # 1: np.where(data[:, -1] > threshold
        # 0: np.where(data[:, -1] < threshold
        df_0 = df[df["predicted_class"] == 0]
        df_pos = df[df["predicted_class"] == 1]
    elif params["num_classes"] == 3:
        # 0: np.where(data[:, -1] < -threshold
        # 2: np.where(data[:, -1] > threshold
        # 1: values > -threshold and < threshold
        df_neg = df[df["predicted_class"] == 0]
        df_0 = df[df["predicted_class"] == 1]
        df_pos = df[df["predicted_class"] == 2]
    X_pos = df_pos[[f"{var}" for var in variables[:-1]]].to_numpy()
    y_pos = df_pos["true_values"].to_numpy()
    if params["num_classes"] == 3:
        X_neg = df_neg[[f"{var}" for var in variables[:-1]]].to_numpy()
        y_neg = df_neg["true_values"].to_numpy()

    compute_metrics(
        args, df["true_class"], df["predicted_class"],
        filename_prefix="classification_evaluation",
    )

    X_pos = transform_features(
        args, X_pos, variables, model_task="classification", direction="apply_inverse"
    )
    if params["num_classes"] == 3:
        X_neg = transform_features(
            args, X_neg, variables, model_task="classification", direction="apply_inverse",
        )

    # ----------Regression step---------- #
    args.num_outputs = 1

    if params["num_classes"] == 2:
        X_pos = transform_features(
            args, X_pos, variables, model_task="regression", direction="apply"
        )
        y_pred_pos = ml_prediction(
            args, X_pos, model_task="regression", model_type=params["regressor"]
        )
        compute_metrics(args, y_pos, y_pred_pos, filename_prefix="regression_evaluation")
        hexbin_scatter_plot(args, y_pos, y_pred_pos)
        y_pred_final = np.concatenate((np.zeros(len(df_0)), y_pred_pos), axis=0)
        y_true_final = np.concatenate((df_0["true_values"].to_numpy(), y_pos), axis=0)

    elif params["num_classes"] == 3:
        X_pos = transform_features(
            args, X_pos, variables, model_task="regression",
            process_rate=args.process_rate + "_pos", direction="apply"
        )
        X_neg = transform_features(
            args, X_neg, variables, model_task="regression",
            process_rate=args.process_rate + "_neg", direction="apply"
        )
        y_pred_pos = ml_prediction(
            args, X_pos, model_task="regression", model_type=params["regressor"],
            process_rate=args.process_rate + "_pos"
        )
        y_pred_neg = -ml_prediction(
            args, X_neg, model_task="regression", model_type=params["regressor"],
            process_rate=args.process_rate + "_neg"
        )
        compute_metrics(args, y_pos, y_pred_pos, filename_prefix="regression_evaluation_pos")
        compute_metrics(args, y_neg, y_pred_neg, filename_prefix="regression_evaluation_neg")
        hexbin_scatter_plot(args, y_pos, y_pred_pos)
        hexbin_scatter_plot(args, y_neg, y_pred_neg)
        y_pred_final = np.concatenate((y_pred_neg, np.zeros(len(df_0)), y_pred_pos), axis=0)
        y_true_final = np.concatenate((y_neg, df_0["true_values"].to_numpy(), y_pos), axis=0)
        # TODO: check if all signs are correct

    print(f"Final true values: {y_true_final.shape} \n{y_true_final}")
    print(f"Final predicted values: {y_pred_final.shape} \n{y_pred_final}")
    compute_metrics(args, y_true_final, y_pred_final, filename_prefix="combined_evaluation")

    # ----------Histograms---------- #
    histograms(args, y_true_final, filename_suffix="combined_evaluation_true_values")
    histograms(args, y_pred_final, filename_suffix="combined_evaluation_predicted_values")

    # ----------Conformal prediction---------- #
    if args.method == "scp":
        if params["num_classes"] == 2:
            q_hat = np.loadtxt(
                f"{args.output_path}/conformal_prediction_twostep/saved_models/scp/conformal_quantiles/"
                f"{args.process_rate}_nn.txt"
            )  # TODO: verify that this is the correct path
            lower, upper = prediction_intervals_scp(y_pred_pos, q_hat)
            lower_rounded, upper_rounded = prediction_intervals_scp(y_pred_pos, q_hat, rounded=True)
        else:
            pass  # not needed because SCP is only computed for QI_HET

    elif args.method == "cqr":
        if params["num_classes"] == 2:
            X_pos = transform_features(
                args, X_pos, variables, model_task="regression", direction="apply_inverse"
            )
            X_pos = transform_features(
                args, X_pos, variables, model_task="regression", direction="apply", conformal_prediction=True
            )
            lower, upper, lower_rounded, upper_rounded = cqr_prediction(
                args, X_pos, variables
            )
            true_values = y_pos
            predicted_values = y_pred_pos
        else:
            X_pos = transform_features(
                args, X_pos, variables, model_task="regression", process_rate=args.process_rate + "_pos",
                direction="apply_inverse"
            )
            X_neg = transform_features(
                args, X_neg, variables, model_task="regression", process_rate=args.process_rate + "_neg",
                direction="apply_inverse"
            )
            X_pos = transform_features(
                args, X_pos, variables, model_task="regression", process_rate=args.process_rate + "_pos",
                direction="apply", conformal_prediction=True
            )
            X_neg = transform_features(
                args, X_neg, variables, model_task="regression", process_rate=args.process_rate + "_neg",
                direction="apply", conformal_prediction=True
            )
            lower_pos, upper_pos, lower_rounded_pos, upper_rounded_pos = cqr_prediction(
                args, X_pos, variables, process_rate=args.process_rate + "_pos"
            )
            lower_neg, upper_neg, lower_rounded_neg, upper_rounded_neg = cqr_prediction(
                args, X_neg, variables, process_rate=args.process_rate + "_neg"
            )
            lower = np.concatenate((lower_neg, lower_pos), axis=0)
            upper = np.concatenate((upper_neg, upper_pos), axis=0)
            lower_rounded = np.concatenate((lower_rounded_neg, lower_rounded_pos), axis=0)
            upper_rounded = np.concatenate((upper_rounded_neg, upper_rounded_pos), axis=0)
            true_values = np.concatenate((-y_neg, y_pos), axis=0)  # use absolute values for evaluation
            predicted_values = np.concatenate((-y_pred_neg, y_pred_pos), axis=0)

    print("Conformal prediction metrics:")
    PICP, NMPIW = compute_PICP_NMPIW(
        true_values, lower, upper, return_values=True
    )
    print("Metrics (rounded interval bounds):")
    PICP_rounded, NMPIW_rounded = compute_PICP_NMPIW(
        true_values, lower_rounded, upper_rounded, return_values=True
    )
    suffix = args.method if args.method == "scp" else f"cqr_{args.cqr_model}"
    cp_filename = f"{args.results_path}/{args.process_rate}_combined_evaluation_{suffix}.txt"
    open_mode = "a" if os.path.exists(cp_filename) else "w"

    with open(cp_filename, open_mode) as f:  # TODO: different than in original, important for tables!
        f.write(f"Evaluation: {PICP} {NMPIW} {PICP_rounded} {NMPIW_rounded}\n")
    plot_intervals(
        true_values, predicted_values, lower, upper,
        path=(
            f"{args.plot_path}/"
            f"{args.process_rate}_{args.method}_intervals_{suffix}.pdf"
        ),  # TODO: or use plot_path
        process_rate=args.process_rate, method=args.method
    )
    plot_intervals(
        true_values, predicted_values, lower_rounded, upper_rounded,
        path=(
            f"{args.plot_path}/"
            f"{args.process_rate}_{args.method}_intervals_rounded_{suffix}.pdf"
        ),
        process_rate=args.process_rate, method=args.method
    )
    binned_residuals(
        true_values, predicted_values, n_bins=20,
        path=(
            f"{args.plot_path}/"
            f"{args.process_rate}_{args.method}_binned_residuals_masked_{suffix}.pdf"
        ),
        process_rate=args.process_rate, method=args.method
    )
    binned_PICP_NMPIW(
        true_values, lower, upper, lower_rounded, upper_rounded, n_bins=20,
        path=(
            f"{args.plot_path}/"
            f"{args.process_rate}_{args.method}_binned_coverage_rounded_{suffix}.pdf"
        ),
        process_rate=args.process_rate, method=args.method
    )


if __name__ == "__main__":
    main()
