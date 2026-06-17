# --------------------------------------------PRecover: prediction.py------------------------------------------- #
# Author: Miriam Simm                                                                                            #
# Email: miriam.simm@kit.edu                                                                                     #
# Description: Runs the two-step (classification → regression) prediction pipeline on pre-processed ICON output. #
# Reads preprocessed _to_process.nc and _to_save.nc files and writes result parquet.                             #
# Run after load_data_prediction.py and from run_prediction.sh                                                   #
# -------------------------------------------------------------------------------------------------------------- #

import argparse
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import sys
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
import xarray as xr
from PRecover.utils import ml_prediction, set_seed, transform_features, cqr_prediction
from ConformalMPR.utils import prediction_intervals_scp


def predict(args, time_step, params, variables):
    """ Run the two-step (classification → regression) prediction pipeline for one time step.

    Writes three parquet files to args.output_path/results/:
    - {process_rate}_{integration_mode}_{timestep}_{time_step}_classification_{classifier}.parquet
    - {process_rate}_{integration_mode}_{timestep}_{time_step}_regression_{regressor}.parquet
    - {process_rate}_{integration_mode}_{timestep}_{time_step}_results.parquet

    Parameters
    ----------
    args: command line arguments
    time_step: time step for which to run the prediction (format: YYYYMMDD_HHMMSS, str)
    params: parameters from config file for the current process rate (dict)
    variables: list of input variables for the current process rate (list of str)

    """

    if args.prediction_intervals == "True":
        suffix = "_cqr"
    else:
        suffix = ""

    filename_input_data = f"{args.data_path}/{args.process_rate}_{args.integration_mode}_{args.timestep}_{time_step}"
    input_data = xr.open_dataset(f"{filename_input_data}_to_process.nc").to_dataframe()
    if input_data.empty:
        print(f"Input data is empty, no data found for {filename_input_data}_to_process.nc")
        sys.exit(0)

    results_classification = input_data.copy()
    coord_columns = ["height", "ncells", "clon", "clat"]
    X = input_data.drop(columns=coord_columns).to_numpy()

    # ---------------Classification step--------------- #
    X = transform_features(args, X, variables, model_task="classification", direction="apply")

    args.num_outputs = params["num_classes"]
    filename_classification = (
        f"{args.prediction_path}/{args.process_rate}_{args.integration_mode}_{args.timestep}_{time_step}"
        f"_classification_{args.classifier}.parquet"
    )
    if not os.path.exists(filename_classification) or args.refresh_results == "True":
        results_classification["predicted_class"] = ml_prediction(
            args, X, model_task="classification", model_type=args.classifier
        )
        results_classification.iloc[:, len(coord_columns):-1] = X
        results_classification.to_parquet(filename_classification)
    else:
        results_classification = pd.read_parquet(filename_classification)

    if params["num_classes"] == 2:
        df_0 = (
            results_classification[results_classification["predicted_class"] == 0]
            .drop(columns=variables)
            .rename(columns={"predicted_class": f"{args.process_rate}_predicted"})
        )
        df_pos = results_classification[
            results_classification["predicted_class"] == 1
        ].drop(columns="predicted_class")
        print(f"Classification results for {time_step}: \n{results_classification['predicted_class'].value_counts()}")
        print(f"Number of positive samples for regression: {len(df_pos)}")
        print(f"Number of negative samples for regression: {len(df_0)}")
    elif params["num_classes"] == 3:
        df_neg = results_classification[
            results_classification["predicted_class"] == 0
        ].drop(columns="predicted_class")
        df_0 = results_classification[
            results_classification["predicted_class"] == 1
        ].drop(columns=variables)
        df_0[f"{args.process_rate}_predicted"] = np.zeros(len(df_0))
        df_0 = df_0.drop(columns=["predicted_class"])
        df_pos = results_classification[
            results_classification["predicted_class"] == 2
        ].drop(columns="predicted_class")

    # ---------------Regression step--------------- #
    results_regression_pos = df_pos[coord_columns].copy()
    if params["num_classes"] == 3:
        results_regression_neg = df_neg[coord_columns].copy()

    if len(df_pos) == 0:
        print(f"No positive samples for regression for {time_step}, skipping regression step.")
        df_pos = df_0.copy()
        df_pos[f"{args.process_rate}_predicted"] = np.zeros(len(df_pos))
    if params["num_classes"] == 3 and len(df_neg) == 0:
        print(f"No negative samples for regression for {time_step}, skipping regression step.")
        df_neg = df_0.copy()
        df_neg[f"{args.process_rate}_predicted"] = np.zeros(len(df_neg))
        
    if not (len(df_pos) == 0 and params["num_classes"] == 2) and not (len(df_pos) == 0 and len(df_neg) == 0 and params["num_classes"] == 3): # Only run regression step if there are samples to predict for (otherwise, just keep the zero predictions from the classification step)
        # Invert classification normalisation before applying regression normalisation
        df_pos = df_pos.drop(columns=coord_columns).to_numpy()
        df_pos = transform_features(
            args, df_pos, variables, model_task="classification", direction="apply_inverse"
        )
        if params["num_classes"] == 3:
            df_neg = df_neg.drop(columns=coord_columns).to_numpy()
            df_neg = transform_features(
                args, df_neg, variables, model_task="classification", direction="apply_inverse"
            )

        args.num_outputs = 1
        if params["num_classes"] == 2:
            filename_regression = (
                f"{args.prediction_path}/{args.process_rate}_{args.integration_mode}_{args.timestep}_{time_step}"
                f"_regression_{args.regressor}{suffix}.parquet"
            )
            if not os.path.exists(filename_regression) or args.refresh_results == "True":
                df_pos = transform_features(
                    args, df_pos, variables, model_task="regression", direction="apply"
                )

                results_regression_pos[f"{args.process_rate}_predicted"] = ml_prediction(
                    args, df_pos, model_task="regression", model_type=args.regressor
                )
                if args.prediction_intervals == "True":
                    if args.process_rate == "d_qi_homhet":  # scp
                        q_hat = np.loadtxt(
                            f"{args.training_path}/conformal_prediction/saved_models/scp/conformal_quantiles/"
                            f"{args.process_rate}_nn.txt"
                        )
                        lower, upper = prediction_intervals_scp(
                            results_regression_pos[f"{args.process_rate}_predicted"], q_hat
                        )
                        lower_rounded, upper_rounded = prediction_intervals_scp(
                            results_regression_pos[f"{args.process_rate}_predicted"], q_hat, rounded=True
                        )
                    else:  # cqr
                        df_pos = transform_features(
                            args, df_pos, variables, model_task="regression", direction="apply_inverse"
                        )
                        df_pos = transform_features(
                            args, df_pos, variables, model_task="regression", direction="apply", conformal_prediction=True
                        )
                        lower, upper, lower_rounded, upper_rounded = cqr_prediction(
                            args, df_pos, variables
                        )
                    results_regression_pos[f"{args.process_rate}_predicted_lower_calibrated"] = lower
                    results_regression_pos[f"{args.process_rate}_predicted_upper_calibrated"] = upper
                    results_regression_pos[f"{args.process_rate}_predicted_lower_rounded"] = lower_rounded
                    results_regression_pos[f"{args.process_rate}_predicted_upper_rounded"] = upper_rounded
                results_regression_pos.to_parquet(filename_regression)
            else:
                results_regression_pos = pd.read_parquet(filename_regression)

        elif params["num_classes"] == 3:
            filename_regression_pos = (
                f"{args.prediction_path}/{args.process_rate}_pos_{args.integration_mode}_{args.timestep}_{time_step}"
                f"_regression_{args.regressor}{suffix}.parquet"
            )
            filename_regression_neg = (
                f"{args.prediction_path}/{args.process_rate}_neg_{args.integration_mode}_{args.timestep}_{time_step}"
                f"_regression_{args.regressor}{suffix}.parquet"
            )
            if (
                not os.path.exists(filename_regression_pos)
                or not os.path.exists(filename_regression_neg)
                or args.refresh_results == "True"
            ):
                df_pos = transform_features(
                    args, df_pos, variables, model_task="regression",
                    process_rate=args.process_rate + "_pos",
                    direction="apply",
                )
                df_neg = transform_features(
                    args, df_neg, variables, model_task="regression",
                    process_rate=args.process_rate + "_neg",
                    direction="apply",
                )
                results_regression_pos[f"{args.process_rate}_predicted"] = ml_prediction(
                    args, df_pos, model_task="regression", model_type=args.regressor,
                    process_rate=args.process_rate + "_pos"
                )
                results_regression_neg[f"{args.process_rate}_predicted"] = ml_prediction(
                    args, df_neg, model_task="regression", model_type=args.regressor,
                    process_rate=args.process_rate + "_neg"
                )
                if args.prediction_intervals == "True":
                    df_pos = transform_features(
                        args, df_pos, variables, model_task="regression",
                        process_rate=args.process_rate + "_pos", direction="apply_inverse"
                    )
                    df_neg = transform_features(
                        args, df_neg, variables, model_task="regression",
                        process_rate=args.process_rate + "_neg", direction="apply_inverse"
                    )
                    df_pos = transform_features(
                        args, df_pos, variables, model_task="regression",
                        process_rate=args.process_rate + "_pos", direction="apply",
                        conformal_prediction=True
                    )
                    df_neg = transform_features(
                        args, df_neg, variables, model_task="regression",
                        process_rate=args.process_rate + "_neg", direction="apply",
                        conformal_prediction=True
                    )
                    lower_pos, upper_pos, lower_rounded_pos, upper_rounded_pos = cqr_prediction(
                        args, df_pos, variables, process_rate=args.process_rate + "_pos"
                    )
                    lower_neg, upper_neg, lower_rounded_neg, upper_rounded_neg = cqr_prediction(
                        args, df_neg, variables, process_rate=args.process_rate + "_neg"
                    )
                    results_regression_pos[f"{args.process_rate}_predicted_lower_calibrated"] = lower_pos
                    results_regression_pos[f"{args.process_rate}_predicted_upper_calibrated"] = upper_pos
                    results_regression_pos[f"{args.process_rate}_predicted_lower_rounded"] = lower_rounded_pos
                    results_regression_pos[f"{args.process_rate}_predicted_upper_rounded"] = upper_rounded_pos
                    results_regression_neg[f"{args.process_rate}_predicted_lower_calibrated"] = lower_neg
                    results_regression_neg[f"{args.process_rate}_predicted_upper_calibrated"] = upper_neg
                    results_regression_neg[f"{args.process_rate}_predicted_lower_rounded"] = lower_rounded_neg
                    results_regression_neg[f"{args.process_rate}_predicted_upper_rounded"] = upper_rounded_neg
                results_regression_pos.to_parquet(filename_regression_pos)
                results_regression_neg.to_parquet(filename_regression_neg)
            else:
                results_regression_pos = pd.read_parquet(filename_regression_pos)
                results_regression_neg = pd.read_parquet(filename_regression_neg)

    # ---------- Merge and write final result ---------- #
    filename_results = (
        f"{args.prediction_path}/{args.process_rate}_{args.integration_mode}_{args.timestep}"
        f"_{time_step}_results{suffix}.parquet"
    )
    if not os.path.exists(filename_results) or args.refresh_results == "True":
        saved_dataset = xr.open_dataset(
            f"{filename_input_data}_to_save.nc"
        ).to_dataframe()
        saved_dataset = saved_dataset.drop(columns=variables)
        saved_dataset[f"{args.process_rate}_predicted"] = np.zeros(
            len(saved_dataset), dtype=np.float32
        )
        if args.prediction_intervals == "True":
            df_0[f"{args.process_rate}_predicted_lower_calibrated"] = np.zeros(len(df_0), dtype=np.float32)
            df_0[f"{args.process_rate}_predicted_upper_calibrated"] = np.zeros(len(df_0), dtype=np.float32)
            df_0[f"{args.process_rate}_predicted_lower_rounded"] = np.zeros(len(df_0), dtype=np.float32)
            df_0[f"{args.process_rate}_predicted_upper_rounded"] = np.zeros(len(df_0), dtype=np.float32)

        if params["num_classes"] == 2:
            results = pd.concat(
                [saved_dataset, df_0, results_regression_pos], ignore_index=False
            ).sort_index()
            del saved_dataset, df_0, results_regression_pos
        else:
            results = pd.concat(
                [saved_dataset, df_0, results_regression_pos, results_regression_neg],
                ignore_index=False
            ).sort_index()
            del saved_dataset, df_0, results_regression_pos, results_regression_neg
        results.to_parquet(filename_results)
        del results
        print(f"Prediction results for {time_step} saved to {filename_results}.")
    else:
        print(f"Prediction results for {time_step} already exist at {filename_results}.")


def main():
    """ Run the two-step prediction pipeline for all time steps of one date.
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
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--date", type=str)
    parser.add_argument("--domain", type=str, default="icond2")
    parser.add_argument("--process_rate", type=str)
    parser.add_argument("--prediction_intervals", type=str)
    parser.add_argument("--config_path", type=str)
    parser.add_argument("--data_path", type=str)
    parser.add_argument("--output_path", type=str)
    parser.add_argument("--prediction_path", type=str)
    parser.add_argument("--training_path", type=str)
    parser.add_argument("--config", type=str)
    # Extra flags
    parser.add_argument("--current_process_rate", type=str)
    parser.add_argument("--n_tasks", type=float)
    parser.add_argument("--classifier", type=str)
    parser.add_argument("--regressor", type=str)
    parser.add_argument("--refresh_results", type=str)
    parser.add_argument("--num_outputs", type=int)
    args = parser.parse_args()
    set_seed(args.seed)

    config_path = Path(args.config).resolve()
    with open(f"{config_path}/config.json", "r") as f:
        params = json.load(f)
    params = params[args.process_rate]
    print(f"Process rate: {args.process_rate}, parameters: {params}")

    # Variables: features only (no target), used for normalisation
    if args.integration_mode == "acc":
        variables = (
            params["input_variables"]
            + [f"{var}_prev" for var in params["variables_previous_timestep"]]
        )
    else:
        variables = params["input_variables"]

    # Classifier and regressor type come from config file and are stored in args for compatibility
    args.classifier = params["classifier"]
    args.regressor = params["regressor"]
    print(f"Classifier {args.classifier}, regressor: {args.regressor}.")
    args.current_process_rate = args.process_rate
    args.cqr_model = "nn"

    # Build list of YYYYMMDD_HHMMSS time steps for the requested date
    time_interval = {
        "1min": 60, "5min": 300, "10min": 600, "30min": 1800, "60min": 3600
    }[args.timestep]

    duration = 12 * 3600 if args.domain == "mosaic" else 24 * 3600
    start = datetime.strptime(args.date + ("040000" if args.domain == "mosaic" else "000000"), "%Y%m%d%H%M%S")
    list_of_times = [
        (
            start + timedelta(seconds=t)
        ).strftime("%Y%m%d_%H%M%S")
        for t in range(0, duration, time_interval)
    ]
    # Drop first time step for accumulated mode (no previous-timestep reference)
    if args.integration_mode == "acc":
        list_of_times = list_of_times[1:]

    n_jobs = args.n_tasks if args.n_tasks is not None else 1
    Parallel(n_jobs=n_jobs)(
        delayed(predict)(args, time_step, params, variables)
        for time_step in list_of_times
    )


if __name__ == "__main__":
    main()
