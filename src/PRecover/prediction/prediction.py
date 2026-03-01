# PEP8
# Standard library imports
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import sys
# Related third party imports
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
import xarray as xr
# Local application/library specific importsimport os
from PRecover.utils import get_args, ml_prediction, preprocessing, set_seed, transform_features


def predict(args, time_step, params, variables):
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
    input_data = input_data.drop(columns=["height", "ncells", "clon", "clat"])
    input_data = input_data.to_numpy()

    # ----------Classification step----------
    _, _, mean, std, min_val, max_val, max_abs_val = preprocessing(
        args,
        variables=variables,
        dataset="training",
        dates=["20220216", "20220415", "20220616", "20220819", "20221018", "20221216"],
        num_samples=1e7,
        model_task="classification"
    )
    input_data = transform_features(args, mean, std, min_val, max_val, max_abs_val, input_data, direction="apply")
    print("Preprocessing completed.")

    if not os.path.exists(
        f"{args.output_path}/results/{args.process_rate}_{args.integration_mode}_{args.timestep}_{time_step}_classification_{args.classifier}.parquet"
    ):  # or refresh_results == "True":
        # TODO: currently no option for refresh_results, implement later
        results_classification["predicted_class"] = ml_prediction(
            args, input_data, model_task="classification", model_type=args.classifier
        )
        results_classification.iloc[:, 4:-1] = input_data
        results_classification.to_parquet(
            f"{args.output_path}/results/{args.process_rate}_{args.integration_mode}_{args.timestep}_{time_step}_classification_{args.classifier}.parquet"
        )
    else:
        results_classification = pd.read_parquet(
            f"{args.output_path}/results/{args.process_rate}_{args.integration_mode}_{args.timestep}_{time_step}_classification_{args.classifier}.parquet"
        )

    if params["num_classes"] == 2:
        df_0 = results_classification[results_classification["predicted_class"] == 0].drop(columns=variables).rename(columns={"predicted_class": f"{args.process_rate}_predicted"})
        df_pos = results_classification[results_classification["predicted_class"] == 1].drop(columns="predicted_class")
    elif params["num_classes"] == 3:
        df_neg = results_classification[results_classification["predicted_class"] == 0].drop(columns="predicted_class")
        df_0 = results_classification[results_classification["predicted_class"] == 1].drop(columns=variables)
        df_0[f"{args.process_rate}_predicted"] = np.zeros(len(df_0))
        df_0 = df_0.drop(columns=["predicted_class"])
        df_pos = results_classification[results_classification["predicted_class"] == 2].drop(columns="predicted_class")

    # ----------Regression step----------
    results_regression_pos = df_pos[["height", "ncells", "clon", "clat"]].copy()
    if params["num_classes"] == 3:
        results_regression_neg = df_neg[["height", "ncells", "clon", "clat"]].copy()
    df_pos = df_pos.drop(columns=["height", "ncells", "clon", "clat"])
    df_pos = df_pos.to_numpy()
    if params["num_classes"] == 3:
        df_neg = df_neg.drop(columns=["height", "ncells", "clon", "clat"])
        df_neg = df_neg.to_numpy()
    df_pos = transform_features(args, mean, std, min_val, max_val, max_abs_val, df_pos, direction="apply_inverse")
    if params["num_classes"] == 3:
        df_neg = transform_features(args, mean, std, min_val, max_val, max_abs_val, df_neg, direction="apply_inverse")

    if params["num_classes"] == 2 and not os.path.exists(
        f"{args.output_path}/results/{args.process_rate}_{args.integration_mode}_{args.timestep}_{time_step}_regression_{args.regressor}{suffix}.parquet"
    ):  # or refresh_results == "True"
        _, _, mean, std, min_val, max_val, max_abs_val = preprocessing(
            args,
            variables=variables,
            dataset="training",
            dates=["20220216", "20220415", "20220616", "20220819", "20221018", "20221216"],
            num_samples=1e7,
            model_task="regression"
        )
        df_pos = transform_features(args, mean, std, min_val, max_val, max_abs_val, df_pos, direction="apply")
        results_regression_pos[f"{args.process_rate}_predicted"] = ml_prediction(
            args, df_pos, model_task="regression", model_type=args.regressor
            )
        # if prediction_intervals=="True" # TODO: add option for prediction intervals
        results_regression_pos.to_parquet(
            f"{args.output_path}/results/{args.process_rate}_{args.integration_mode}_{args.timestep}_{time_step}_regression_{args.regressor}{suffix}.parquet"
            )
    elif params["num_classes"] == 3 and (not os.path.exists(f"{args.output_path}/results/{args.process_rate}_pos_{args.integration_mode}_{args.timestep}_{time_step}_regression_{args.regressor}{suffix}.parquet") or not os.path.exists(f"{args.output_path}/results/{args.process_rate}_neg_{args.integration_mode}_{args.timestep}_{time_step}_regression_{args.regressor}{suffix}.parquet")):  # or refresh_results == "True"
        _, _, mean, std, min_val, max_val, max_abs_val = preprocessing(
            args,
            variables=variables,
            dataset="training",
            dates=["20220216", "20220415", "20220616", "20220819", "20221018", "20221216"],
            num_samples=1e7,
            model_task="regression",
            process_rate=args.process_rate + "_pos"
        )
        df_pos = transform_features(args, mean, std, min_val, max_val, max_abs_val, df_pos, direction="apply")
        _, _, mean, std, min_val, max_val, max_abs_val = preprocessing(
            args,
            variables=variables,
            dataset="training",
            dates=["20220216", "20220415", "20220616", "20220819", "20221018", "20221216"],
            num_samples=1e7,
            model_task="regression",
            process_rate=args.process_rate + "_neg"
        )
        df_neg = transform_features(args, mean, std, min_val, max_val, max_abs_val, df_neg, direction="apply")
        results_regression_pos[f"{args.process_rate}_predicted"] = ml_prediction(
            args, df_pos, model_task="regression", model_type=args.regressor
            )
        results_regression_neg[f"{args.process_rate}_predicted"] = ml_prediction(
            args, df_neg, model_task="regression", model_type=args.regressor
            )
        # if prediction_intervals=="True" # TODO: add option for prediction intervals
        results_regression_pos.to_parquet(
            f"{args.output_path}/results/{args.process_rate}_pos_{args.integration_mode}_{args.timestep}_{time_step}_regression_{args.regressor}{suffix}.parquet"
            )
        results_regression_neg.to_parquet(
            f"{args.output_path}/results/{args.process_rate}_neg_{args.integration_mode}_{args.timestep}_{time_step}_regression_{args.regressor}{suffix}.parquet"
            )
    elif params["num_classes"] == 2 and os.path.exists(
        f"{args.output_path}/results/{args.process_rate}_{args.integration_mode}_{args.timestep}_{time_step}_regression_{args.regressor}{suffix}.parquet"
    ):
        results_regression_pos = pd.read_parquet(
            f"{args.output_path}/results/{args.process_rate}_{args.integration_mode}_{args.timestep}_{time_step}_regression_{args.regressor}{suffix}.parquet"
        )
    elif params["num_classes"] == 3 and os.path.exists(
        f"{args.output_path}/results/{args.process_rate}_pos_{args.integration_mode}_{args.timestep}_{time_step}_regression_{args.regressor}{suffix}.parquet"
        ) and os.path.exists(
            f"{args.output_path}/results/{args.process_rate}_neg_{args.integration_mode}_{args.timestep}_{time_step}_regression_{args.regressor}{suffix}.parquet"
            ):
        results_regression_pos = pd.read_parquet(
            f"{args.output_path}/results/{args.process_rate}_pos_{args.integration_mode}_{args.timestep}_{time_step}_regression_{args.regressor}{suffix}.parquet"
            )
        results_regression_neg = pd.read_parquet(
            f"{args.output_path}/results/{args.process_rate}_neg_{args.integration_mode}_{args.timestep}_{time_step}_regression_{args.regressor}{suffix}.parquet"
            )

    if not os.path.exists(
        f"{args.output_path}/results/{args.process_rate}_{args.integration_mode}_{args.timestep}_{time_step}_results{suffix}.parquet"
    ):  # or refresh_results == "True":
        saved_dataset = xr.open_dataset(f"{filename_input_data}_to_save.nc").to_dataframe()
        print(f"Path: {filename_input_data}_to_save.nc")
        print(f"Saved dataset (columns): {saved_dataset.columns}")
        saved_dataset = saved_dataset.drop(columns=variables)
        saved_dataset[f"{args.process_rate}_predicted"] = np.zeros(len(saved_dataset), dtype=np.float32)
        # if prediction_intervals == "True":
        #     results_0[f"{process_rate}_predicted_lower_quantile"] = np.zeros(len(results_0), dtype=np.float32)
        #     results_0[f"{process_rate}_predicted_upper_quantile"] = np.zeros(len(results_0), dtype=np.float32)
        if params["num_classes"] == 2:
            results = pd.concat([saved_dataset, df_0, results_regression_pos], ignore_index=False).sort_index()
            del saved_dataset, df_0, results_regression_pos
        else:
            results = pd.concat(
                [saved_dataset, df_0, results_regression_pos, results_regression_neg],
                ignore_index=False
            ).sort_index()
            del saved_dataset, df_0, results_regression_pos, results_regression_neg
        results.to_parquet(
            f"{args.output_path}/results/{args.process_rate}_{args.integration_mode}_{args.timestep}_{time_step}_results{suffix}.parquet"
        )
        del results


def main():
    args = get_args()
    set_seed(args.seed)

    config_path = Path(args.config).resolve()
    with open(config_path, "r") as f:
        params = json.load(f)
    params = params[args.process_rate]
    print(f"Process rate: {args.process_rate}, Parameters: {params}")
    if args.integration_mode == "acc":
        variables = params["input_variables"] + [f"{var}_prev" for var in params["variables_previous_timestep"]] + [args.process_rate]
    else:
        variables = params["input_variables"] + [args.process_rate]

    args.classifier = params["classifier"]
    args.regressor = params["regressor"]
    print(f"Using classifier {args.classifier} and regressor: {args.regressor}.")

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
    if args.integration_mode == "acc":
        list_of_times = list_of_times[1:]

    Parallel(n_jobs=15)(
        delayed(predict)(args, time_step, params, variables)
        for time_step in list_of_times
    )


if __name__ == "__main__":
    main()
