# PEP8
# Standard library imports
import json
import os
from pathlib import Path
import sys
# Related third party imports
import numpy as np
import pandas as pd
import torch
import xarray as xr
# Local application/library specific imports
from PRecover.utils import compute_metrics, get_args, histograms, ml_prediction, preprocessing, set_seed, transform_features
from PRecover.training.plot_training import hexbin_scatter_plot


def main():
    args = get_args()
    set_seed(args.seed)

    print(args.use_old_models)  # TODO: remove later

    config_path = Path(args.config).resolve()
    with open(config_path, "r") as f:
        params = json.load(f)
    params = params[args.process_rate]
    print(f"Process rate: {args.process_rate}, Parameters: {params}")
    if args.integration_mode == "acc":
        variables = params["input_variables"]
        + [f"{var}_prev" for var in params["variables_previous_timestep"]]
        + [args.process_rate]
    else:
        variables = params["input_variables"] + [args.process_rate]
    args.process_rate_name = params["full_name"]

    # ----------Load and preprocess data----------
    filename = f"{args.output_path}/preprocessed_data/evaluation/{args.process_rate}_combined_evaluation.npz"
    if not os.path.exists(f"{args.output_path}/preprocessed_data/evaluation"):
        os.makedirs(f"{args.output_path}/preprocessed_data/evaluation")

    if args.domain == "mosaic":
        date_list = ["20200903"]
    elif args.domain == "icepop":
        date_list = ["20180307"]
    else:
        date_list = ["20230121", "20230223", "20230325", "20230423", "20230522", "20230623", "20230723"]
    if not os.path.exists(filename) and all(
        os.path.exists(f"{args.data_path}/{args.model_task}/{args.process_rate}_{date}_{args.integration_mode}_{args.timestep}.nc")
        for date in date_list
    ):
        data = pd.concat(
            [
                xr.open_dataset(
                    f"{args.data_path}/{args.model_task}/{args.process_rate}_{date}_{args.integration_mode}_{args.timestep}.nc"
                ).to_dataframe().reset_index(drop=True)[variables]
                for date in date_list
            ],
        ).to_numpy()

        if args.process_rate == "d_qnc_sc":
            data[:, -1] = np.abs(data[:, -1])

        print(f"Total number of samples before sampling: {len(data[:, -1])}")
        sampling_indices = np.random.choice(len(data[:, -1]), size=int(args.sample_size), replace=False)
        data = data[sampling_indices]

        _, _, mean, std, min_val, max_val, max_abs_val = preprocessing(
            args,
            variables=variables,
            dataset="training",
            dates=["20220216", "20220415", "20220616", "20220819", "20221018", "20221216"],
            num_samples=1e7,
            model_task="classification"
        )
        data[:, :-1] = transform_features(
            args, mean, std, min_val, max_val, max_abs_val, data[:, :-1], direction="apply"
        )

        if params["num_classes"] == 3:
            labels_class = (np.where(data[:, -1] > params["threshold"], 2,
                                     np.where(data[:, -1] < -params["threshold"], 0,
                                              1))).astype(int)
        elif params["num_classes"] == 2:
            labels_class = (np.where(data[:, -1] > params["threshold"], 1, 0)).astype(int)
        save_data = {
            "features": data[:, :-1],
            "labels": data[:, -1],
            "labels_class": labels_class,
        }
        np.savez(filename, **save_data)
        X = data[:, :-1]
        y = data[:, -1]
        y_class = labels_class

    elif os.path.exists(filename) and all(
        os.path.exists(f"{args.data_path}/{args.model_task}/{args.process_rate}_{date}_{args.integration_mode}_{args.timestep}.nc")
        for date in date_list
    ):
        _, _, mean, std, min_val, max_val, max_abs_val = preprocessing(
            args,
            variables=variables,
            dataset="training",
            dates=["20220216", "20220415", "20220616", "20220819", "20221018", "20221216"],
            num_samples=1e7,
            model_task="classification"
        )
                
        data = np.load(filename)
        X = data["features"]
        y = data["labels"]
        y_class = data["labels_class"]
        data.close()
    else:
        raise FileNotFoundError("Data does not yet exist.")
        sys.exit(1)

    # ----------Classification step----------
    args.num_outputs = params["num_classes"]
    df = pd.DataFrame(X, columns=[f"{var}" for var in variables[:-1]])
    df["true_values"] = y
    df["true_class"] = y_class
    df["predicted_class"] = ml_prediction(args, X, model_task="classification", model_type=params["classifier"])
    print(f"Dataframe after classification: \n{df}")

    if params["num_classes"] == 2:  # 1: np.where(data[:, -1] > threshold; 0: np.where(data[:, -1] < threshold
        df_0 = df[df["predicted_class"] == 0]
        df_pos = df[df["predicted_class"] == 1]
    elif params["num_classes"] == 3:  # 0: np.where(data[:, -1] < -threshold; 2: np.where(data[:, -1] > threshold; 1: values > -threshold and < threshold
        df_neg = df[df["predicted_class"] == 0]
        df_0 = df[df["predicted_class"] == 1]
        df_pos = df[df["predicted_class"] == 2]
    X_pos = df_pos[[f"{var}" for var in variables[:-1]]].to_numpy()
    y_pos = df_pos["true_values"].to_numpy()
    if params["num_classes"] == 3:
        X_neg = df_neg[[f"{var}" for var in variables[:-1]]].to_numpy()
        y_neg = df_neg["true_values"].to_numpy()
    compute_metrics(args, df["true_class"], df["predicted_class"], filename_prefix="classification_evaluation")
    X_pos = transform_features(args, mean, std, min_val, max_val, max_abs_val, X_pos, direction="apply_inverse")
    if params["num_classes"] == 3:
        X_neg = transform_features(args, mean, std, min_val, max_val, max_abs_val, X_neg, direction="apply_inverse")

    # ----------Regression step----------
    args.num_outputs = 1
    eps = 1 if args.process_rate in ["d_qnc_sc", "d_qc_sc"] else 1e-13
    if params["num_classes"] == 2:
        _, _, mean, std, min_val, max_val, max_abs_val = preprocessing(
            args,
            variables=variables,
            dataset="training",
            dates=["20220216", "20220415", "20220616", "20220819", "20221018", "20221216"],
            num_samples=1e7,
            model_task="regression"
        )
        X_pos = transform_features(args, mean, std, min_val, max_val, max_abs_val, X_pos, direction="apply")
        y_pred_pos = ml_prediction(args, X_pos, model_task="regression", model_type=params["regressor"])
        compute_metrics(args, y_pos, y_pred_pos, filename_prefix="regression_evaluation", eps=eps)
        hexbin_scatter_plot(args, y_pos, y_pred_pos)
        y_pred_final = np.concatenate((np.zeros(len(df_0)), y_pred_pos), axis=0)
        y_true_final = np.concatenate((df_0["true_values"].to_numpy(), y_pos), axis=0)
    elif params["num_classes"] == 3:
        _, _, mean, std, min_val, max_val, max_abs_val = preprocessing(
            args,
            variables=variables,
            dataset="training",
            dates=["20220216", "20220415", "20220616", "20220819", "20221018", "20221216"],
            num_samples=1e7,
            model_task="regression",
            process_rate=args.process_rate + "_pos"
        )
        X_pos = transform_features(args, mean, std, min_val, max_val, max_abs_val, X_pos, direction="apply")
        _, _, mean, std, min_val, max_val, max_abs_val = preprocessing(
            args,
            variables=variables,
            dataset="training",
            dates=["20220216", "20220415", "20220616", "20220819", "20221018", "20221216"],
            num_samples=1e7,
            model_task="regression",
            process_rate=args.process_rate + "_neg"
        )
        X_neg = transform_features(args, mean, std, min_val, max_val, max_abs_val, X_neg, direction="apply")
        y_pred_pos = ml_prediction(args, X_pos, model_task="regression", model_type=params["regressor"])
        y_pred_neg = ml_prediction(args, X_neg, model_task="regression", model_type=params["regressor"])
        compute_metrics(args, y_pos, y_pred_pos, filename_prefix="regression_evaluation_pos", eps=eps)
        compute_metrics(args, y_neg, y_pred_neg, filename_prefix="regression_evaluation_neg", eps=eps)
        hexbin_scatter_plot(args, y_pos, y_pred_pos)
        hexbin_scatter_plot(args, y_neg, y_pred_neg)
        y_pred_final = np.concatenate((y_pred_neg, np.zeros(len(df_0)), y_pred_pos), axis=0)
        y_true_final = np.concatenate((y_neg, df_0["true_values"].to_numpy(), y_pos), axis=0)

    print(f"Final true values: {y_true_final.shape} \n{y_true_final}")
    print(f"Final predicted values: {y_pred_final.shape} \n{y_pred_final}")
    compute_metrics(args, y_true_final, y_pred_final, filename_prefix="combined_evaluation")

    # ----------Histograms----------
    histograms(args, y_true_final, filename_suffix="combined_evaluation_true_values")
    histograms(args, y_pred_final, filename_suffix="combined_evaluation_predicted_values")

    # ----------Conformal prediction----------
    # TODO: add conformal prediction here


if __name__ == "__main__":
    main()
