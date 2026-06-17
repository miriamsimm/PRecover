# ------------------------------ConformalMPR: utils.py------------------------------- #
# Author: Miriam Simm                                                                 #
# Email: miriam.simm@kit.edu                                                          #
# Description: Utility functions for data preprocessing, evaluation, and calibration. #
# ----------------------------------------------------------------------------------- #

import argparse
import json
import os
from pathlib import Path
import random
import sys
import yaml
import numpy as np
import pandas as pd
from sklearn.metrics import (
    r2_score, mean_squared_error, mean_absolute_error,
    mean_absolute_percentage_error, root_mean_squared_error
)
import torch
import xarray as xr
from PRecover.models import RF, XGB, NN


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str)
    parser.add_argument("--process_rate", type=str)
    parser.add_argument("--input_data_regression", type=str)
    parser.add_argument("--input_data_classification", type=str)
    parser.add_argument("--output_path", type=str)
    parser.add_argument("--model_path", type=str)
    parser.add_argument("--config")
    parser.add_argument("--timestep", type=str)
    parser.add_argument("--integration_mode", type=str)
    parser.add_argument("--transform", type=str)
    parser.add_argument("--scaling_method", type=str)
    parser.add_argument("--loss_function", type=str)
    parser.add_argument("--sample_size", type=float)
    parser.add_argument("--dataset_split", type=float)
    parser.add_argument("--method", type=str)
    parser.add_argument("--date", type=str)
    parser.add_argument("--process_rates", type=str)
    parser.add_argument("--plotting_only", type=str)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    return args


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def preprocessing(
    args, variables, dataset, dates=None, num_samples=None,
    mean=None, std=None, min_val=None, max_val=None, max_abs=None, prediction=False
):
    """ Preprocess and load ICON data.

    Parameters
    ----------
    args: command line arguments
    variables: list of variable names (features and target; str)
    dataset: "training", "validation", or "test" (str)
    dates: list of dates for the respective dataset (str)
    num_samples: number of samples to be drawn from the dataset (int)
    mean, std, min_val, max_val, max_abs: normalization parameters (if None, they will be computed from the data)

    Returns
    ----------
    features: input features (numpy array)
    labels: target labels (numpy array)
    mean, std, min_val, max_val, max_abs: normalization parameters
    tot_num: total number of samples in the dataset (int)

    """

    if prediction and args.model_task != "prediction":
        base_path = Path(args.output_path).parents[0]
        input_data_regression = f"{base_path}/{args.integration_mode}_{args.timestep}/datasets/regression"
        input_data_classification = f"{base_path}/{args.integration_mode}_{args.timestep}/datasets/classification"
        file_path = f"{args.output_path}/conformal_prediction/preprocessed_data"
        filename = f"{file_path}/{args.process_rate}_{args.integration_mode}_{args.timestep}_{dataset}.npz"
    elif prediction and args.model_task == "prediction":
        base_path = Path(args.output_path).parents[1]
        input_data_regression = f"{base_path}/{args.integration_mode}_{args.timestep}/datasets/regression"
        input_data_classification = f"{base_path}/{args.integration_mode}_{args.timestep}/datasets/classification"
        file_path = f"{base_path}/{args.integration_mode}_{args.timestep}/conformal_prediction/preprocessed_data"
        filename = f"{file_path}/{args.process_rate}_{args.integration_mode}_{args.timestep}_{dataset}.npz"
    else:
        file_path = f"{args.output_path}/preprocessed_data"
        os.makedirs(file_path, exist_ok=True)
        filename = f"{file_path}/{args.process_rate}_{args.integration_mode}_{args.timestep}_{dataset}.npz"
        input_data_regression = args.input_data_regression
        input_data_classification = args.input_data_classification

    if not os.path.exists(filename) and all(
        os.path.exists(f"{input_data_regression}/{args.process_rate}_{date}_{args.integration_mode}_{args.timestep}.nc")
        for date in dates
    ):
        data = pd.concat(
            [
                xr.open_dataset(
                    f"{input_data_regression}/{args.process_rate}_{date}_{args.integration_mode}_{args.timestep}.nc",
                    engine="netcdf4"
                )
                .to_dataframe()
                .reset_index(drop=True)[variables]
                for date in dates
            ]
        ).to_numpy()

        if args.process_rate in [
            "d_qnc_sc", "d_qnr_sc_neg", "d_qi_dep_neg", "d_qs_dep_neg", "d_qg_dep_neg", "d_qh_dep_neg"
        ]:
            data[:, -1] = np.abs(data[:, -1])

        tot_num = args.sample_size / 0.8
        if dataset == "training":
            num_samples = int(args.sample_size)
        if num_samples is not None:
            print(f"Total number of samples available: {len(data[:, -1])}. Sampling {num_samples} samples...")
            try:
                sampling_indices = np.random.choice(len(data[:, -1]), size=int(num_samples), replace=False)
                data = data[sampling_indices]
            except ValueError:
                print(
                    f"Not enough samples available to sample {num_samples} samples."
                    f" Sampling all available samples: {len(data[:, -1])}."
                )

        # -----Calibration data----- #
        if dataset == "training":
            num_samples_calibration = 1.25e6
            if not os.path.exists(filename) and all(
                os.path.exists(f"{input_data_classification}/{args.current_process_rate}_{date}_{args.integration_mode}_{args.timestep}.nc")
                for date in dates
            ):
                data_calibration = pd.concat(
                    [
                        xr.open_dataset(
                            f"{input_data_classification}/{args.current_process_rate}_{date}_{args.integration_mode}_{args.timestep}.nc",
                            engine="netcdf4"
                        )
                        .to_dataframe()
                        .reset_index(drop=True)[variables]
                        for date in dates
                    ]
                    ).to_numpy()

                _, _, mean_cal, std_cal, min_cal, max_cal, max_abs_cal, _ = preprocessing_classification(
                    args,
                    variables=variables,
                    dataset="training",
                    dates=dates,
                )
                data_calibration[:, :-1] = transform_features(
                    args, data_calibration[:, :-1],
                    mean=mean_cal, std=std_cal, min_val=min_cal, max_val=max_cal, max_abs=max_abs_cal
                )

                if args.process_rate in [
                    "d_qnc_sc", "d_qnr_sc_neg", "d_qi_dep_neg", "d_qs_dep_neg", "d_qg_dep_neg", "d_qh_dep_neg"
                ]:
                    data_calibration[:, -1] = np.abs(data_calibration[:, -1])
                print(f"Total number of calibration samples available: {len(data_calibration[:, -1])}. Sampling {int(10*num_samples_calibration)} samples...")
                try:
                    sampling_indices = np.random.choice(
                        len(data_calibration[:, -1]), size=int(10*num_samples_calibration), replace=False
                    )
                    data_calibration = data_calibration[sampling_indices]
                except ValueError:
                    print(f"Not enough samples available to sample {num_samples} calibration samples. Sampling all available samples: {len(data_calibration[:, -1])}.")

                # Predict with classification model
                config_path = Path(args.config).resolve()
                with open(f"{config_path}/config.json", "r") as f:
                    params = json.load(f)
                classifier = params[args.current_process_rate]["classifier"]
                predicted_values = ml_prediction(
                    args, data_calibration[:, :-1], model_task="classification", model_type=classifier
                )
                data_calibration = pd.DataFrame(
                    data_calibration, columns=[f"{var}" for var in variables[:-1]] + ["target"]
                )
                data_calibration["predicted_target"] = predicted_values
                print(data_calibration.head())

                if args.process_rate in [
                    "d_qnr_sc_neg", "d_qi_dep_neg", "d_qs_dep_neg", "d_qg_dep_neg", "d_qh_dep_neg"
                ]:
                    data_calibration = data_calibration[data_calibration["predicted_target"] == 0]
                elif args.process_rate in [
                    "d_qnr_sc_pos", "d_qi_dep_pos", "d_qs_dep_pos", "d_qg_dep_pos", "d_qh_dep_pos"
                ]:
                    data_calibration = data_calibration[data_calibration["predicted_target"] == 2]
                else:
                    data_calibration = data_calibration[data_calibration["predicted_target"] == 1]
                data_calibration = data_calibration.drop(columns=["predicted_target"]).to_numpy()
                try:
                    sampling_indices = np.random.choice(
                        len(data_calibration[:, -1]), size=int(num_samples_calibration), replace=False
                    )
                    data_calibration = data_calibration[sampling_indices]
                except ValueError:
                    print(f"Not enough samples available to sample {num_samples_calibration} calibration samples. Sampling all available samples: {len(data_calibration[:, -1])}.")
                data_calibration[:, :-1] = transform_features(
                    args, data_calibration[:, :-1], direction="apply_inverse",
                    mean=mean_cal, std=std_cal, min_val=min_cal, max_val=max_cal, max_abs=max_abs_cal
                )
        if mean is None or std is None or min_val is None or max_val is None or max_abs is None:
            mean = np.mean(data[:, :-1], axis=0)
            std = np.std(data[:, :-1], axis=0)
            min_val = np.min(data[:, :-1], axis=0)
            max_val = np.max(data[:, :-1], axis=0)
            max_abs = np.abs(np.max(data[:, :-1], axis=0))
        data[:, :-1] = transform_features(
            args, data[:, :-1], direction="apply",
            mean=mean, std=std, min_val=min_val, max_val=max_val, max_abs=max_abs
        )
        if args.transform == "log":
            data[:, -1] = np.log(data[:, -1])

        if dataset == "training":
            data_calibration[:, :-1] = transform_features(
                args, data_calibration[:, :-1], direction="apply",
                mean=mean, std=std, min_val=min_val, max_val=max_val, max_abs=max_abs
            )
            data_calibration[:, -1] = np.log(data_calibration[:, -1])
            save_calibration_data = {
                "features": data_calibration[:, :-1],
                "labels": data_calibration[:, -1],
            }
            np.savez(f"{filename.replace('_training.npz', '_calibration.npz')}", **save_calibration_data)

        save_data = {
            "features": data[:, :-1],
            "labels": data[:, -1],
        }
        for key, value in [
                ("mean", mean),
                ("std", std),
                ("min_val", min_val),
                ("max_val", max_val),
                ("max_abs", max_abs),
        ]:
            if value is not None:
                save_data[key] = value
        np.savez(filename, **save_data)
        features = data[:, :-1]
        labels = data[:, -1]
    elif os.path.exists(filename) and all(
        os.path.exists(
            f"{input_data_regression}/{args.process_rate}_{date}_{args.integration_mode}_{args.timestep}.nc"
            ) for date in dates
    ):
        data = np.load(filename)
        features = data["features"]
        labels = data["labels"]
        mean = data["mean"] if "mean" in data.files else None
        std = data["std"] if "std" in data.files else None
        min_val = data["min_val"] if "min_val" in data.files else None
        max_val = data["max_val"] if "max_val" in data.files else None
        max_abs = data["max_abs"] if "max_abs" in data.files else None
        data.close()
        tot_num = len(labels) / 0.8
    else:
        raise FileNotFoundError("Data files not found.")
    return features, labels, mean, std, min_val, max_val, max_abs, tot_num


def compute_scores(y, y_pred):
    """ Compute R² score and RMSE.

    Parameters
    ----------
    y: true target values (numpy array)
    y_pred: predicted target values (numpy array)

    Returns
    ----------
    r2: R² score
    rmse: Root mean squared error

    """

    r2 = r2_score(y, y_pred)
    rmse = root_mean_squared_error(y, y_pred)
    print(f"R²: {r2:.3f}")
    print(f"RMSE: {rmse:.6f}")
    return r2, rmse


def compute_training_scores(y, y_pred):
    """ Compute scores for regression training.

    Parameters
    ----------
    y: true target values (numpy array)
    y_pred: predicted target values (numpy array)

    """
    mse = mean_squared_error(y, y_pred)
    rmse = root_mean_squared_error(y, y_pred)
    mae = mean_absolute_error(y, y_pred)
    mape = mean_absolute_percentage_error(y, y_pred)
    r2 = r2_score(y, y_pred)
    print(f" MSE {mse:.3e} \n RMSE {rmse:.3e} \n MAE {mae:.3e} \n MAPE {mape:.3e} \n R² {r2:.5f} \n")


def compute_median_scores(y, lower, upper):
    """ Compute the R² score for CQR predictions with the median of the prediction intervals.

    Parameters
    ----------
    y: true target values (numpy array)
    lower: lower bounds of prediction intervals (numpy array)
    upper: upper bounds of prediction intervals (numpy array)

    """

    median = np.median(np.array([lower, upper]), axis=0)
    median_r2 = r2_score(y, median)
    median_rmse = root_mean_squared_error(y, median)
    print(f"R² of prediction intervals (median): {median_r2:.3f}")
    print(f"RMSE of prediction intervals (median): {median_rmse:.15f}")


def compute_PICP_NMPIW(y, lower, upper, train=False, return_values=False):
    """ Compute the PICP and NMPIW.

    Parameters
    ----------
    y: true target values (numpy array)
    lower: lower bounds of prediction intervals (numpy array)
    upper: upper bounds of prediction intervals (numpy array)

    Returns
    ----------
    PICP: average prediction interval coverage probability
    MPIW: mean prediction interval width

    """

    PICP = np.sum((y >= lower) & (y <= upper)) / len(y) * 100
    MPIW = np.mean(abs(upper - lower))
    NMPIW = np.mean(abs(upper - lower)) / (np.max(y) - np.min(y))
    if not train:
        print(f"Coverage (PICP): {PICP:.3f}%")
        print(f"Normalized mean prediction interval width (NMPIW): {NMPIW:.15f}")
        if return_values:
            return PICP, NMPIW
    else:
        return PICP, MPIW


def calibrate_cqr(lower, upper, y, alpha=0.1):
    """ Compute calibration for CQR.

    Parameters
    ----------
    lower: lower bounds of prediction intervals (numpy array)
    upper: upper bounds of prediction intervals (numpy array)
    y: true target values (numpy array)
    alpha: miscoverage level (float)

    Returns
    ----------
    q_hat: calibration quantile (float)

    """

    conf_score = np.maximum(
        y - upper,
        lower - y
    )
    return np.nanquantile(conf_score, np.ceil((len(conf_score)+1)*(1-alpha))/len(conf_score), method="higher")


def calibrate_scp(y_true, y_pred, alpha=0.1):
    """ Compute calibration for SCP.

    Parameters
    ----------
    y_true: true target values (numpy array)
    y_pred: predicted target values (numpy array)
    alpha: miscoverage level (float)

    Returns
    ----------
    q_hat: calibration quantile (float)

    """

    conf_score = np.abs(y_true - y_pred)
    return np.nanquantile(conf_score, np.ceil((len(conf_score)+1)*(1-alpha))/len(conf_score), method="higher")


def prediction_intervals_scp(preds, q_hat, rounded=False):
    """ Compute calibrated prediction intervals for SCP.

    Parameters
    ----------
    preds: predicted target values (numpy array)
    q_hat: calibration quantile (float)
    rounded: flag for rounding to order-of-magnitude bounds (bool)

    Returns
    ----------
    lower: calibrated lower bounds of prediction intervals (numpy array)
    upper: calibrated upper bounds of prediction intervals (numpy array)

    """

    lower = np.zeros(len(preds))
    for i in range(len(preds)):
        if preds[i] - q_hat < 0:
            lower[i] = 0.0
        else:
            lower[i] = preds[i] - q_hat
    upper = preds + q_hat
    if rounded:
        lp = np.log10(lower)
        up = np.log10(upper)
        lower = 10**np.floor(lp)
        upper = 10**np.ceil(up)
    return lower, upper


def prediction_intervals_cqr(predicted_lower_quantile, predicted_upper_quantile, q_hat, rounded=False):
    """ Compute calibrated prediction intervals.

    Parameters
    ----------
    predicted_lower_quantile: predicted lower quantiles (numpy array)
    predicted_upper_quantile: predicted upper quantiles (numpy array)
    q_hat: calibration quantile (float)
    rounded: flag for rounding to order-of-magnitude bounds (bool)

    Returns
    ----------
    lower: calibrated lower bounds of prediction intervals (numpy array)
    upper: calibrated upper bounds of prediction intervals (numpy array)

    """

    if min(predicted_lower_quantile) - q_hat < 0:
        lower = np.zeros(len(predicted_lower_quantile))
        for i in range(len(predicted_lower_quantile)):
            if predicted_lower_quantile[i] - q_hat < 0:
                lower[i] = 0.0
            else:
                lower[i] = predicted_lower_quantile[i] - q_hat
    else:
        lower = predicted_lower_quantile - q_hat
    if min(predicted_upper_quantile) + q_hat < 0:  # in case of negative q_hat
        upper = np.zeros(len(predicted_upper_quantile))
        for i in range(len(predicted_upper_quantile)):
            if predicted_upper_quantile[i] + q_hat < 0:
                upper[i] = 0.0
            else:
                upper[i] = predicted_upper_quantile[i] + q_hat
    else:
        upper = predicted_upper_quantile + q_hat
    if rounded:
        lp = np.log10(lower)
        up = np.log10(upper)
        lower = 10**np.floor(lp)
        upper = 10**np.ceil(up)
    return lower, upper


# ---------------Imported/copied from PRecover.utils--------------- #
def preprocessing_classification(
    args, variables, dataset, dates=None, num_samples=None,
    mean=None, std=None, min_val=None, max_val=None, max_abs=None,
    model_task=None, process_rate=None
):
    """ Preprocess and load ICON data.

    Parameters
    ----------
    args: command line arguments
    variables: list of variable names (features and target; str)
    dataset: "training", "validation", or "test" (str)
    dates: list of dates for the respective dataset (str)
    num_samples: number of samples to be drawn from the dataset (int)
    mean, std, min_val, max_val, max_abs: normalization parameters
        (if None, they will be computed from the data)

    Returns
    ----------
    features: input features (numpy array)
    labels: target labels (numpy array)
    mean, std, min_val, max_val, max_abs: normalization parameters
    tot_num: total number of samples in the dataset (int)

    """

    process_rate = args.process_rate if process_rate is None else process_rate

    file_path = (
        f"{args.output_path}/{args.integration_mode}_{args.timestep}/preprocessed_data/classification"
    )
    data_path = f"{args.output_path}/{args.integration_mode}_{args.timestep}/datasets/classification"

    os.makedirs(file_path, exist_ok=True)
    filename = (
        f"{file_path}/{process_rate}_{args.integration_mode}_{args.timestep}_{dataset}.npz"
    )

    if not os.path.exists(filename) and all(
        os.path.exists(f"{data_path}/{process_rate}_{date}_{args.integration_mode}_{args.timestep}.nc")
        for date in dates
    ):
        print("Preprocessed classification data not found.")

    elif os.path.exists(filename) and all(
        os.path.exists(
            f"{data_path}/{process_rate}_{date}_{args.integration_mode}_{args.timestep}.nc"
        ) for date in dates
    ):
        data = np.load(filename)
        features = data["features"]
        labels = data["labels"]
        labels_class = data["labels_class"] if "labels_class" in data.files else None
        mean = data["mean"] if "mean" in data.files else None
        std = data["std"] if "std" in data.files else None
        min_val = data["min_val"] if "min_val" in data.files else None
        max_val = data["max_val"] if "max_val" in data.files else None
        max_abs = data["max_abs"] if "max_abs" in data.files else None
        tot_num = int(args.sample_size / 0.8)
        data.close()
    else:
        raise FileNotFoundError("Data files not found.")

    labels = labels_class if model_task == "classification" else labels
    return features, labels, mean, std, min_val, max_val, max_abs, tot_num


def transform_features(
    args, X, direction="apply",
    mean=None, std=None, min_val=None, max_val=None, max_abs=None
):
    """ Apply or inverse normalization to features.

    Parameters
    ----------
    args: command line arguments
    X: input features (numpy array)
    variables: list of variable names (features and target; str)
    model_task: "classification", "regression" or "prediction" (str)
    process_rate: process rate for prediction (str, optional)
    direction: "apply" or "apply_inverse" (str)

    Returns
    ----------
    transformed features (numpy array)

    """

    if direction == "apply":
        if args.scaling_method == "z":
            X = (X - mean) / std
        elif args.scaling_method == "maxabs":
            X = X / max_abs
        elif args.scaling_method == "minmax":
            X = (X - min_val) / (max_val - min_val)
    elif direction == "apply_inverse":
        if args.scaling_method == "z":
            X = X * std + mean
        elif args.scaling_method == "maxabs":
            X = X * max_abs
        elif args.scaling_method == "minmax":
            X = X * (max_val - min_val) + min_val
    return X


def ml_prediction(
    args, X, model_task, model_type, process_rate=None
):
    """ Load a trained model and return predictions.

    Parameters
    ----------
    args: command line arguments
    X: input features (numpy array)
    model_task: "classification", "regression", "prediction" (str)
    model_type: "nn", "rf", "xgb" (str)

    Returns
    ----------
    predicted values (numpy array)

    """

    process_rate = args.process_rate if process_rate is None else process_rate
    file_path = f"{args.output_path}/{args.integration_mode}_{args.timestep}"

    with open(f"{file_path}/configs/config_{process_rate}.yml", "r") as f:
        model_params = yaml.safe_load(f)
    model_params = model_params[model_task][model_type]

    if model_type == "nn":
        model_path = f"{file_path}/saved_models/{model_task}/{model_type}_{process_rate}.pt"
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = NN(
            args,
            num_nodes=model_params["hyperparameters"]["num_nodes"],
            num_layers=model_params["hyperparameters"]["num_layers"],
            learning_rate=model_params["hyperparameters"]["learning_rate"],
            weight_decay=model_params["hyperparameters"]["weight_decay"],
            batch_size=model_params["hyperparameters"]["batch_size"],
            loss=model_params["hyperparameters"]["loss"],
            activation_function=model_params["hyperparameters"]["activation_function"],
            num_variables=X.shape[1],
            device=device,
            model_task=model_task,
            process_rate=process_rate,
            model_path=model_path
        )

    elif model_type == "rf":
        model_path = f"{file_path}/saved_models/{model_task}/{model_type}_{process_rate}"
        model = RF(
            args,
            n_estimators=model_params["hyperparameters"]["n_estimators"],
            max_depth=model_params["hyperparameters"]["max_depth"],
            min_samples_split=model_params["hyperparameters"]["min_samples_split"],
            min_samples_leaf=model_params["hyperparameters"]["min_samples_leaf"],
            max_features=model_params["hyperparameters"]["max_features"],
            max_samples=model_params["hyperparameters"]["max_samples"],
            model_task=model_task,
            process_rate=process_rate,
            model_path=model_path
        )
    elif model_type == "xgb":
        model_path = f"{file_path}/saved_models/{model_task}/{model_type}_{process_rate}"
        model = XGB(
            args,
            n_estimators=model_params["hyperparameters"]["n_estimators"],
            max_depth=model_params["hyperparameters"]["max_depth"],
            learning_rate=model_params["hyperparameters"]["learning_rate"],
            gamma=model_params["hyperparameters"]["gamma"],
            min_child_weight=model_params["hyperparameters"]["min_child_weight"],
            subsample=model_params["hyperparameters"]["subsample"],
            colsample_bytree=model_params["hyperparameters"]["colsample_bytree"],
            reg_alpha=model_params["hyperparameters"]["reg_alpha"],
            reg_lambda=model_params["hyperparameters"]["reg_lambda"],
            model_task=model_task,
            process_rate=process_rate,
            model_path=model_path
        )

    if os.path.exists(model_path):
        model.load()
        print(f"Model loaded from {model_path}")
    else:
        print(f"{model_task.capitalize()} {model_type.upper()} model not found.")
        sys.exit(1)
    return model.predict(X)
