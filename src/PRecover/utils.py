# -----------------------------------------PRecover: utils.py---------------------------------------- #
# Author: Miriam Simm                                                                                 #
# Email: miriam.simm@kit.edu                                                                          #
# Description: Utility functions                                                                      #
# - argument parsing, data preprocessing, feature normalisation, model inference, metrics, histograms #
# --------------------------------------------------------------------------------------------------- #

import argparse
import os
from pathlib import Path
import random
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import (
    r2_score, mean_squared_error, mean_absolute_error,
    mean_absolute_percentage_error, root_mean_squared_error
)
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, matthews_corrcoef, classification_report
)
import torch
import xarray as xr
import yaml
from PRecover.models import RF, XGB, NN
from ConformalMPR.models import QuantileNN, QuantileXGB, QuantileRF
from ConformalMPR.losses import quantile_loss
from ConformalMPR.utils import preprocessing as preprocessing_conformal


# ---------------Argument parsing--------------- #
def get_args():
    parser = argparse.ArgumentParser(
    )  # TODO: überarbeiten und verifizieren
    parser.add_argument("--model", type=str)
    parser.add_argument("--date", type=str)
    parser.add_argument("--model_task", type=str)
    parser.add_argument("--process_rate", type=str)
    parser.add_argument("--process_rate_name", type=str)
    parser.add_argument("--current_process_rate", type=str)
    parser.add_argument("--data_path", type=str)
    parser.add_argument("--output_path", type=str)
    parser.add_argument("--config", type=str)
    parser.add_argument("--timestep", type=str)
    parser.add_argument("--integration_mode", type=str)
    parser.add_argument("--transform", type=str)
    parser.add_argument("--scaling_method", type=str)
    parser.add_argument("--sample_fraction", type=float)
    parser.add_argument("--sample_size", type=float)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--finish_tuning", action='store_true')
    parser.add_argument("--domain", type=str, default="icond2")
    parser.add_argument("--num_outputs", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_tasks", type=int)
    parser.add_argument("--use_old_models", action='store_true')  # TODO: remove later
    parser.add_argument("--cqr_model", type=str, default="nn")
    parser.add_argument("--method", type=str)
    parser.add_argument("--dataset_split", type=float, default=0.2)
    parser.add_argument("--prediction_intervals", type=str, default="False")

    args = parser.parse_args()
    return args


def set_seed(seed=42):
    """ Set random seed for reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------Data preprocessing--------------- #
def preprocessing(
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

    if args.model_task == "evaluation":
        file_path = (
            f"{args.output_path}/preprocessed_data/"
            + ("classification" if args.classifier else "regression")
        )
        data_path = f"{args.data_path}/{model_task}"
    elif args.model_task == "recalculation":
        file_path = f"{args.output_path}/preprocessed_data/classification"
        data_path = args.data_path
    elif args.model_task == "prediction":
        base_path = Path(args.output_path).parents[1]
        file_path = (
            f"{base_path}/{args.integration_mode}_{args.timestep}/preprocessed_data/{model_task}"
        )
        data_path = f"{base_path}/{args.integration_mode}_{args.timestep}/datasets/{model_task}"  # TODO: is this correct?
    else:
        file_path = f"{args.output_path}/preprocessed_data/{args.model_task}"
        data_path = args.data_path

    os.makedirs(file_path, exist_ok=True)
    filename = (
        f"{file_path}/{process_rate}_{args.integration_mode}_{args.timestep}_{dataset}.npz"
    )
    print(f"File path: {file_path}, data path: {data_path}, filename: {filename}")

    if not os.path.exists(filename) and all(
        os.path.exists(f"{data_path}/{process_rate}_{date}_{args.integration_mode}_{args.timestep}.nc")
        for date in dates
    ):
        data = pd.concat(
            [
                xr.open_dataset(
                    f"{data_path}/{process_rate}_{date}_{args.integration_mode}_{args.timestep}.nc"
                )
                .to_dataframe()
                .reset_index(drop=True)[variables]
                for date in dates
            ]
        ).to_numpy()

        if args.model_task == "recalculation" and args.process_rate in ["d_qr_rf", "d_qi_dep"]:
            process_rate = args.process_rate  # workaround for recalculation mode

        if process_rate in [
            "d_qnc_sc", "d_qnr_sc_neg", "d_qi_dep_neg", "d_qs_dep_neg",
            "d_qg_dep_neg", "d_qh_dep_neg"
        ]:
            data[:, -1] = np.abs(data[:, -1])

        tot_num = args.sample_size / 0.8
        if dataset == "training":
            num_samples = int(args.sample_size)
        if num_samples is not None:
            print(f"Total number of samples available: {len(data[:, -1])}. Sampling {num_samples} samples.")
            try:
                sampling_indices = np.random.choice(len(data[:, -1]), size=int(num_samples), replace=False)
                data = data[sampling_indices]
            except ValueError:
                print(
                    f"Not enough samples available to sample {num_samples} samples. "
                    f"Sampling all available samples: {len(data[:, -1])}."
                )

        # Feature scaling
        if args.scaling_method == "z":
            if mean is None:
                mean = np.mean(data[:, :-1], axis=0)
                std = np.std(data[:, :-1], axis=0)
            data[:, :-1] = (data[:, :-1] - mean) / std
        elif args.scaling_method == "maxabs":
            if max_abs is None:
                max_abs = np.abs(np.max(data[:, :-1], axis=0))
            data[:, :-1] = data[:, :-1] / max_abs
        elif args.scaling_method == "minmax":
            if max_val is None or min_val is None:
                min_val = np.min(data[:, :-1], axis=0)
                max_val = np.max(data[:, :-1], axis=0)
            data[:, :-1] = (data[:, :-1] - min_val) / (max_val - min_val)
        elif args.scaling_method == "meanmax":
            if mean is None or max_val is None or min_val is None:
                mean = np.mean(data[:, :-1], axis=0)
                min_val = np.min(data[:, :-1], axis=0)
                max_val = np.max(data[:, :-1], axis=0)
            data[:, :-1] = (data[:, :-1] - mean) / (max_val - min_val)

        # Label transformation, class encoding
        if args.model_task == "regression" and args.transform == "log":
            data[:, -1] = np.log(data[:, -1])
        elif args.model_task == "classification":
            if args.num_outputs == 3:
                labels_class = (
                    np.where(data[:, -1] > args.threshold, 2,
                             np.where(data[:, -1] < -args.threshold, 0,
                                      1))
                    ).astype(int)
            elif args.num_outputs == 2:
                labels_class = (
                    np.where(data[:, -1] > args.threshold, 1, 0)
                    ).astype(int)
            print(f"Classification labels: {labels_class}")

        save_data = {
            "features": data[:, :-1],
            "labels": data[:, -1],
        }
        for key, value in [
            ("labels_class", labels_class if args.model_task == "classification" else None),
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

    labels = labels_class if args.model_task == "classification" else labels
    return features, labels, mean, std, min_val, max_val, max_abs, tot_num


# ---------------Feature transformation--------------- #
def transform_features(
    args, X, variables, model_task, process_rate=None, direction="apply", conformal_prediction=False,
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
    conformal_prediction: whether to use preprocessing parameters for conformal prediction (bool, optional)

    Returns
    ----------
    transformed features (numpy array)

    """

    training_dates = [
        "20220216", "20220415", "20220616", "20220819", "20221018", "20221216"
    ]

    if conformal_prediction:
        _, _, mean, std, min_val, max_val, max_abs, _ = preprocessing_conformal(
            args,
            variables=variables,
            dataset="training",
            dates=training_dates,
            num_samples=1e7,
            model_task=model_task,
            process_rate=process_rate
        )
    else:
        _, _, mean, std, min_val, max_val, max_abs, _ = preprocessing(
            args,
            variables=variables,
            dataset="training",
            dates=training_dates,
            num_samples=1e7,
            model_task=model_task,
            process_rate=process_rate
        )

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


# ---------------Model inference--------------- #
def ml_prediction(
    args, X, model_task, model_type, process_rate=None
):
    """ Load a trained model and return predictions.

    Parameters
    ----------
    args: command line arguments
    X: input features (numpy array)
    model_task: "classification", "regression", ("prediction") (str) # TODO: is this correct?
    model_type: "nn", "rf", "xgb" (str)

    Returns
    ----------
    predicted values (numpy array)

    """

    process_rate = args.process_rate if process_rate is None else process_rate

    if args.model_task == "prediction":
        base_path = Path(args.output_path).parents[1]
        file_path = f"{base_path}/{args.integration_mode}_{args.timestep}"
    else:
        file_path = f"{args.output_path}"

    if args.use_old_models:  # TODO: remove after testing
        file_path = f"/hkfs/work/workspace/scratch/pz4990-output_training/{args.integration_mode}_{args.timestep}"  # TODO: remove absolute path after testing

    with open(f"{file_path}/configs/config_{process_rate}.yml", "r") as f:
        model_params = yaml.safe_load(f)
    model_params = model_params[model_task][model_type]

    if model_type == "nn":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = NN(
            args,
            num_nodes=model_params["hyperparameters"]["num_nodes"],
            num_layers=model_params["hyperparameters"]["num_layers"],
            learning_rate=model_params["hyperparameters"]["learning_rate"],
            weight_decay=model_params["hyperparameters"]["decay_factor"] if args.use_old_models else model_params["hyperparameters"]["weight_decay"], # TODO: remove after testing
            batch_size=model_params["hyperparameters"]["batch_size"],
            loss=model_params["hyperparameters"]["loss"],
            activation_function=model_params["hyperparameters"]["activation_function"],
            num_variables=X.shape[1],
            device=device,
            model_task=model_task,
            process_rate=process_rate
        )
        # TODO: remove use_old_models
        if args.use_old_models: # TODO: model_task probably incorrect (should be classification/regression instead of evaluation/prediction)
            model_path = f"{file_path}/saved_models/{model_task}/{model_type}_pytorch_{process_rate}.pt"
        else:
            model_path = f"{file_path}/saved_models/{model_task}/{model_type}_{process_rate}.pt"
    elif model_type == "rf":
        model = RF(
            args,
            n_estimators=model_params["hyperparameters"]["n_estimators"],
            max_depth=model_params["hyperparameters"]["max_depth"],
            min_samples_split=model_params["hyperparameters"]["min_samples_split"],
            min_samples_leaf=model_params["hyperparameters"]["min_samples_leaf"],
            max_features=model_params["hyperparameters"]["max_features"],
            max_samples=model_params["hyperparameters"]["max_samples"],
            model_task=model_task,
            process_rate=process_rate
        )
        model_path = f"{file_path}/saved_models/{model_task}/{model_type}_{process_rate}"
    elif model_type == "xgb":
        model = XGB(
            args,
            n_estimators=model_params["hyperparameters"]["n_estimators"],
            max_depth=model_params["hyperparameters"]["max_depth"],
            learning_rate=model_params["hyperparameters"]["eta"] if args.use_old_models else model_params["hyperparameters"]["learning_rate"], # TODO: remove after testing
            gamma=model_params["hyperparameters"]["gamma"],
            min_child_weight=model_params["hyperparameters"]["min_child_weight"],
            subsample=model_params["hyperparameters"]["subsample"],
            colsample_bytree=model_params["hyperparameters"]["colsample_bytree"],
            reg_alpha=model_params["hyperparameters"]["reg_alpha"],
            reg_lambda=model_params["hyperparameters"]["reg_lambda"],
            model_task=model_task,
            process_rate=process_rate
        )
        model_path = f"{file_path}/saved_models/{model_task}/{model_type}_{process_rate}"

    if os.path.exists(model_path):
        model.load()
        print(f"Model loaded from {model_path}")
    else:
        print(f"{model_task.capitalize()} {model_type.upper()} model not found.")
        sys.exit(1)
    return model.predict(X)


# ---------------Conformal prediction inference--------------- #
def cqr_prediction(
    args, features, variables, process_rate=None
):
    """ Load a CQR model and return prediction intervals.

    Parameters
    ----------
    args: command line arguments
    features: input features (numpy array)
    variables: list of variable names (features and target; str)
    process_rate: process rate (str, optional)

    Returns
    ----------
    predicted intervals (lower, upper, lower_rounded, upper_rounded; numpy arrays)

    """

    process_rate = args.process_rate if process_rate is None else process_rate
    with open(f"{args.output_path}/configs/config_{process_rate}.yml", "r") as f:
        model_params = yaml.safe_load(f)
    model_params = model_params["regression"][args.cqr_model]
    print(f"Model parameters for CQR model {args.cqr_model}: {model_params}")

    if args.cqr_model == "nn":
        model = QuantileNN(
            args,
            num_variables=len(variables)-1,
            num_nodes=model_params["hyperparameters"]["num_nodes"],
            num_layers=model_params["hyperparameters"]["num_layers"],
            num_outputs=2,
            learning_rate=model_params["hyperparameters"]["learning_rate"],
            weight_decay=model_params["hyperparameters"]["decay_factor"],
            batch_size=model_params["hyperparameters"]["batch_size"],
            loss_function=quantile_loss,
            device=torch.device("cpu"),
            process_rate=process_rate
        )
    elif args.cqr_model == "rf":
        model = QuantileRF(
            args,
            n_estimators=model_params["hyperparameters"]["n_estimators"],
            max_depth=model_params["hyperparameters"]["max_depth"],
            min_samples_split=model_params["hyperparameters"]["min_samples_split"],
            min_samples_leaf=model_params["hyperparameters"]["min_samples_leaf"],
            max_features=model_params["hyperparameters"]["max_features"],
            max_samples=model_params["hyperparameters"]["max_samples"],
            process_rate=process_rate
        )
    else:
        model = QuantileXGB(
            args,
            n_estimators=model_params["hyperparameters"]["n_estimators"],
            learning_rate=model_params["hyperparameters"]["eta"],
            max_depth=model_params["hyperparameters"]["max_depth"],
            min_child_weight=model_params["hyperparameters"]["min_child_weight"],
            subsample=model_params["hyperparameters"]["subsample"],
            gamma=model_params["hyperparameters"]["gamma"],
            reg_alpha=model_params["hyperparameters"]["reg_alpha"],
            reg_lambda=model_params["hyperparameters"]["reg_lambda"],
            colsample_bytree=model_params["hyperparameters"]["colsample_bytree"],
            process_rate=process_rate
        )
    model.load()
    return model.predict_intervals(features)


# ---------------Evaluation metrics--------------- #
def compute_metrics(
    args, y_true, y_pred, dataset="test", return_scores=False, filename_prefix=None
):
    """ Compute and print evaluation metrics.

    Parameters
    ----------
    args: command line arguments
    y_true: true target values (numpy array)
    y_pred: predicted target values (numpy array)
    dataset: label used in the output file (e.g. "test", "validation") (str)
    return_scores: bool
    filename_prefix: prefix for the output file name (str, optional)

    Returns
    ----------
    if return_scores is True: rmse and r2 for regression, f1 and mcc for classification (float)

    """

    if filename_prefix is not None:
        filename = f"{args.output_path}/results/{args.model_task}/{filename_prefix}_{args.process_rate}.txt"
    else:
        filename = f"{args.output_path}/results/{args.model_task}/{args.model}_{args.process_rate}.txt"
    open_mode = "a" if os.path.exists(filename) else "w"
    eps = 1 if args.process_rate in ["d_qnc_sc", "d_qc_sc"] else 1e-13

    try:
        if args.model_task == "regression" or args.num_outputs == 1:
            r2 = r2_score(y_true, y_pred)
            mse = mean_squared_error(y_true, y_pred)
            rmse = root_mean_squared_error(y_true, y_pred)
            mae = mean_absolute_error(y_true, y_pred)
            mape = mean_absolute_percentage_error(y_true, y_pred)
            var = np.var(y_true - y_pred)
            r2_log = r2_score(np.log(np.abs(y_true) + eps), np.log(np.abs(y_pred) + eps))
            if return_scores:
                return rmse, r2
            else:
                print(
                    f"Evaluation: \n MSE: {mse:.4e} \n RMSE: {rmse:.4e} \n MAE: {mae:.4e} \n MAPE: {mape:.4e} \n "
                    f"Variance: {var:.4e} \n R² (log): {r2_log:.4e} \n R²: {r2:.4e}"
                )
                with open(filename, open_mode) as f:
                    f.write(f"{dataset}: {mse} {rmse} {mae} {mape} {var} {r2_log} {r2}\n")
        else:
            if args.num_outputs == 2:
                accuracy = accuracy_score(y_true, y_pred)
                f1 = f1_score(y_true, y_pred)
                precision = precision_score(y_true, y_pred)
                recall = recall_score(y_true, y_pred)
                mcc = matthews_corrcoef(y_true, y_pred)
                report = classification_report(y_true, y_pred)
            else:
                accuracy = accuracy_score(y_true, y_pred)
                f1 = f1_score(y_true, y_pred, average='macro')
                precision = precision_score(y_true, y_pred, average='macro')
                recall = recall_score(y_true, y_pred, average='macro')
                mcc = matthews_corrcoef(y_true, y_pred)
                report = classification_report(y_true, y_pred)
            if return_scores:
                return f1, mcc
            else:
                print(
                    f"Evaluation: \n Accuracy: {accuracy:.4e} \n F1 Score: {f1:.4e} \n Precision: {precision:.4e} \n "
                    f"Recall: {recall:.4e} \n MCC: {mcc:.4e} \n classification report: {report}"
                )
                with open(filename, open_mode) as f:
                    f.write(f"{dataset}: {accuracy} {f1} {precision} {recall} {mcc}\n")

    except Exception as e:
        print(f"Error in computing metrics: {e}")
        if return_scores:
            return 0.0, 0.0
        else:
            with open(filename, open_mode) as f:
                f.write(f"{dataset}: Error in computation of metrics: {e} \n")


# ---------------Histogram data--------------- #
def histograms(args, y, filename_suffix):
    """ Compute histogram data for the predicted values and save it as a CSV file.

    Parameters
    ----------
    args: command line arguments
    y: predicted target values (numpy array)
    filename_suffix: suffix for the output file name (str)

    """

    hist_dir = f"{args.output_path}/results/{args.model_task}/histograms"
    if not os.path.exists(hist_dir):
        os.makedirs(hist_dir)

    y = np.abs(y)
    min_val = max(np.min(y), 1e-15)
    max_val = np.max(y)
    print(f"Histogram value range (min and max values): {min_val}, {max_val}")

    num_bins = 100
    log_bins = np.logspace(np.log10(min_val), np.log10(max_val), num_bins)
    bins = np.concatenate([-log_bins[::-1], [0], log_bins])

    hist, _ = np.histogram(y, bins=bins)
    width = np.diff(bins)
    df = pd.DataFrame(
        {"hist": hist, "bins_left": bins[:-1], "bins_right": bins[1:], "width": width}
    )
    df.to_csv(
        f"{hist_dir}/{args.process_rate}_logscale_histogram_{filename_suffix}.csv",
        index=False
    )
    del hist, df
