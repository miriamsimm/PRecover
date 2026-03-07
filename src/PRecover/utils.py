# PEP8
# Standard library imports
import argparse
import os
from pathlib import Path
import random
import sys
# Related third party imports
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
# Local application/library specific imports
from PRecover.models import RF, XGB, NN


def get_args():
    parser = argparse.ArgumentParser(
        description="Train models for MPR recovery."
    )
    parser.add_argument("--model", type=str)
    parser.add_argument("--date", type=str)
    parser.add_argument("--model_task", type=str)
    parser.add_argument("--process_rate", type=str)
    parser.add_argument("--process_rate_name", type=str)
    parser.add_argument("--current_process_rate", type=str)
    parser.add_argument("--data_path", type=str)
    parser.add_argument("--output_path", type=str)
    parser.add_argument("--config")
    parser.add_argument("--timestep", type=str)
    parser.add_argument("--integration_mode", type=str)
    parser.add_argument("--transform", type=str)
    parser.add_argument("--scaling_method", type=str)
    parser.add_argument("--sample_fraction", type=float)
    parser.add_argument("--sample_size", type=float)
    parser.add_argument("--threshold", type=float)
    parser.add_argument('--finish_tuning', action='store_true')
    parser.add_argument("--domain", type=str, default="icond2")
    parser.add_argument("--num_outputs", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_tasks", type=int)
    parser.add_argument('--use_old_models', action='store_true')  # TODO: remove later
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
    mean=None, std=None, min_val=None, max_val=None, max_abs_val=None,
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
    mean, std, min_val, max_val, max_abs_val: normalization parameters
        (if None, they will be computed from the data)

    Returns
    ----------
    features: input features (numpy array)
    labels: target labels (numpy array)
    mean, std, min_val, max_val, max_abs_val: normalization parameters

    """

    if process_rate is None:
        process_rate = args.process_rate
    if args.model_task == "evaluation":
        if model_task == "classification":
            file_path = f"{args.output_path}/preprocessed_data/classification"
        else:
            file_path = f"{args.output_path}/preprocessed_data/regression"
        data_path = f"{args.data_path}/{model_task}"
    elif args.model_task == "prediction":
        base_path = Path(args.output_path).parents[1]  # TODO: check if this works -> base path should be workspace
        if model_task == "classification":
            file_path = f"{base_path}/{args.integration_mode}_{args.timestep}/preprocessed_data/classification"
        else:
            file_path = f"{base_path}/{args.integration_mode}_{args.timestep}/preprocessed_data/regression"
        data_path = f"{args.data_path}/{model_task}"
    else:
        file_path = f"{args.output_path}/preprocessed_data/{args.model_task}"
        data_path = args.data_path
    if not os.path.exists(file_path):
        os.makedirs(file_path)
    filename = f"{file_path}/{process_rate}_{args.integration_mode}_{args.timestep}_{dataset}.npz"
    print(f"File path: {file_path}, data path: {data_path}, filename: {filename}")

    if not os.path.exists(filename) and all(
        os.path.exists(f"{data_path}/{process_rate}_{date}_{args.integration_mode}_{args.timestep}.nc")
        for date in dates
    ):
        data = pd.concat(
            [
                xr.open_dataset(
                    f"{data_path}/{process_rate}_{date}_{args.integration_mode}_{args.timestep}.nc"
                    ).to_dataframe().reset_index(drop=True)[variables] for date in dates
            ]
            ).to_numpy()

        if process_rate in [
            "d_qnc_sc", "d_qnr_sc_neg", "d_qi_dep_neg", "d_qs_dep_neg",
            "d_qg_dep_neg", "d_qh_dep_neg"
        ]:
            data[:, -1] = np.abs(data[:, -1])

        if num_samples is not None:
            try:
                sampling_indices = np.random.choice(
                    len(data[:, -1]), size=int(num_samples), replace=False
                    )
            except ValueError:
                try:
                    print(f"Trying {int(0.9*num_samples)} samples...")
                    sampling_indices = np.random.choice(
                        len(data[:, -1]), size=int(0.9*num_samples), replace=True
                        )
                except ValueError:
                    try:
                        print(f"Trying {int(0.8*num_samples)} samples...")
                        sampling_indices = np.random.choice(
                            len(data[:, -1]), size=int(0.8*num_samples), replace=True
                            )
                    except ValueError:
                        print(f"Trying {int(0.7*num_samples)} samples...")
                        sampling_indices = np.random.choice(
                            len(data[:, -1]), size=int(0.7*num_samples), replace=True
                            )
            data = data[sampling_indices]

        if args.scaling_method == "z":
            if mean is None:
                mean = np.mean(data[:, :-1], axis=0)
                std = np.std(data[:, :-1], axis=0)
            data[:, :-1] = (data[:, :-1] - mean) / std
        elif args.scaling_method == "maxabs":
            if max_abs_val is None:
                max_abs_val = np.abs(np.max(data[:, :-1], axis=0))
            data[:, :-1] = data[:, :-1] / max_abs_val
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
                ("max_abs_val", max_abs_val),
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
        max_abs_val = data["max_abs_val"] if "max_abs_val" in data.files else None
        data.close()
    else:
        raise FileNotFoundError("Data files not found.")
    labels = labels_class if args.model_task == "classification" else labels
    return features, labels, mean, std, min_val, max_val, max_abs_val


def transform_features(
    args, mean, std, min_val, max_val, max_abs_val, X, direction="apply"
):
    if direction == "apply":
        if args.scaling_method == "z":
            X = (X - mean) / std
        elif args.scaling_method == "maxabs":
            X = X / max_abs_val
        elif args.scaling_method == "minmax":
            X = (X - min_val) / (max_val - min_val)
    elif direction == "apply_inverse":
        if args.scaling_method == "z":
            X = X * std + mean
        elif args.scaling_method == "maxabs":
            X = X * max_abs_val
        elif args.scaling_method == "minmax":
            X = X * (max_val - min_val) + min_val
    return X


def ml_prediction(args, X, model_task, model_type):
    if args.model_task == "prediction":
        base_path = Path(args.output_path).parents[1]
        file_path = f"{base_path}/{args.integration_mode}_{args.timestep}"
    else:
        file_path = f"{args.output_path}"
    if args.use_old_models:
        file_path = f"/hkfs/work/workspace/scratch/pz4990-output_training/{args.integration_mode}_{args.timestep}"
    with open(f"{file_path}/configs/config_{args.process_rate}.yml", "r") as f:
        model_params = yaml.safe_load(f)
    model_params = model_params[model_task][model_type]

    if model_type == "nn":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = NN(
            args,
            num_nodes=model_params["hyperparameters"]["num_nodes"],
            num_layers=model_params["hyperparameters"]["num_layers"],
            learning_rate=model_params["hyperparameters"]["learning_rate"],
            weight_decay=model_params["hyperparameters"]["decay_factor"] if args.use_old_models else model_params["hyperparameters"]["weight_decay"],
            batch_size=model_params["hyperparameters"]["batch_size"],
            loss=model_params["hyperparameters"]["loss"],
            activation_function=model_params["hyperparameters"]["activation_function"],
            num_variables=X.shape[1],
            device=device,
            model_task=model_task
        )
        if args.use_old_models:
            model_path = f"{file_path}/saved_models/{model_task}/{model_type}_pytorch_{args.process_rate}.pt"
        else:
            model_path = f"{file_path}/saved_models/{model_task}/{model_type}_{args.process_rate}.pt"
    elif model_type == "rf":
        model = RF(
            args,
            n_estimators=model_params["hyperparameters"]["n_estimators"],
            max_depth=model_params["hyperparameters"]["max_depth"],
            min_samples_split=model_params["hyperparameters"]["min_samples_split"],
            min_samples_leaf=model_params["hyperparameters"]["min_samples_leaf"],
            max_features=model_params["hyperparameters"]["max_features"],
            max_samples=model_params["hyperparameters"]["max_samples"],
            model_task=model_task
        )
        model_path = f"{file_path}/saved_models/{model_task}/{model_type}_{args.process_rate}"
    elif model_type == "xgb":
        model = XGB(
            args,
            n_estimators=model_params["hyperparameters"]["n_estimators"],
            max_depth=model_params["hyperparameters"]["max_depth"],
            learning_rate=model_params["hyperparameters"]["eta"] if args.use_old_models else model_params["hyperparameters"]["learning_rate"],
            gamma=model_params["hyperparameters"]["gamma"],
            min_child_weight=model_params["hyperparameters"]["min_child_weight"],
            subsample=model_params["hyperparameters"]["subsample"],
            colsample_bytree=model_params["hyperparameters"]["colsample_bytree"],
            reg_alpha=model_params["hyperparameters"]["reg_alpha"],
            reg_lambda=model_params["hyperparameters"]["reg_lambda"],
            model_task=model_task
        )
        model_path = f"{file_path}/saved_models/{model_task}/{model_type}_{args.process_rate}"
    if os.path.exists(model_path):
        model.load()
        print(f"Model loaded from {model_path}")
    else:
        print(f"{model_task.capitalize()} {model_type.upper()} model does not exist (yet).")
        sys.exit(1)
    return model.predict(X)


def compute_metrics(
    args, y_true, y_pred, dataset="test", return_scores=False, filename_prefix=None, eps=None
):
    """ Compute and print evaluation metrics.

    Parameters
    ----------
    args: arguments
    y_true: true target values (numpy array)
    y_pred: predicted target values (numpy array)

    """

    if filename_prefix is not None:
        filename = f"{args.output_path}/results/{args.model_task}/{filename_prefix}_{args.process_rate}.txt"
    else:
        filename = f"{args.output_path}/results/{args.model_task}/{args.model}_{args.process_rate}.txt"
    if filename is not None:
        if os.path.exists(filename):
            open_ = "a"
        else:
            open_ = "w"
    try:
        if args.model_task == "regression":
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
                print(f"Evaluation: \n MSE: {mse:.4e} \n RMSE: {rmse:.4e} \n MAE: {mae:.4e} \n MAPE: {mape:.4e} \n Variance: {var:.4e} \n R² (log): {r2_log:.4e} \n R²: {r2:.4e}")
                with open(filename, open_) as f:
                    f.write(f"{dataset}: {mse} {rmse} {mae} {mape} {var} {r2_log} {r2}\n")
        else:
            if args.num_outputs == 1:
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
                    print(f"Evaluation: \n MSE: {mse:.4e} \n RMSE: {rmse:.4e} \n MAE: {mae:.4e} \n MAPE: {mape:.4e} \n Variance: {var:.4e} \n R² (log): {r2_log:.4e} \n R²: {r2:.4e}")
                    with open(filename, open_) as f:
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
                    print(f"Evaluation: \n Accuracy: {accuracy:.4e} \n F1 Score: {f1:.4e} \n Precision: {precision:.4e} \n Recall: {recall:.4e} \n MCC: {mcc:.4e} \n classification report: {report}")
                    with open(filename, open_) as f:
                        f.write(f"{dataset}: {accuracy} {f1} {precision} {recall} {mcc}\n")
    except Exception as e:
        print(f"Error in computing metrics: {e}")
        if return_scores:
            return 0.0, 0.0
        else:
            with open(filename, open_) as f:
                f.write(f"{dataset}: Error in computation of metrics: {e} \n")


def histograms(args, y, filename_suffix):
    if not os.path.exists(f"{args.output_path}/results/{args.model_task}/histograms"):
        os.makedirs(f"{args.output_path}/results/{args.model_task}/histograms")

    y = np.abs(y)
    min_val, max_val = np.min(y), np.max(y)
    if min_val <= 1e-15:
        min_val = 1e-15
    print(f"Min and max values: {min_val}, {max_val}")
    num_bins = 100
    log_bins = np.logspace(np.log10(min_val), np.log10(max_val), num_bins)
    bins = np.concatenate([-log_bins[::-1], [0], log_bins])

    hist, _ = np.histogram(y, bins=bins)
    width = np.diff(bins)
    df = pd.DataFrame({
        'hist': hist,
        'bins_left': bins[:-1],
        'bins_right': bins[1:],
        'width': width
    })
    df.to_csv(
        f"{args.output_path}/results/{args.model_task}/histograms/{args.process_rate}_logscale_histogram_{filename_suffix}.csv",
        index=False
    )
    del hist, df
