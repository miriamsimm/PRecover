# TODO: here are only functions that are used by more than one program. If there are functions that are only used in one program, they should be moved to that program.

import os
import argparse
import numpy as np
import xarray as xr
import pandas as pd
import torch
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error, mean_absolute_percentage_error, root_mean_squared_error
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, matthews_corrcoef, classification_report

def get_args(): 
    # TODO: decide which of these are necessary
    parser = argparse.ArgumentParser(description="Train models for MPR recovery.")
    parser.add_argument("--model", type=str)
    parser.add_argument("--date", type=str)
    parser.add_argument("--model_task", type=str)
    parser.add_argument("--process_rate", type=str)
    parser.add_argument("--process_rate_name", type=str)
    parser.add_argument("--current_process_rate", type=str)

    parser.add_argument("--data_path", type=str)
    parser.add_argument("--output_path", type=str)
    parser.add_argument("--timestep", type=str)
    parser.add_argument("--integration_mode", type=str)
    parser.add_argument("--transform", type=str)
    parser.add_argument("--scaling_method", type=str)
    parser.add_argument("--sample_fraction", type=float)
    parser.add_argument("--sample_size", type=float)
    parser.add_argument("--dataset_split", type=float)
    parser.add_argument("--threshold", type=float)
    parser.add_argument('--finish_tuning', action='store_true')
    
    parser.add_argument("--num_outputs", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_tasks", type=int)

    args = parser.parse_args()
    return args

# TODO: adjust so that the argument "dates" is not needed anymore: prescripe here based on the dataset argument
def preprocessing(
    args, variables, dataset, dates=None, num_samples=None, mean=None, std=None, min_val=None, max_val=None, max_abs_val=None, model_task=None, process_rate=None
):
    """ Preprocess and load ICON data.
    
    Parameters
    ----------
    args: command line arguments
    variables: list of variable names (features and target; str)
    dataset: "training", "validation", or "test" (str)
    dates: list of dates for the respective dataset (str)
    num_samples: number of samples to be drawn from the dataset (int)
    mean, std, min_val, max_val, max_abs_val: normalization parameters (if None, they will be computed from the data) 
    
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
    else:
        file_path = f"{args.output_path}/preprocessed_data/{args.model_task}"
    if not os.path.exists(file_path):
        os.makedirs(file_path)
    filename = f"{file_path}/{process_rate}_{args.integration_mode}_{args.timestep}_{dataset}.npz"
    
    if not os.path.exists(filename) and all(os.path.exists(f"{args.data_path}/{process_rate}_{date}_{args.integration_mode}_{args.timestep}.nc") for date in dates):
        data = pd.concat(
            [xr.open_dataset(f"{args.data_path}/{process_rate}_{date}_{args.integration_mode}_{args.timestep}.nc").to_dataframe().reset_index(drop=True)[variables] for date in dates]
            ).to_numpy()
        
        if process_rate in ["d_qnc_sc", "d_qnr_sc_neg", "d_qi_dep_neg", "d_qs_dep_neg", "d_qg_dep_neg", "d_qh_dep_neg"]:
            data[:, -1] = np.abs(data[:, -1])
                
        if num_samples is not None:
            try:
                sampling_indices = np.random.choice(len(data[:, -1]), size=int(num_samples), replace=False)
            except ValueError:
                try:
                    print(f"Trying to sample {int(0.9*num_samples)} samples...")
                    sampling_indices = np.random.choice(len(data[:, -1]), size=int(0.9*num_samples), replace=True)
                except ValueError:
                    try:
                        print(f"Trying to sample {int(0.8*num_samples)} samples...")
                        sampling_indices = np.random.choice(len(data[:, -1]), size=int(0.8*num_samples), replace=True)
                    except ValueError:
                        print(f"Trying to sample {int(0.7*num_samples)} samples...")
                        sampling_indices = np.random.choice(len(data[:, -1]), size=int(0.7*num_samples), replace=True)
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
                labels_class = (np.where(data[:, -1] > args.threshold, 2, 
                                         np.where(data[:, -1] < -args.threshold, 0, 
                                                  1))).astype(int)
            elif args.num_outputs == 2:
                labels_class = (np.where(data[:, -1] > args.threshold, 1, 0)).astype(int)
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

    elif os.path.exists(filename) and all(os.path.exists(f"{args.data_path}/{process_rate}_{date}_{args.integration_mode}_{args.timestep}.nc") for date in dates):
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

def compute_metrics(args, y_true, y_pred, dataset="test", return_scores=False, baseline=False):
    """ Compute and print evaluation metrics.
    
    Parameters
    ----------
    args: arguments
    y_true: true target values (numpy array)
    y_pred: predicted target values (numpy array)
    
    """

    if baseline:
        filename = f"{args.output_path}/results/{args.model_task}/baseline_{args.process_rate}.txt"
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
            if return_scores:
                return rmse, r2
            else:
                print(f"Evaluation: \n MSE: {mse:.4e} \n RMSE: {rmse:.4e} \n MAE: {mae:.4e} \n MAPE: {mape:.4e} \n R²: {r2:.4e}")
                with open(filename, open_) as f:
                    f.write(f"{dataset}: {mse} {rmse} {mae} {mape} {r2}\n")
        else:
            if args.num_outputs == 1: # evaluation
                r2 = r2_score(y_true, y_pred)
                mse = mean_squared_error(y_true, y_pred)
                rmse = root_mean_squared_error(y_true, y_pred)
                mae = mean_absolute_error(y_true, y_pred)
                mape = mean_absolute_percentage_error(y_true, y_pred)
                if return_scores:
                    return rmse, r2
                else:
                    print(f"Evaluation: \n MSE: {mse:.4e} \n RMSE: {rmse:.4e} \n MAE: {mae:.4e} \n MAPE: {mape:.4e} \n R²: {r2:.4e}")
                    with open(filename, open_) as f:
                        f.write(f"{dataset}: {mse} {rmse} {mae} {mape} {r2}\n")
            elif args.num_outputs == 2: # classification, evaluation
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
    df = pd.DataFrame({'hist': hist, 
                       'bins_left': bins[:-1],
                       'bins_right': bins[1:],
                       'width': width
                      })
    df.to_csv(f"{args.output_path}/results/{args.model_task}/histograms/{args.process_rate}_logscale_histogram_{filename_suffix}.csv", index=False)
    del hist, df