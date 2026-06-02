# ----------------------------------ConformalMPR: training.py--------------------------------- #
# Author: Miriam Simm                                                                          #
# Email: miriam.simm@kit.edu                                                                   #
# Description: Training scripts for quantile regression models for CQR  and calibration of the #
# deterministic models for SCP.                                                                #
# -------------------------------------------------------------------------------------------- #

import json
import os
from pathlib import Path
import numpy as np
import torch
import yaml
from ConformalMPR.losses import quantile_loss
from ConformalMPR.models import QuantileNN, QuantileXGB, QuantileRF
from ConformalMPR.utils import (
    compute_median_scores, compute_PICP_NMPIW, get_args, preprocessing, set_seed,
    calibrate_scp, prediction_intervals_scp
)
from PRecover.utils import ml_prediction


def scp(args, X_cal, y_cal, X_test):
    config_file = f"{args.output_path}/configs/config_{args.process_rate}.yml"
    with open(config_file, "r") as f:
        model_params = yaml.safe_load(f)
    model_params = model_params["regression"][args.model]
    print(f"Model parameters for {args.model}: {model_params}")

    y_pred_cal = ml_prediction(args, X_cal, model_task="prediction", model_type=args.model)
    y_cal = np.exp(y_cal) if args.transform == "log" else y_cal
    q_hat = calibrate_scp(y_cal, y_pred_cal)

    q_dir = f"{args.model_path}/conformal_quantiles"
    if not os.path.exists(q_dir):
        os.makedirs(q_dir)
    with open(f"{q_dir}/{args.process_rate}_{args.model}.txt", "w") as f:
        f.write(str(q_hat))
    y_pred_test = ml_prediction(args, X_test, model_task="prediction", model_type=args.model)
    lower, upper = prediction_intervals_scp(y_pred_test, q_hat)
    lower_rounded, upper_rounded = prediction_intervals_scp(y_pred_test, q_hat, rounded=True)
    return lower, upper, lower_rounded, upper_rounded


def cqr(args, X_train, y_train, X_val, y_val, X_cal, y_cal, X_test):
    config_file = f"{args.output_path}/configs/config_{args.process_rate}.yml"
    with open(config_file, "r") as f:
        model_params = yaml.safe_load(f)
    model_params = model_params["regression"][args.model]
    print(f"Model parameters for {args.model}: {model_params}")

    if args.model == "nn":
        if args.loss_function == "quantile_loss":
            loss_function = quantile_loss
        else:
            pass  # other loss functions could be added here
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print('Using GPU:', torch.cuda.is_available())
        regressor = QuantileNN(
            args,
            num_variables=X_train.shape[1],
            num_nodes=model_params["num_nodes"],
            num_layers=model_params["num_layers"],
            num_outputs=2,
            learning_rate=model_params["learning_rate"],
            weight_decay=model_params["weight_decay"],
            batch_size=model_params["batch_size"],
            loss_function=loss_function,
            device=device
        )
        model_path = f"{args.model_path}/q{args.model}_{args.process_rate}.pt"
    elif args.model == "rf":
        regressor = QuantileRF(
            args,
            n_estimators=model_params["n_estimators"],
            max_depth=model_params["max_depth"],
            min_samples_split=model_params["min_samples_split"],
            min_samples_leaf=model_params["min_samples_leaf"],
            max_features=model_params["max_features"],
            max_samples=model_params["max_samples"],
        )
        model_path = f"{args.model_path}/q{args.model}_{args.process_rate}"
    elif args.model == "xgb":
        regressor = QuantileXGB(
            args,
            n_estimators=model_params["n_estimators"],
            learning_rate=model_params["learning_rate"],
            max_depth=model_params["max_depth"],
            min_child_weight=model_params["min_child_weight"],
            subsample=model_params["subsample"],
            gamma=model_params["gamma"],
            reg_alpha=model_params["reg_alpha"],
            reg_lambda=model_params["reg_lambda"],
            colsample_bytree=model_params["colsample_bytree"],
        )
        model_path = f"{args.model_path}/q{args.model}_{args.process_rate}"

    if os.path.exists(model_path):
        regressor.load()
        print("Existing model loaded.")
    else:
        print("Training model...")
        regressor.fit(X_train, y_train, X_val, y_val)

    q_hat = regressor.calibrate(X_cal, y_cal)
    q_dir = f"{args.model_path}/conformal_quantiles"
    if not os.path.exists(q_dir):
        os.makedirs(q_dir)
    with open(f"{q_dir}/{args.process_rate}_q{args.model}.txt", "w") as f:
        f.write(str(q_hat))
    if args.model == "nn":
        regressor.plot_training(args)
    return regressor.predict_intervals(X_test)


def main():
    args = get_args()
    set_seed(args.seed)

    if args.process_rate.endswith("_pos") or args.process_rate.endswith("_neg") \
        or args.process_rate.endswith("_wind") or args.process_rate.endswith("_avg") \
            or args.process_rate.endswith("_thr"):
        args.current_process_rate = args.process_rate.rsplit("_", 1)[0]
    else:
        args.current_process_rate = args.process_rate

    config_path = Path(args.config).resolve()
    with open(f"{config_path}/config.json", "r") as f:
        params = json.load(f)
    if args.process_rate.endswith("_wind"):
        params = params[args.process_rate]
    else:
        params = params[args.current_process_rate]
    print(f"Process rate: {args.current_process_rate}, Parameters: {params}")
    if args.integration_mode == "acc":
        variables = params["input_variables"] + [
            f"{var}_prev" for var in params["variables_previous_timestep"]
            ] + [args.current_process_rate]
    else:
        variables = params["input_variables"] + [args.current_process_rate]

    X_train, y_train, mean, std, min_val, max_val, max_abs, tot_num = preprocessing(
        args,
        variables=variables,
        dataset="training",
        dates=["20220216", "20220415", "20220616", "20220819", "20221018", "20221216"],
        num_samples=args.sample_size
    )
    X_cal, y_cal, _, _, _, _, _, _ = preprocessing(
        args,
        variables=variables,
        dataset="calibration",
        dates=["20220216", "20220415", "20220616", "20220819", "20221018", "20221216"]
    )
    X_val, y_val, _, _, _, _, _, _ = preprocessing(
        args,
        variables=variables,
        dataset="validation",
        dates=["20220117", "20220315", "20220519", "20220717", "20220916", "20221117"],
        num_samples=tot_num*0.1,
        mean=mean, std=std, min_val=min_val, max_val=max_val, max_abs=max_abs
    )
    X_test, y_test, _, _, _, _, _, _ = preprocessing(
        args,
        variables=variables,
        dataset="test",
        dates=["20230121", "20230223", "20230325", "20230423", "20230522", "20230623", "20230723"],
        num_samples=tot_num*0.1,
        mean=mean, std=std, min_val=min_val, max_val=max_val, max_abs=max_abs
    )
    print("Total number of samples:")
    print(f"Training: {len(X_train)}, Calibration: {len(X_cal)}, Validation: {len(X_val)}, Test: {len(X_test)}")

    if args.method == "scp":
        lower, upper, lower_rounded, upper_rounded = scp(args, X_train, y_train, X_val, y_val, X_cal, y_cal, X_test)
    elif args.method == "cqr":
        lower, upper, lower_rounded, upper_rounded = cqr(args, X_train, y_train, X_val, y_val, X_cal, y_cal, X_test)
    y_test = np.exp(y_test) if args.transform == "log" else y_test

    print("Metrics:")
    PICP, NMPIW = compute_PICP_NMPIW(y_test, lower, upper, return_values=True)
    compute_median_scores(y_test, lower, upper)
    print("Metrics (Rounded):")
    PICP_rounded, NMPIW_rounded = compute_PICP_NMPIW(
        y_test, lower_rounded, upper_rounded, return_values=True
    )
    compute_median_scores(y_test, lower_rounded, upper_rounded)

    results_dir = f"{args.model_path}/results"
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
    if args.method == "scp":
        results_path = f"{results_dir}/{args.process_rate}_results_{args.model}_scp.txt"
    else:
        results_path = f"{results_dir}/{args.process_rate}_results_q{args.model}.txt"
    with open(results_path, "w") as f:
        f.write(f"Results: {PICP} {NMPIW} {PICP_rounded} {NMPIW_rounded}\n")


if __name__ == "__main__":
    main()
