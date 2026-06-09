# ----------------------------------------PRecover: training.py----------------------------------------- #
# Author: Miriam Simm                                                                                    #
# Email: miriam.simm@kit.edu                                                                             #
# Description: ML training script for deterministic classification and regression models (NN, RF, XGB)   #
# Loads preprocessed data → reads hyperparameters from config → trains model → evaluates on the test set #
# ------------------------------------------------------------------------------------------------------ #

import argparse
import json
import os
from pathlib import Path
import numpy as np
import torch
import yaml
from PRecover.models import NN, RF, XGB, BaselineModel
from PRecover.training.plot_training import confusion_matrix_plot, hexbin_scatter_plot, pdf_plot, scatter_plot
from PRecover.utils import compute_metrics, preprocessing, set_seed


def main():
    # ---------------Argument parsing--------------- #
    parser = argparse.ArgumentParser()
    # Runscript flags
    parser.add_argument("--model", type=str)
    parser.add_argument("--model_task", type=str)
    parser.add_argument("--timestep", type=str)
    parser.add_argument("--integration_mode", type=str)
    parser.add_argument("--transform", type=str)
    parser.add_argument("--scaling_method", type=str)
    parser.add_argument("--sample_size", type=float)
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
    parser.add_argument("--current_process_rate", type=str)
    parser.add_argument("--process_rate_name", type=str)
    parser.add_argument("--num_outputs", type=int)
    parser.add_argument("--threshold", type=float)
    args = parser.parse_args()
    set_seed(args.seed)

    if (
        args.process_rate.endswith("_pos")
        or args.process_rate.endswith("_neg")
        or args.process_rate.endswith("_wind")
        or args.process_rate.endswith("_avg")
        or args.process_rate.endswith("_thr")
    ):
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
        variables = (
            params["input_variables"]
            + [f"{var}_prev" for var in params["variables_previous_timestep"]]
            + [args.current_process_rate]
        )
    else:
        variables = params["input_variables"] + [args.current_process_rate]

    with open(
        f"{args.config_path}/config_{args.process_rate}.yml", "r"
    ) as f:
        model_params = yaml.safe_load(f)
    model_params = model_params[args.model_task][args.model]

    args.num_outputs = params["num_classes"] if args.model_task == "classification" else 1
    args.process_rate_name = params["full_name"]
    args.threshold = params["threshold"] if args.model_task == "classification" else None
    print(
        f"Num_outputs: {args.num_outputs}",
        f"Threshold: {args.threshold}", sep="\n"
        f"Model parameters: {model_params}"
    )

    X_train, y_train, mean, std, min_val, max_val, max_abs, tot_num = preprocessing(
        args,
        variables=variables,
        dataset="training",
        dates=["20220216", "20220415", "20220616", "20220819", "20221018", "20221216"],
        num_samples=args.sample_size
    )
    X_val, y_val, _, _, _, _, _, _ = preprocessing(
        args,
        variables=variables,
        dataset="validation",
        dates=["20220117", "20220315", "20220519", "20220717", "20220916", "20221117"],
        num_samples=tot_num * 0.1,
        mean=mean, std=std, min_val=min_val, max_val=max_val, max_abs=max_abs
    )
    X_test, y_test, _, _, _, _, _, _ = preprocessing(
        args,
        variables=variables,
        dataset="test",
        dates=["20230121", "20230223", "20230325", "20230423", "20230522", "20230623", "20230723"],
        num_samples=tot_num * 0.1,
        mean=mean, std=std, min_val=min_val, max_val=max_val, max_abs=max_abs
    )
    y_test = (
        np.exp(y_test)
        if args.transform == "log" and args.model_task == "regression"
        else y_test
    )

    # ----------Baseline Model---------- #
    baseline_model = BaselineModel(args)
    baseline_model.fit(X_train, y_train)
    y_pred_baseline = baseline_model.predict(X_test)
    compute_metrics(args, y_test, y_pred_baseline, filename_prefix="baseline")

    # ----------ML Models---------- #
    if args.model == "nn":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print("Using GPU: ", torch.cuda.is_available())
        model = NN(
            args,
            num_nodes=model_params["hyperparameters"]["num_nodes"],
            num_layers=model_params["hyperparameters"]["num_layers"],
            learning_rate=model_params["hyperparameters"]["learning_rate"],
            weight_decay=model_params["hyperparameters"]["weight_decay"],
            batch_size=model_params["hyperparameters"]["batch_size"],
            loss=model_params["hyperparameters"]["loss"],
            activation_function=model_params["hyperparameters"]["activation_function"],
            num_variables=X_train.shape[1],
            device=device,
        )
        model_path = f"{args.model_path}/{args.model}_{args.process_rate}.pt"
    elif args.model == "rf":
        model = RF(
            args,
            n_estimators=model_params["hyperparameters"]["n_estimators"],
            max_depth=model_params["hyperparameters"]["max_depth"],
            min_samples_split=model_params["hyperparameters"]["min_samples_split"],
            min_samples_leaf=model_params["hyperparameters"]["min_samples_leaf"],
            max_features=model_params["hyperparameters"]["max_features"],
            max_samples=model_params["hyperparameters"]["max_samples"],
        )
        model_path = f"{args.model_path}/{args.model}_{args.process_rate}.pt"
    elif args.model == "xgb":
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
        )
        model_path = f"{args.model_path}/{args.model}_{args.process_rate}.pt"

    if os.path.exists(model_path):
        model.load()
        print(f"Model loaded from {model_path}")
    else:
        print("Training model...")
        model.fit(X_train, y_train, X_val, y_val)

    y_pred = model.predict(X_test)
    compute_metrics(args, y_test, y_pred)
    if args.model_task == "classification":
        confusion_matrix_plot(args, y_test, y_pred)
    else:
        pdf_plot(args, y_test, y_pred)
        scatter_plot(args, y_test, y_pred)
        hexbin_scatter_plot(args, y_test, y_pred)


if __name__ == "__main__":
    main()
