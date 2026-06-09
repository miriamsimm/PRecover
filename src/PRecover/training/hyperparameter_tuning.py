# ------------------------------------PRecover: hyperparameter_tuning.py------------------------------------ #
# Author: Miriam Simm                                                                                        #
# Email: miriam.simm@kit.edu                                                                                 #
# Description: Random search hyperparameter tuning for ML models (NN, RF, XGB)                               #
# Implements re-starting from a partial log file and early-exit once a threshold validation score is reached #
# ---------------------------------------------------------------------------------------------------------- #

import argparse
import itertools
import json
import os
from pathlib import Path
import random
from joblib import Parallel, delayed
import numpy as np
import yaml
from PRecover.models import NN, RF, XGB
from PRecover.utils import compute_metrics, preprocessing, set_seed


def subsample(X, y):
    """ Helper function to supersample the data for faster hyperparameter tuning.
    Randomly selects 50% of the samples from the original data.
    """

    N = X.shape[0]
    remove_indices = np.random.choice(np.arange(N), size=N//2, replace=False)
    mask_remove = np.ones(N, dtype=bool)
    mask_remove[remove_indices] = False
    X = X[mask_remove]
    y = y[mask_remove]
    return X, y


def get_hyperparameters(args, num_combinations):
    """ Return list of hyperparameter combinations to test, either by loading from file or by generating a new list.
    """

    completed_dir = f"{args.tuning_path}/completed_runs"
    os.makedirs(completed_dir, exist_ok=True)

    list_tuning = f"{args.tuning_path}/hyperparameter_list_{args.process_rate}_{args.model_task}_{args.model}.json"
    list_completed = f"{completed_dir}/hyperparameter_list_{args.process_rate}_{args.model_task}_{args.model}.json"
    log_tuning = f"{args.tuning_path}/log_{args.process_rate}_{args.model_task}_{args.model}.jsonl"
    log_completed = f"{completed_dir}/log_{args.process_rate}_{args.model_task}_{args.model}.jsonl"

    if os.path.exists(list_tuning) or os.path.exists(list_completed):
        # Load completed runs from log file
        if os.path.exists(log_completed):
            with open(log_completed, "r") as f:
                completed_runs = [json.loads(line)["hyperparameters"] for line in f]
            with open(list_completed, "r") as f:
                hyperparameter_list = json.load(f)
        else:
            with open(list_tuning, "r") as f:
                hyperparameter_list = json.load(f)
            if os.path.exists(log_tuning):
                with open(log_tuning, "r") as f:
                    completed_runs = [json.loads(line)["hyperparameters"] for line in f]
            else:
                completed_runs = []

        if len(completed_runs) >= num_combinations:
            print(
                f"Found {len(completed_runs)} completed runs in log file."
                f"All {num_combinations} hyperparameter combinations already completed. No further tuning required."
            )
            remaining_combinations = 0
            # Store files to completed runs
            if not os.path.exists(log_completed) and os.path.exists(log_tuning):
                os.rename(log_tuning, log_completed)
            if not os.path.exists(list_completed) and os.path.exists(list_tuning):
                os.rename(list_tuning, list_completed)
        else:
            remaining_combinations = num_combinations - len(completed_runs)
            print(
                f"Found {len(completed_runs)} completed runs in log file. "
                f"Remaining hyperparameter combinations: {remaining_combinations}"
            )

        hyperparameter_list = [
            hyperparameter_combination for hyperparameter_combination in hyperparameter_list
            if hyperparameter_combination not in completed_runs
        ]
        if len(hyperparameter_list) > num_combinations:
            hyperparameter_list = random.sample(hyperparameter_list, num_combinations)
        print(f"Hyperparameter combinations left in list: {len(hyperparameter_list)}")

    else:
        # Generate new list
        remaining_combinations = num_combinations
        if args.model == "nn":
            num_nodes = [32, 64, 96, 128, 160, 192, 224, 256, 512]
            num_layers = [2, 3, 4, 5]
            learning_rate = [1e-3, 1e-4]
            weight_decay = [1e-4, 1e-5, 1e-6]
            batch_size = [32, 64, 96, 128, 160, 192, 224, 256]
            loss = (
                ["mse", "mae", "huber0.5", "huber1.0", "huber2.0"]
                if args.model_task == "regression"
                else ["cross_entropy"]
            )
            activation_function = (
                ["relu", "tanh"] if args.model_task == "regression" else ["relu"]
            )
            all_combinations = list(
                itertools.product(
                    num_nodes, num_layers, learning_rate, weight_decay, batch_size, loss, activation_function
                )
            )

            # Exclude memory-intensive combinations (see manuscript appendix)
            all_combinations = [c for c in all_combinations if not (c[0] >= 224 and c[4] < 128)]
            all_combinations = [c for c in all_combinations if not (c[0] >= 256 and c[1] >= 4 and c[4] == 32)]
            all_combinations = [c for c in all_combinations if not (c[0] == 512 and c[1] >= 3)]
            all_combinations = [c for c in all_combinations if not (c[0] <= 64 and c[1] <= 2 and c[3] == 1e-6)]
            hyperparameter_list = random.sample(all_combinations, num_combinations*3)

        elif args.model == "rf":
            all_combinations = list(
                itertools.product(
                    [50, 100, 150, 200, 250, 300, 400, 500],  # n_estimators
                    [10, 20, 30, 50, 70, 100],  # max_depth
                    [2, 3, 4, 5, 8, 10, 12, 15, 20, 30, 50],  # min_samples_split
                    [1, 2, 5, 7, 10],  # min_samples_leaf
                    ["sqrt", "log2", 0.25, 0.5, 0.75, 1.0],  # max_features
                    [0.5, 0.75, 1.0]  # max_samples,
                )
            )

            all_combinations = [c for c in all_combinations if not (c[0] >= 400 and c[1] == 100)]
            hyperparameter_list = random.sample(all_combinations, num_combinations)

        elif args.model == "xgb":
            all_combinations = list(
                itertools.product(
                    [150, 200, 250, 300, 400, 500],  # n_estimators
                    [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 20],  # max_depth
                    [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5],  # learning_rate
                    [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],  # gamma
                    [1, 2, 3, 4, 5],  # min_child_weight
                    [0.5, 0.6, 0.6, 0.7, 0.8, 0.9, 1.0],  # subsample
                    [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],  # colsample_bytree
                    [0.0, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 20.0],  # reg_alpha
                    [0.1, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 20.0],  # reg_lambda
                )
            )
            hyperparameter_list = random.sample(all_combinations, num_combinations)

        with open(list_tuning, "w") as f:
            json.dump(hyperparameter_list, f, indent=4)
    return hyperparameter_list, remaining_combinations


def train_model(args, hyperparameters, X_train, y_train, X_val, y_val):
    """ Train one hyperparameter combinations and log results.

    Parameters
    ----------
    args: command line arguments
    hyperparameters: List of hyperparameters for the model
    X_train: Training features
    y_train: Training labels
    X_val: Validation features
    y_val: Validation labels

    Returns
    ----------
    Trained model

    """

    print(f"Training model with hyperparameters: {hyperparameters}")

    if args.model == "nn":
        num_nodes, num_layers, learning_rate, weight_decay, batch_size, loss, activation_function = hyperparameters
        model = NN(
            args,
            num_nodes=num_nodes,
            num_layers=num_layers,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            batch_size=batch_size,
            loss=loss,
            activation_function=activation_function,
            num_variables=X_train.shape[1],
            device="cpu",
        )
    elif args.model == "rf":
        n_estimators, max_depth, min_samples_split, min_samples_leaf, max_features, max_samples = hyperparameters
        model = RF(
            args,
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            max_samples=max_samples,
        )
    elif args.model == "xgb":
        (n_estimators, max_depth, learning_rate, gamma, min_child_weight, subsample, colsample_bytree,
         reg_alpha, reg_lambda) = hyperparameters
        model = XGB(
            args,
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            gamma=gamma,
            min_child_weight=min_child_weight,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            reg_alpha=reg_alpha,
            reg_lambda=reg_lambda,
        )
    print(f"Training {args.model} model with hyperparameters: {hyperparameters}")
    model.fit(X_train, y_train, X_val, y_val, tuning=True)

    if args.model_task == "regression" and args.transform == "log":
        y_train = np.exp(y_train)
        y_val = np.exp(y_val)
    y_pred_train = model.predict(X_train)
    y_pred_val = model.predict(X_val)

    score_1_train, score_2_train = compute_metrics(
        args, y_train, y_pred_train, return_scores=True
    )
    score_1_val, score_2_val = compute_metrics(
        args, y_val, y_pred_val, return_scores=True
    )
    error_in_scores = (score_1_train == 0 and score_2_train == 0) or (
        score_1_val == 0.0 and score_2_val == 0.0
    )

    if args.model_task == "classification":
        result = {
            "hyperparameters": hyperparameters,
            "F1 (train)": score_1_train,
            "MCC (train)": score_2_train,
            "F1 (val)": score_1_val,
            "MCC (val)": score_2_val
        }
        if not error_in_scores:
            print(
                f"\nEvaluated {args.model.upper()} | {hyperparameters}\n"
                f"  Train: F1 = {score_1_train:.4f}, MCC = {score_2_train:.4f}\n"
                f"  Val:   F1 = {score_1_val:.4f}, MCC = {score_2_val:.4f}"
            )
    elif args.model_task == "regression":
        result = {
            "hyperparameters": hyperparameters,
            "RMSE (train)": score_1_train,
            "R2 (train)": score_2_train,
            "RMSE (val)": score_1_val,
            "R2 (val)": score_2_val
        }
        if not error_in_scores:
            print(
                f"\nEvaluated {args.model.upper()} | {hyperparameters}\n"
                f"  Train: RMSE = {score_1_train:.4f}, R² = {score_2_train:.4f}\n"
                f"  Val:   RMSE = {score_1_val:.4f}, R² = {score_2_val:.4f}"
            )

    if error_in_scores:
        print(
            f"\n Evaluated {args.model.upper()} | {hyperparameters} \n Error in computation of scores.",
            flush=True
        )

    with open(
        f"{args.tuning_path}/log_{args.process_rate}_{args.model_task}_{args.model}.jsonl", "a"
    ) as f:
        f.write(json.dumps(result) + "\n")

    del model


def main():
    """ Run random-search hyperparameter tuning and write the combinations to config file.

    Generates (or resumes) a random search over the hyperparameter grid, evaluates each combination on the validation
    set, and writes the best hyperparameters to a yaml file (one for each process rate).

    """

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
    parser.add_argument("--dataset_split", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--process_rate", type=str)
    parser.add_argument("--n_tasks", type=int)
    parser.add_argument("--config_path", type=str)
    parser.add_argument("--data_path", type=str)
    parser.add_argument("--output_path", type=str)
    parser.add_argument("--results_path", type=str)
    parser.add_argument("--tuning_path", type=str)
    parser.add_argument("--config", type=str)
    # Extra flags
    parser.add_argument("--current_process_rate", type=str)
    parser.add_argument("--process_rate_name", type=str)
    parser.add_argument("--num_outputs", type=int)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--finish_tuning", type=str)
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

    args.num_outputs = params["num_classes"] if args.model_task == "classification" else 1
    args.process_rate_name = params["full_name"]
    args.threshold = params["threshold"] if args.model_task == "classification" else None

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

    print(f"Subsampling data for faster hyperparameter tuning. Original number of samples: {X_train.shape[0]}.")
    X_train, y_train = subsample(X_train, y_train)
    X_val, y_val = subsample(X_val, y_val)
    print(f"Subsampled number of samples (train): {X_train.shape[0]}.")
    print(f"Subsampled number of samples (validation): {X_val.shape[0]}.")

    # Number of combinations: 50 for RF/NN, 300 for XGB (see paper appendix)
    num_combinations = 50 if args.model == "rf" or args.model == "nn" else 300
    hyperparameter_list, remaining_combinations = get_hyperparameters(args, num_combinations)

    if args.model == "nn":
        njobs = args.n_tasks if args.process_rate not in ("d_qx_riming", "d_qc_melt") else args.n_tasks//2
    elif args.model == "rf":
        njobs = 10
    elif args.model == "xgb":
        njobs = -1

    if remaining_combinations == 0 or args.finish_tuning == "True":
        print("No remaining hyperparameter combinations to test. Evaluate best result from log.")
    else:
        print(f"Remaining combinations: {remaining_combinations}, n_jobs: {njobs}")
        effective_jobs = min(njobs, remaining_combinations)
        Parallel(n_jobs=effective_jobs)(
            delayed(train_model)(
                args,
                hyperparameters=hyperparameters,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
            )
            for hyperparameters in hyperparameter_list
        )

    # ----------Read results and write best combination to yaml (config)--------- #
    log_tuning = (
        f"{args.tuning_path}/"
        f"log_{args.process_rate}_{args.model_task}_{args.model}.jsonl"
    )
    log_completed = (
        f"{args.tuning_path}/completed_runs/"
        f"log_{args.process_rate}_{args.model_task}_{args.model}.jsonl"
    )
    log_file = log_completed if os.path.exists(log_completed) else log_tuning
    if not os.path.exists(log_file):
        raise ValueError(f"No log file found for {args.process_rate}, {args.model_task}, {args.model}.")
    with open(log_file, "r") as f:
        results = [json.loads(line) for line in f]
    print(f"Number of results: {len(results)}")

    if args.model_task == "classification":
        key_1, key_2 = "F1 (val)", "MCC (val)"
        order_1, order_2 = True, True
    else:
        key_1, key_2 = "RMSE (val)", "R2 (val)"
        order_1, order_2 = False, True
    sorted_results_1 = sorted(results, key=lambda x: x[key_1], reverse=order_1)
    sorted_results_2 = sorted(results, key=lambda x: x[key_2], reverse=order_2)

    if args.model_task == "regression":
        for i in sorted_results_1:
            if i["RMSE (val)"] == 0.0:
                sorted_results_1.remove(i)

    print("==================================================")
    print("Worst models:")
    print("==================================================")
    for model in sorted_results_1[-10:]:
        print(f"Model hyperparameters: {model['hyperparameters']} \n {key_1} = {model[key_1]} \n")
    for model in sorted_results_2[-10:]:
        print(f"Model hyperparameters: {model['hyperparameters']} \n {key_2} = {model[key_2]} \n")
    print("==================================================")
    print("Best models:")
    print("==================================================")
    for model in sorted_results_1[:10]:
        print(f"Model hyperparameters: {model['hyperparameters']} \n {key_1} = {model[key_1]} \n")
    for model in sorted_results_2[:10]:
        print(f"Model hyperparameters: {model['hyperparameters']} \n {key_2} = {model[key_2]} \n")

    if args.model == "nn":
        hyperparameters = [
            "num_nodes", "num_layers", "learning_rate", "weight_decay", "batch_size", "loss", "activation_function"
            ]
    elif args.model == "rf":
        hyperparameters = [
            "n_estimators", "max_depth", "min_samples_split", "min_samples_leaf", "max_features", "max_samples"
        ]
    elif args.model == "xgb":
        hyperparameters = [
            "n_estimators", "max_depth", "learning_rate", "gamma", "min_child_weight",
            "subsample", "colsample_bytree", "reg_alpha", "reg_lambda"
        ]

    yaml_path = f"{args.config_path}/config_{args.process_rate}.yml"
    if os.path.exists(yaml_path):
        with open(yaml_path, "r") as f:
            try:
                yaml_file_content = yaml.safe_load(f) or {}
            except yaml.YAMLError:
                yaml_file_content = {}
    else:
        yaml_file_content = {}

    if args.model_task not in yaml_file_content:
        yaml_file_content[args.model_task] = {}
    if args.model not in yaml_file_content[args.model_task]:
        yaml_file_content[args.model_task][args.model] = {}
    yaml_file_content[args.model_task][args.model].update(
        {"Iterations": num_combinations, "Number of jobs": njobs}
    )
    yaml_file_content[args.model_task][args.model]["hyperparameters"] = {
        hyperparameters[i]: sorted_results_1[0]["hyperparameters"][i]
        for i in range(len(hyperparameters))
    }
    with open(yaml_path, "w") as f:
        yaml.safe_dump(yaml_file_content, f, sort_keys=False)

    list_tuning = (
        f"{args.tuning_path}/"
        f"hyperparameter_list_{args.process_rate}_{args.model_task}_{args.model}.json"
    )
    list_completed = (
        f"{args.tuning_path}/completed_runs/"
        f"hyperparameter_list_{args.process_rate}_{args.model_task}_{args.model}.json"
    )

    if not os.path.exists(list_completed) and os.path.exists(list_tuning):
        os.rename(
            list_tuning,
            list_completed
        )
    if not os.path.exists(log_completed) and os.path.exists(log_tuning):
        os.rename(
            log_tuning,
            log_completed
        )


if __name__ == "__main__":
    main()
