
# PEP8
# Standard library imports
import itertools
import json
import os
from pathlib import Path
import random
# Related third party imports
from joblib import Parallel, delayed
import numpy as np
import yaml
# Local application/library specific imports
from PRecover.models import NN, RF, XGB
from PRecover.utils import compute_metrics, get_args, preprocessing, set_seed


# TODO: tune threshold classification
def get_hyperparameters(args, num_combinations):
    os.makedirs(f"{args.output_path}/tuning/{args.model_task}/completed_runs", exist_ok=True)

    if os.path.exists(
        f"{args.output_path}/tuning/{args.model_task}/hyperparameter_list_{args.process_rate}_{args.model_task}_{args.model}.json"
        ) or os.path.exists(
            f"{args.output_path}/tuning/{args.model_task}/completed_runs/hyperparameter_list_{args.process_rate}_{args.model_task}_{args.model}.json"
    ):
        if os.path.exists(
            f"{args.output_path}/tuning/{args.model_task}/completed_runs/log_{args.process_rate}_{args.model_task}_{args.model}.jsonl"
        ):
            with open(
                f"{args.output_path}/tuning/{args.model_task}/completed_runs/log_{args.process_rate}_{args.model_task}_{args.model}.jsonl", "r"
            ) as f:
                completed_runs = [json.loads(line)["hyperparameters"] for line in f]
            with open(
                f"{args.output_path}/tuning/{args.model_task}/completed_runs/hyperparameter_list_{args.process_rate}_{args.model_task}_{args.model}.json", "r"
            ) as f:
                hyperparameter_list = json.load(f)
        else:
            with open(
                f"{args.output_path}/tuning/{args.model_task}/hyperparameter_list_{args.process_rate}_{args.model_task}_{args.model}.json", "r"
            ) as f:
                hyperparameter_list = json.load(f)
            if os.path.exists(
                f"{args.output_path}/tuning/{args.model_task}/log_{args.process_rate}_{args.model_task}_{args.model}.jsonl"
            ):
                with open(
                    f"{args.output_path}/tuning/{args.model_task}/log_{args.process_rate}_{args.model_task}_{args.model}.jsonl", "r"
                ) as f:
                    completed_runs = [json.loads(line)["hyperparameters"] for line in f]
            else:
                completed_runs = []
        if len(completed_runs) >= num_combinations:
            print(f"Found {len(completed_runs)} completed runs in log file.")
            print(f"All {num_combinations} hyperparameter combinations already completed. No further tuning required.")
            remaining_combinations = 0
            if not os.path.exists(f"{args.output_path}/tuning/{args.model_task}/completed_runs/log_{args.process_rate}_{args.model_task}_{args.model}.jsonl") \
                    and os.path.exists(f"{args.output_path}/tuning/{args.model_task}/log_{args.process_rate}_{args.model_task}_{args.model}.jsonl"):
                os.rename(
                    f"{args.output_path}/tuning/{args.model_task}/log_{args.process_rate}_{args.model_task}_{args.model}.jsonl",
                    f"{args.output_path}/tuning/{args.model_task}/completed_runs/log_{args.process_rate}_{args.model_task}_{args.model}.jsonl"
                )
            if not os.path.exists(f"{args.output_path}/tuning/{args.model_task}/completed_runs/hyperparameter_list_{args.process_rate}_{args.model_task}_{args.model}.json") \
                    and os.path.exists(f"{args.output_path}/tuning/{args.model_task}/hyperparameter_list_{args.process_rate}_{args.model_task}_{args.model}.json"):
                os.rename(
                    f"{args.output_path}/tuning/{args.model_task}/hyperparameter_list_{args.process_rate}_{args.model_task}_{args.model}.json",
                    f"{args.output_path}/tuning/{args.model_task}/completed_runs/hyperparameter_list_{args.process_rate}_{args.model_task}_{args.model}.json"
                )
        else:
            remaining_combinations = num_combinations - len(completed_runs)
            print(f"Found {len(completed_runs)} completed runs in log file.")
            print(f"Remaining hyperparameter combinations: {remaining_combinations}")
        hyperparameter_list = [
            hyperparameter_combination for hyperparameter_combination in hyperparameter_list
            if hyperparameter_combination not in completed_runs
        ]
        if len(hyperparameter_list) > num_combinations:
            hyperparameter_list = random.sample(hyperparameter_list, num_combinations)
        print(f"Loaded {len(hyperparameter_list)} hyperparameter combinations from file.")
        print(f"Remaining hyperparameter combinations in list: {len(hyperparameter_list)}")
    else:
        remaining_combinations = num_combinations
        if args.model == "nn":
            num_nodes = [32, 64, 96, 128, 160, 192, 224, 256, 512]
            num_layers = [2, 3, 4, 5]
            learning_rate = [1e-3, 1e-4]
            weight_decay = [1e-4, 1e-5, 1e-6]
            batch_size = [32, 64, 96, 128, 160, 192, 224, 256]
            loss = ["mse", "mae", "huber0.5", "huber1.0", "huber2.0"] if args.model_task == "regression" else ["cross_entropy"]
            activation_function = ["relu", "tanh"] if args.model_task == "regression" else ["relu"]
            hyperparameters = [
                num_nodes, num_layers, learning_rate, weight_decay, batch_size, loss, activation_function
            ]
            hyperparameter_list = list(itertools.product(*hyperparameters))
            hyperparameter_list = [item for item in hyperparameter_list if not (item[0] >= 224 and item[4] < 128)]
            hyperparameter_list = [
                item for item in hyperparameter_list if not (item[0] >= 256 and item[1] >= 4 and item[4] == 32)
            ]
            hyperparameter_list = [item for item in hyperparameter_list if not (item[0] == 512 and item[1] >= 3)]
            hyperparameter_list = [
                item for item in hyperparameter_list if not (item[0] <= 64 and item[1] <= 2 and item[3] == 1e-6)
            ]
            hyperparameter_list = random.sample(hyperparameter_list, num_combinations*3)
        elif args.model == "rf":
            n_estimators = [50, 100, 150, 200, 250, 300, 400, 500]
            max_depth = [10, 20, 30, 50, 70, 100]
            min_samples_split = [2, 3, 4, 5, 8, 10, 12, 15, 20, 30, 50]
            min_samples_leaf = [1, 2, 5, 7, 10]
            max_features = ["sqrt", "log2", 0.25, 0.5, 0.75, 1.0]
            max_samples = [0.5, 0.75, 1.0]
            hyperparameters = [
                n_estimators, max_depth, min_samples_split, min_samples_leaf, max_features, max_samples
            ]
            hyperparameter_list = list(itertools.product(*hyperparameters))
            hyperparameter_list = [item for item in hyperparameter_list if not (item[0] >= 400 and item[1] == 100)]
            hyperparameter_list = random.sample(hyperparameter_list, num_combinations)
        elif args.model == "xgb":
            n_estimators = [150, 200, 250, 300, 400, 500]
            max_depth = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 20]
            learning_rate = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]
            gamma = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
            min_child_weight = [1, 2, 3, 4, 5]
            subsample = [0.5, 0.6, 0.6, 0.7, 0.8, 0.9, 1.0]
            colsample_bytree = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
            reg_alpha = [0.0, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 20.0]
            reg_lambda = [0.1, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 20.0]

            hyperparameters = [
                n_estimators, max_depth, learning_rate, gamma, min_child_weight,
                subsample, colsample_bytree, reg_lambda, reg_alpha
            ]
            hyperparameter_list = list(itertools.product(*hyperparameters))
            hyperparameter_list = random.sample(hyperparameter_list, num_combinations)

        with open(
            f"{args.output_path}/tuning/{args.model_task}/hyperparameter_list_{args.process_rate}_{args.model_task}_{args.model}.json", "w"
        ) as f:
            json.dump(hyperparameter_list, f, indent=4)
    return hyperparameter_list, remaining_combinations


def train_model(args, hyperparameters, X_train, y_train, X_val, y_val):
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
        n_estimators, max_depth, learning_rate, gamma, min_child_weight, subsample, colsample_bytree, reg_alpha, reg_lambda = hyperparameters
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

    score_1_train, score_2_train = compute_metrics(args, y_train, y_pred_train, return_scores=True)
    score_1_val, score_2_val = compute_metrics(args, y_val, y_pred_val, return_scores=True)
    error_in_scores = (score_1_train == 0 and score_2_train == 0) or (score_1_val == 0.0 and score_2_val == 0.0)
    if error_in_scores:
        print(
            f"\n Evaluated {args.model.upper()} model with hyperparameters {hyperparameters} \n Error in computation of scores.",
            flush=True
        )
    else:
        if args.model_task == "classification":
            print(
                f"\n Evaluated model {args.model} with hyperparameters {hyperparameters} \n Train: F1 = {score_1_train}, MCC = {score_2_train} \n Val: F1 = {score_1_val}, MCC = {score_2_val} \n",
                flush=True
            )
        else:
            print(
                f"\n Evaluated model with hyperparameters {hyperparameters} \n Train: RMSE = {score_1_train}, R² = {score_2_train} \n Val: RMSE = {score_1_val}, R² = {score_2_val} \n",
                flush=True
            )
    del model

    if args.model_task == "classification":
        result = {
            "hyperparameters": hyperparameters,
            "F1 (train)": score_1_train,
            "MCC (train)": score_2_train,
            "F1 (val)": score_1_val,
            "MCC (val)": score_2_val
        }
    elif args.model_task == "regression":
        result = {
            "hyperparameters": hyperparameters,
            "RMSE (train)": score_1_train,
            "R2 (train)": score_2_train,
            "RMSE (val)": score_1_val,
            "R2 (val)": score_2_val
        }

    with open(
        f"{args.output_path}/tuning/{args.model_task}/log_{args.process_rate}_{args.model_task}_{args.model}.jsonl", "a"
    ) as f:
        f.write(json.dumps(result) + "\n")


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
    with open(config_path, "r") as f:
        params = json.load(f)
    if args.process_rate.endswith("_wind"):
        params = params[args.process_rate]
    else:
        params = params[args.current_process_rate]
    print(f"Process rate: {args.current_process_rate}, Parameters: {params}")
    if args.integration_mode == "acc":
        variables = params["input_variables"]
        + [f"{var}_prev" for var in params["variables_previous_timestep"]]
        + [args.current_process_rate]
    else:
        variables = params["input_variables"] + [args.current_process_rate]

    # ----------Add arguments----------
    args.num_outputs = params["num_classes"] if args.model_task == "classification" else 1
    args.process_rate_name = params["full_name"]
    args.threshold = params["threshold"] if args.model_task == "classification" else None
    print(
        f"Using process rate name: {args.process_rate_name}",
        f"num_outputs: {args.num_outputs}",
        f"threshold: {args.threshold}",
        sep="\n"
    )

    X_train, y_train, mean, std, min_val, max_val, max_abs_val = preprocessing(
        args,
        variables=variables,
        dataset="training",
        dates=["20220216", "20220415", "20220616", "20220819", "20221018", "20221216"],
        num_samples=args.sample_size
    )
    X_val, y_val, _, _, _, _, _ = preprocessing(
        args,
        variables=variables,
        dataset="validation",
        dates=["20220117", "20220315", "20220519", "20220717", "20220916", "20221117"],
        num_samples=1.25e6,
        mean=mean, std=std, min_val=min_val, max_val=max_val, max_abs_val=max_abs_val
    )

    # TODO: include subsampling?
    num_combinations = 50 if args.model == "rf" or args.model == "nn" else 300
    hyperparameter_list, remaining_combinations = get_hyperparameters(args, num_combinations)
    if args.model == "nn":
        njobs = args.n_tasks if args.process_rate not in ("d_qx_riming", "d_qc_melt") else args.n_tasks//2
    elif args.model == "rf":
        njobs = 10
    elif args.model == "xgb":
        njobs = -1

    if remaining_combinations == 0 or args.finish_tuning:
        print("No remaining hyperparameter combinations to test. Evaluate best combination from previous runs.")
    else:
        print(f"Number of remaining hyperparameter combinations: {remaining_combinations}")
        print(f"Number of jobs: {njobs}")
        if remaining_combinations < njobs:
            njobs = remaining_combinations
            print(f"Number of jobs: {njobs}")
        Parallel(n_jobs=njobs)(
            delayed(train_model)(
                args, hyperparameters=hyperparameters, X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val
            )
            for hyperparameters in hyperparameter_list
        )

    if os.path.exists(
        f"{args.output_path}/tuning/{args.model_task}/completed_runs/log_{args.process_rate}_{args.model_task}_{args.model}.jsonl"
    ):
        with open(
            f"{args.output_path}/tuning/{args.model_task}/completed_runs/log_{args.process_rate}_{args.model_task}_{args.model}.jsonl", "r"
        ) as f:
            results = [json.loads(line) for line in f]
    elif os.path.exists(
        f"{args.output_path}/tuning/{args.model_task}/log_{args.process_rate}_{args.model_task}_{args.model}.jsonl"
    ):
        with open(
            f"{args.output_path}/tuning/{args.model_task}/log_{args.process_rate}_{args.model_task}_{args.model}.jsonl", "r"
        ) as f:
            results = [json.loads(line) for line in f]
    else:
        raise ValueError(f"No log file found for {args.process_rate}, {args.model_task}, {args.model}.")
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
            if i["RMSE (val)"] == 0.0:  # or i["R2 (val)"] == 0.0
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

    if os.path.exists(f"{args.output_path}/configs/config_{args.process_rate}.yml"):
        with open(f"{args.output_path}/configs/config_{args.process_rate}.yml", "r") as f:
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
    yaml_file_content[args.model_task][args.model].update({"Iterations": num_combinations, "Number of jobs": njobs})
    yaml_file_content[args.model_task][args.model]["hyperparameters"] = {hyperparameters[i]: sorted_results_1[0]['hyperparameters'][i] for i in range(len(hyperparameters))}
    with open(f"{args.output_path}/configs/config_{args.process_rate}.yml", "w") as f:
        yaml.safe_dump(yaml_file_content, f, sort_keys=False)

    if not os.path.exists(
        f"{args.output_path}/tuning/{args.model_task}/completed_runs/hyperparameter_list_{args.process_rate}_{args.model_task}_{args.model}.json"
    ):
        os.rename(
            f"{args.output_path}/tuning/{args.model_task}/hyperparameter_list_{args.process_rate}_{args.model_task}_{args.model}.json",
            f"{args.output_path}/tuning/{args.model_task}/completed_runs/hyperparameter_list_{args.process_rate}_{args.model_task}_{args.model}.json"
        )
    if not os.path.exists(
        f"{args.output_path}/tuning/{args.model_task}/completed_runs/log_{args.process_rate}_{args.model_task}_{args.model}.jsonl"
    ):
        os.rename(
            f"{args.output_path}/tuning/{args.model_task}/log_{args.process_rate}_{args.model_task}_{args.model}.jsonl",
            f"{args.output_path}/tuning/{args.model_task}/completed_runs/log_{args.process_rate}_{args.model_task}_{args.model}.jsonl"
        )


if __name__ == "__main__":
    main()
