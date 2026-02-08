import numpy as np
import random
import torch
import utils

import sys
import os
import yaml
import json

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        
def transform_features(args, mean, std, min_val, max_val, max_abs_val, X, direction="apply"):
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
    from models import RF, XGB, NN
    with open(f"{args.output_path}/configs/config_{args.process_rate}.yml", "r") as f:
        model_params = yaml.safe_load(f)
    model_params = model_params[model_task][model_type]
    
    if model_type == "nn":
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
            device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        )
    elif model_type == "rf":
        model = RF(
            args,
            n_estimators=model_params["hyperparameters"]["n_estimators"],
            max_depth=model_params["hyperparameters"]["max_depth"],
            min_samples_split=model_params["hyperparameters"]["min_samples_split"],
            min_samples_leaf=model_params["hyperparameters"]["min_samples_leaf"],
            max_features=model_params["hyperparameters"]["max_features"],
            max_samples=model_params["hyperparameters"]["max_samples"],
        )
    elif model_type == "xgb":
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
    model_path = f"{args.output_path}/saved_models/{model_task}/{model_type}_{args.process_rate}"
    if os.path.exists(model_path):
        model.load()
        print(f"Model loaded from {model_path}")
    else:
        print(f"{model_task.capitalize()} {model_type.upper()} model does not exist (yet).")
        sys.exit(1)
    return model.predict(X)
        
# TODO: needs: date_list -> args
def main():
    args = utils.get_args()

    set_seed(args.seed)

    import pandas as pd
    import xarray as xr

    #----------Settings---------- # TODO: find different description
    with open("config.json", "r") as f:
        params = json.load(f)
    params = params[args.process_rate]
    print(f"Process rate: {args.process_rate}, Parameters: {params}")
    if args.integration_mode == "acc":
        variables = params["input_variables"] + [f"{var}_prev" for var in params["variables_previous_timestep"]] + [args.process_rate]
    else:
        variables = params["input_variables"] + [args.process_rate]
    
    #----------Load and preprocess data----------
    filename = f"{args.output_path}/preprocessed_data/{args.model_task}/{args.process_rate}_combined_evaluation.npz"
    if not os.path.exists(f"{args.output_path}/preprocessed_data/{args.model_task}"):
        os.makedirs(f"{args.output_path}/preprocessed_data/{args.model_task}")
    # TODO: data_path is path to classification datasets
    if not os.path.exists(filename) and all(os.path.exists(f"{args.data_path}/{args.process_rate}_{date}_{args.integration_mode}_{args.timestep}.nc") for date in args.date_list):
        data = pd.concat(
            [xr.open_dataset(f"{args.data_path}/{args.process_rate}_{date}_{args.integration_mode}_{args.timestep}.nc").to_dataframe().reset_index(drop=True)[variables] for date in args.date_list],
        ).to_numpy()
        
        if args.process_rate == "d_qnc_sc":
            data[:, -1] = np.abs(data[:, -1])
            
        print(f"Total number of samples before sampling: {len(data[:, -1])}")
        sampling_indices = np.random.choice(len(data[:, -1]), size=int(args.num_samples), replace=False) # TODO: what to do about num samples
        data = data[sampling_indices]
            
        _, _, mean, std, min_val, max_val, max_abs_val = utils.preprocessing(args, variables=variables, dataset="training", dates=["20220216", "20220415", "20220616", "20220819", "20221018", "20221216"], num_samples=1e7, model_task="classification") 
        data[:, :-1] = transform_features(args, mean, std, min_val, max_val, max_abs_val, data[:, :-1], direction="apply")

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
        
    elif os.path.exists(filename) and all(os.path.exists(f"{args.data_path}/{args.process_rate}_{date}_{args.integration_mode}_{args.timestep}.nc") for date in args.date_list):
        data = np.load(filename)
        X = data["features"]
        y = data["labels"]
        y_class = data["labels_class"]
        data.close()
    else:
        raise FileNotFoundError(f"Data does not yet exist.")
        sys.exit(1)
        
    #----------Classification step----------
    df = pd.DataFrame(X, columns=[f"{var}" for var in variables[:-1]])
    df["true_values"] = y
    df["true_class"] = y_class
    df["predicted_class"] = ml_prediction(args, X, model_task="classification", model_type=params["classifier"])
    print(f"Dataframe after classification: \n{df}")
    
    if params["num_classes"] == 2: # 1: np.where(data[:, -1] > threshold; 0: np.where(data[:, -1] < threshold
        df_0 = df[df["predicted_class"] == 0]
        df_pos = df[df["predicted_class"] == 1]
    elif params["num_classes"] == 3: # 0: np.where(data[:, -1] < -threshold; 2: np.where(data[:, -1] > threshold; 1: values > -threshold and < threshold
        df_neg = df[df["predicted_class"] == 0]
        df_0 = df[df["predicted_class"] == 1]
        df_pos = df[df["predicted_class"] == 2]
    X_pos = df_pos[[f"{var}" for var in variables[:-1]]].to_numpy()
    y_pos = df_pos["true_values"].to_numpy()
    if params["num_classes"] == 3:
        X_neg = df_neg[[f"{var}" for var in variables[:-1]]].to_numpy()
        y_neg = df_neg["true_values"].to_numpy()
    # utils.compute_metrics(args, df["true_class"], df["predicted_class"], dataset) # TODO: dont know how to do this yet, problem with filename
    # TODO: maybe I need to restructure the preprocessing and metrics computation to be more versatile
    X_pos = transform_features(args, mean, std, min_val, max_val, max_abs_val, X_pos, direction="apply_inverse")
    if params["num_classes"] == 3:
        X_neg = transform_features(args, mean, std, min_val, max_val, max_abs_val, X_neg, direction="apply_inverse")
    
    #----------Regression step----------
    if params["num_classes"] == 2:
        _, _, mean, std, min_val, max_val, max_abs_val = utils.preprocessing(args, variables=variables, dataset="training", dates=["20220216", "20220415", "20220616", "20220819", "20221018", "20221216"], num_samples=1e7, model_task="regression") 
        X_pos = transform_features(args, mean, std, min_val, max_val, max_abs_val, X_pos, direction="apply")
        y_pred_pos = ml_prediction(args, X_pos, model_task="regression", model_type=params["regressor"])
        
        # TODO: compute metrics for positive class
        # TODO: create plots
        y_pred_final = np.concatenate((np.zeros(len(df_0)), y_pred_pos), axis=0)
        y_true_final = np.concatenate((df_0["true_values"].to_numpy(), y_pos), axis=0)
    elif params["num_classes"] == 3:
        # TODO: think about how to do this with two classes
        _, _, mean, std, min_val, max_val, max_abs_val = utils.preprocessing(args, variables=variables, dataset="training", dates=["20220216", "20220415", "20220616", "20220819", "20221018", "20221216"], num_samples=1e7, model_task="regression", process_rate=args.process_rate + "_pos") 
        X_pos = transform_features(args, mean, std, min_val, max_val, max_abs_val, X_pos, direction="apply")
        _, _, mean, std, min_val, max_val, max_abs_val = utils.preprocessing(args, variables=variables, dataset="training", dates=["20220216", "20220415", "20220616", "20220819", "20221018", "20221216"], num_samples=1e7, model_task="regression", process_rate=args.process_rate + "_neg") 
        X_neg = transform_features(args, mean, std, min_val, max_val, max_abs_val, X_neg, direction="apply")
        y_pred_pos = ml_prediction(args, X_pos, model_task="regression", model_type=params["regressor"])
        y_pred_neg = ml_prediction(args, X_neg, model_task="regression", model_type=params["regressor"])
        # TODO: compute metrics for positive and negative class
        y_pred_final = np.concatenate((y_pred_neg, np.zeros(len(df_0)), y_pred_pos), axis=0)
        y_true_final = np.concatenate((y_neg, df_0["true_values"].to_numpy(), y_pos), axis=0)
    
    print(f"Final true values: {y_true_final.shape} \n{y_true_final}")
    print(f"Final predicted values: {y_pred_final.shape} \n{y_pred_final}")
    
    #----------Histograms----------
    utils.histograms(args, y_true_final, filename_suffix="combined_evaluation_true_values")
    utils.histograms(args, y_pred_final, filename_suffix="combined_evaluation_predicted_values")
    
    #----------Conformal prediction----------
    # TODO: add conformal prediction here
        
if __name__ == "__main__":
    main()