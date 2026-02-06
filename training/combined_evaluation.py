import numpy as np
import random
import torch
import utils

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        
# needs: date_list
def load_data(args):
    import os
    import pandas as pd
    import xarray as xr
    
    filename = f"{args.output_path}/preprocessed_data/{args.model_task}/{args.process_rate}_combined_evaluation.npz"
    
    if not os.path.exists(f"{args.output_path}/preprocessed_data/{args.model_task}"):
        os.makedirs(f"{args.output_path}/preprocessed_data/{args.model_task}")
        
    # TODO: data_path is path to classification datasets
    if not os.path.exists(filename) and all(os.path.exists(f"{args.data_path}/{args.process_rate}_{date}_{args.integration_mode}_{args.timestep}.npz") for date in date_list):
        data = pd.concat(
            [xr.open_dataset(f"{args.data_path}/{args.process_rate}_{date}_{args.integration_mode}_{args.timestep}.npz").to_dataframe().reset_index(drop=True)[variables] for date in date_list],
        )
        
def main():
    args = utils.get_args()

    set_seed(args.seed)
    
    import os
    import yaml
    import json
    
    if args.process_rate.endswith("_pos") or args.process_rate.endswith("_neg") or args.process_rate.endswith("_wind") or args.process_rate.endswith("_avg") or args.process_rate.endswith("_thr"): # special cases
        args.current_process_rate = args.process_rate.rsplit("_", 1)[0] 
    else: 
        args.current_process_rate = args.process_rate
    
    with open("config.json", "r") as f:
        params = json.load(f)
    if args.process_rate.endswith("_wind"):
        params = params[args.process_rate]
    else:
        params = params[args.current_process_rate]
    print(f"Process rate: {args.current_process_rate}, Parameters: {params}")
    if args.integration_mode == "acc":
        variables = params["input_variables"] + [f"{var}_prev" for var in params["variables_previous_timestep"]] + [args.current_process_rate]
    else:
        variables = params["input_variables"] + [args.current_process_rate]
    
if __name__ == "__main__":
    main()