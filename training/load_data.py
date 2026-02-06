import numpy as np
import dask
import random
import utils

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
      
def _preprocess(x, height_bounds, selected_variables):
    if height_bounds is not None:
        return x.sel(height=slice(*height_bounds))[selected_variables]
    else:
        return x[selected_variables]
        
def main():
    args = utils.get_args()

    set_seed(args.seed)
        
    import os
    from os.path import join
    import json
    import xarray as xr
        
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
    if args.integration_mode == "acc":
        variables = params["input_variables"] + [f"{var}_prev" for var in params["variables_previous_timestep"]] + [args.current_process_rate]
    elif args.integration_mode == "inst":
        variables = params["input_variables"] + [args.current_process_rate]

    level_bound = params.get("level_bound", 0)
    if args.date == "20200903": # MS
        if level_bound == 15 or level_bound == 9:
            level_bound -= 3
        else:
            level_bound = 21
    dom = "DOM02" if args.date == "20180307" else "DOM01"
        
    height_bounds = (level_bound, None) if level_bound != 0 else None
    data_X = xr.open_mfdataset(join(args.data_path + '/icon_run_' + args.date + '_' + args.integration_mode + '_' + args.timestep + '/' + f'NWP_LAM_' + dom + '_' + args.date + '*Z.nc'), 
                               combine='by_coords', 
                               preprocess=lambda x: _preprocess(x, height_bounds=height_bounds, selected_variables=params["input_variables"]),
                               data_vars='minimal', 
                               coords='minimal', # see Xarray note: https://docs.xarray.dev/en/stable/user-guide/io.html#reading-multi-file-datasets
                               compat='override',
                               chunks='auto', 
                               parallel=True
                               )
    data_y = xr.open_mfdataset(join(args.data_path + '/icon_run_' + args.date + '_' + args.integration_mode + '_' + args.timestep + '/' + f'NWP_LAM_' + dom + '_' + args.date + '*_rates.nc'), 
                               combine='by_coords', 
                               preprocess=lambda x: _preprocess(x, height_bounds=height_bounds, selected_variables=args.current_process_rate),
                               data_vars='minimal', 
                               coords='minimal', # see Xarray note: https://docs.xarray.dev/en/stable/user-guide/io.html#reading-multi-file-datasets
                               compat='override',
                               chunks='auto', 
                               parallel=True
                               )
    if args.process_rate.endswith("_wind"):
        data_X = data_X.sel(height_2=slice(level_bound,66))
        data_X["w"] = data_X["w"].shift(height_2=-1)
        data_X = data_X.assign(w=data_X["w"].rename({"height_2": "height"}))
        data_X = data_X.drop_dims("height_2")
    if args.integration_mode == "acc":
        for var_previous_timestep in params["variables_previous_timestep"]:
            data_X[f"{var_previous_timestep}_prev"] = data_X[var_previous_timestep].shift(time=1) # add previous timestep
    if args.process_rate.endswith("_avg"):
        data_y[args.current_process_rate] = data_y[args.current_process_rate]/np.float32(data_X["time"].diff("time").mean().values/np.timedelta64(1, 's'))
    dataset = xr.merge([data_X, data_y])
    data_X.close()
    data_y.close()
    
    if args.integration_mode == "acc":
        dataset = dataset.isel(time = slice(1, None))
    print(f"Dataset, {args.date}: \n{dataset}")
    
    if args.date not in ("20180307", "20200903"):
        with open("config_bounds.json", "r") as f:
            config_bounds = json.load(f)
        time_bounds = config_bounds[args.date]
        time_bounds = [tuple(bounds) for bounds in time_bounds] # convert list of lists to list of tuples
        time_bounds = [dataset.sel(time = slice(*time_bounds)) for time_bounds in time_bounds]
        dataset = xr.concat(time_bounds, dim="time")
    dataset = dataset.chunk({"time": "auto", "height": -1, "ncells": -1}).unify_chunks()
    dataset = dataset.to_dask_dataframe(dim_order = ["time", "ncells", "height"])
    dataset = dataset[[f'{variable}' for variable in variables]]
    
    threshold = params["threshold"]
    if args.process_rate.endswith("_thr"):
        threshold = threshold*(np.float32(data_X["time"].diff("time").mean().values/np.timedelta64(1, 's'))/20.0)
        print(f"Using threshold for process rate {args.current_process_rate}: {threshold}")

    if args.model_task == "regression":
        if args.process_rate in ["d_qnc_sc", "d_qnr_sc_neg", "d_qi_dep_neg", "d_qs_dep_neg", "d_qg_dep_neg", "d_qh_dep_neg"]:
            dataset = dataset[dataset[args.current_process_rate] < -threshold]
        else:
            dataset = dataset[dataset[args.current_process_rate] > threshold]
    
    if args.timestep != "30min" and args.timestep != "60min":
        dataset = dataset.sample(frac=args.sample_fraction, random_state=args.seed)
    print(f"Dataset size: {len(dataset)}")
    
    data_dict = {}
    qx = [var for var in ["qc", "qr", "qi", "qs", "qg", "qh"] if var in variables]
    qx_prev = [var for var in ["qc_prev", "qr_prev", "qi_prev", "qs_prev", "qg_prev", "qh_prev"] if var in variables]
    # if args.process_rate in ["d_qi_hom", "d_qi_homhet", "d_qc_melt", "d_qi_hom_wind", "d_qi_homhet_wind", "d_qc_melt_wind"]: # MS 
    #     threshold_qx = 1e-15
    # else: # TODO: test to remove this
    threshold_qx = 1e-12
    all_values_where_pr_gt_thr = 0.0 # all values where process rate is above threshold
    all_values_where_pr_gt_thr_and_qxandqxprev_lt_thr = 0.0 # all values where process rate is above threshold and qx and qx_prev are below threshold
    len_subset = 0.0

    if args.timestep != "30min" and args.timestep != "60min":
        dataset = dataset.repartition(npartitions = dataset.npartitions//10)
    num_partitions = dataset.npartitions # sometimes the repartioning is not exact
    print(f"Number of partitions: {num_partitions}")
    for partition_index in range(num_partitions):
        subset = dataset.partitions[partition_index:partition_index + 1]
        subset = subset.compute()
        if args.model_task == "classification":
            all_values_where_pr_gt_thr += len(subset[np.abs(subset[args.current_process_rate]) > threshold])
            all_values_where_pr_gt_thr_and_qxandqxprev_lt_thr += len(subset[(np.abs(subset[args.current_process_rate]) > threshold) & (np.sum(np.abs(subset[[f"{var}" for var in qx]]), axis=1) <= threshold_qx) & (np.sum(np.abs(subset[[f"{var}" for var in qx_prev]]), axis=1) <= threshold_qx)])
            len_subset += len(subset)
        subset = subset[(np.sum(np.abs(subset[[f"{var}" for var in qx]]), axis=1) > threshold_qx) | (np.sum(np.abs(subset[[f"{var}" for var in qx_prev]]), axis=1) > threshold_qx)]  
        data_dict[f"{partition_index}"] = subset.to_xarray()
        del subset
    
    data = xr.concat([data_dict[f"{partition_index}"] for partition_index in range(num_partitions)], dim="index")
    data.to_netcdf(f"{args.output_path}/{args.process_rate}_{args.date}_{args.integration_mode}_{args.timestep}.nc", engine="netcdf4")
    
    # TODO: deal with this later: Path to output folder
    # if args.model_task == "classification" and args.date not in ("20180307", "20200903"):
    #     if not os.path.exists(f"{args.results_dir}/check_inputs"):
    #         os.makedirs(f"{args.results_dir}/check_inputs")
    #     with open(f"{args.results_dir}/check_inputs/{args.process_rate}_gt_thr_{args.integration_mode}.txt", "a") as f:
    #         f.write(f"{args.date}: {all_values_where_pr_gt_thr}\n")
    #     with open(f"{args.results_dir}/check_inputs/{args.process_rate}_len_subset_{args.integration_mode}.txt", "a") as f:
    #         f.write(f"{args.date}: {len_subset} \n")
    #     with open(f"{args.results_dir}/check_inputs/{args.process_rate}_discarded_values_{args.integration_mode}.txt", "a") as f:
    #         f.write(f"{args.date}: {all_values_where_pr_gt_thr_and_qxandqxprev_lt_thr}\n")
    #     with open(f"{args.results_dir}/check_inputs/{args.process_rate}_percentage_of_dv_{args.integration_mode}.txt", "a") as f:
    #         f.write(f"{args.date}: {(all_values_where_pr_gt_thr_and_qxandqxprev_lt_thr/all_values_where_pr_gt_thr)*100:.5f}% \n")
    print(f"Generated dataset: {args.output_path}/{args.process_rate}_{args.date}_{args.integration_mode}_{args.timestep}.nc")

if __name__ == "__main__":
    #================================================================================
    # Initialize Dask
    #================================================================================
    import os
    import sys
    import time
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    import dask
    from dask.distributed import Client
    from dask_mpi import initialize
    
    print(f"MPI rank {rank} process started.")
    
    tmpdir = os.getenv("TMPDIR")
    dask.config.set({"array.slicing.split_large_chunks": False})
    dask.config.set({"temporary-directory": tmpdir})
    initialize(local_directory=tmpdir)
    print(f"Dask temporary directory: {dask.config.get('temporary-directory')}")
    
    if rank == 1:
        try:
            print(f"Rank {rank} is initializing Dask client:")
            with Client() as client:
                print(f"Dask client initialized on rank {rank}: {client}")
                main()
                client.shutdown()
            print(f"Dask client closed on rank {rank}.")
            sys.exit(0)
        except Exception as e:
            print(f"[Rank {rank}]: Error {e}")
            sys.exit(1)
    else:
        time.sleep(2)
        sys.exit(0)