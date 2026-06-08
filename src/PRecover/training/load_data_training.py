# -------------------------------PRecover: load_data_training.py-------------------------------- #
# Author: Miriam Simm                                                                            #
# Email: miriam.simm@kit.edu                                                                     #
# Description: : MPI/Dask-parallel data preparation for training and evaluation                  #
# Reads ICON NetCDF output → filters grid points → writes one .nc file per process rate and date #
# ---------------------------------------------------------------------------------------------- #

import argparse
import json
import os
from pathlib import Path
import sys
import time
import dask
from dask.distributed import Client
from dask_mpi import initialize
from mpi4py import MPI
import numpy as np
import xarray as xr
from PRecover.utils import set_seed

comm = MPI.COMM_WORLD
rank = comm.Get_rank()


def preprocess(x, height_bounds, selected_variables):
    """ Select variables and height levels, used in xr.open_mfdataset().
    """

    if height_bounds is not None:
        return x.sel(height=slice(*height_bounds))[selected_variables]
    else:
        return x[selected_variables]


def main():
    # ---------------Argument parsing--------------- #
    parser = argparse.ArgumentParser()
    # Runscript flags
    parser.add_argument("--model_task", type=str)
    parser.add_argument("--timestep", type=str)
    parser.add_argument("--integration_mode", type=str)
    parser.add_argument("--sample_fraction", type=float)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--date", type=str)
    parser.add_argument("--domain", type=str, default="icond2")
    parser.add_argument("--process_rate", type=str)
    parser.add_argument("--data_path", type=str)
    parser.add_argument("--icon_input_path", type=str)
    parser.add_argument("--config", type=str)
    # Extra flags
    parser.add_argument("--current_process_rate", type=str)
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
    with open(config_path, "r") as f:
        params = json.load(f)
    if args.process_rate.endswith("_wind"):
        params = params[args.process_rate]
    else:
        params = params[args.current_process_rate]

    if args.model_task == "recalculation":
        if args.process_rate == "d_qr_rf":
            variables = params["input_variables"] + ["rho"]
        elif args.process_rate == "d_qr_melt":
            variables = params["input_variables"] + ["qni", "qi"]
        elif args.process_rate == "d_qi_dep":
            variables = params["input_variables"] + ["qns", "qs", "qng", "qg", "qnh", "qh"]
        else:
            variables = params["input_variables"]
        input_variables = variables
        variables = input_variables + [args.process_rate]
    else:
        input_variables = params["input_variables"]
        if args.integration_mode == "acc":
            variables = (
                input_variables
                + [f"{var}_prev" for var in params["variables_previous_timestep"]]
                + [args.current_process_rate]
            )
        elif args.integration_mode == "inst":
            variables = input_variables + [args.current_process_rate]

    level_bound = params.get("level_bound", 0)
    if args.domain == "mosaic":
        level_bound = (level_bound - 3) if level_bound in (15, 9) else 21
    dom = "DOM02" if args.domain == "icepop" else "DOM01"
    height_bounds = (level_bound, None) if level_bound != 0 else None

    data_X = xr.open_mfdataset(
        (
            f"{args.icon_input_path}/icon_run_{args.date}_{args.integration_mode}_{args.timestep}/"
            f"NWP_LAM_{dom}_{args.date}*Z.nc"
        ),
        combine='by_coords',
        preprocess=lambda x: preprocess(
            x, height_bounds=height_bounds, selected_variables=input_variables
        ),
        data_vars='minimal',
        coords='minimal',
        compat='override',
        chunks='auto',
        parallel=True
    )
    data_y = xr.open_mfdataset(
        (
            f"{args.icon_input_path}/icon_run_{args.date}_{args.integration_mode}_{args.timestep}/"
            f"NWP_LAM_{dom}_{args.date}*_rates.nc"
        ),
        combine='by_coords',
        preprocess=lambda x: preprocess(
            x, height_bounds=height_bounds, selected_variables=args.current_process_rate
        ),
        data_vars='minimal',
        coords='minimal',
        compat='override',
        chunks='auto',
        parallel=True
    )

    # Special case: include wind fields
    if args.process_rate.endswith("_wind"):
        data_X = data_X.sel(height_2=slice(level_bound, 66))
        data_X["w"] = data_X["w"].shift(height_2=-1)
        data_X = data_X.assign(w=data_X["w"].rename({"height_2": "height"}))
        data_X = data_X.drop_dims("height_2")

    # Include previous timestep variables for accumulated process rates
    if args.integration_mode == "acc":
        for var_previous_timestep in params["variables_previous_timestep"]:
            data_X[f"{var_previous_timestep}_prev"] = data_X[var_previous_timestep].shift(time=1)

    # Special case: convert accumulated process rates to average rates
    if args.process_rate.endswith("_avg"):
        data_y[args.current_process_rate] = data_y[args.current_process_rate] \
            / np.float32(data_X["time"].diff("time").mean().values/np.timedelta64(1, 's'))

    dataset = xr.merge([data_X, data_y])
    data_X.close()
    data_y.close()

    if args.integration_mode == "acc":
        dataset = dataset.isel(time=slice(1, None))
    print(f"Dataset, {args.date}: \n{dataset}")

    # Apply time-bounds filter (all dates except dates of case studies)
    if args.date not in ("20180307", "20200903"):
        config_bounds_path = Path(args.config).parent / "config_bounds.json"
        with open(config_bounds_path, "r") as f:
            config_bounds = json.load(f)
        time_bounds_list = config_bounds[args.date]
        time_bounds_list = [tuple(bounds) for bounds in time_bounds_list]
        time_bounds_list = [dataset.sel(time=slice(*time_bounds)) for time_bounds in time_bounds_list]
        dataset = xr.concat(time_bounds_list, dim="time")

    dataset = dataset.chunk({"time": "auto", "height": -1, "ncells": -1}).unify_chunks()
    dataset = dataset.to_dask_dataframe(dim_order=["time", "ncells", "height"])
    dataset = dataset[[f'{variable}' for variable in variables]]

    threshold = params["threshold"]
    # Special case: Adjusted threshold
    if args.process_rate.endswith("_thr"):
        threshold = threshold * (
            np.float32(data_X["time"].diff("time").mean().values / np.timedelta64(1, "s"))
            / 20.0
        )

    if args.model_task == "regression":
        if args.process_rate in [
            "d_qnc_sc", "d_qnr_sc_neg", "d_qi_dep_neg", "d_qs_dep_neg", "d_qg_dep_neg", "d_qh_dep_neg"
        ]:
            dataset = dataset[dataset[args.current_process_rate] < -threshold]
        else:
            dataset = dataset[dataset[args.current_process_rate] > threshold]

    if args.timestep != "30min" and args.timestep != "60min":
        dataset = dataset.sample(frac=args.sample_fraction, random_state=args.seed)
    print(f"Dataset size: {len(dataset)}")

    data_dict = {}
    qx = [var for var in ["qc", "qr", "qi", "qs", "qg", "qh"] if var in variables]
    qx_prev = [
        var
        for var in ["qc_prev", "qr_prev", "qi_prev", "qs_prev", "qg_prev", "qh_prev"]
        if var in variables
    ]

    if args.timestep != "30min" and args.timestep != "60min":
        dataset = dataset.repartition(npartitions=dataset.npartitions//10)
    num_partitions = dataset.npartitions  # sometimes the repartioning is not exact

    for partition_index in range(num_partitions):
        subset = dataset.partitions[partition_index:partition_index + 1]
        subset = subset.compute()
        subset = subset[
            (np.sum(np.abs(subset[[f"{var}" for var in qx]]), axis=1) > 1e-12)
            | (np.sum(np.abs(subset[[f"{var}" for var in qx_prev]]), axis=1) > 1e-12)
        ]
        data_dict[f"{partition_index}"] = subset.to_xarray()
        del subset

    data = xr.concat([data_dict[f"{partition_index}"] for partition_index in range(num_partitions)], dim="index")
    data.to_netcdf(
        f"{args.data_path}/{args.process_rate}_{args.date}_{args.integration_mode}_{args.timestep}.nc",
        engine="netcdf4"
    )

    print(
        f"Saved dataset: {args.data_path}/{args.process_rate}_{args.date}_{args.integration_mode}_{args.timestep}.nc"
    )


if __name__ == "__main__":
    # ----------Initialize dask---------- #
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
