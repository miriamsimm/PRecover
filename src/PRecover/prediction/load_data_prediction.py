# ------------------------------------PRecover: load_data_prediction.py----------------------------------- #
# Author: Miriam Simm                                                                                      #
# Email: miriam.simm@kit.edu                                                                               #
# Description: Data preprocessing for inference. Reads ICON state variables, filters grid points where all #
# hydrometeors are zero, and writes _to_process.nc and _to_save.nc per time step.                          #
# -------------------------------------------------------------------------------------------------------- #

import argparse
from datetime import datetime, timedelta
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
import pandas as pd
import xarray as xr
from PRecover.utils import set_seed

comm = MPI.COMM_WORLD
rank = comm.Get_rank()


def preprocess(x, selected_variables):
    """ Select variables, used in xr.open_mfdataset().
    """

    return x[selected_variables]


def main():
    """ Pre-process one date of ICON output for inference.

    For each time step in the requested date:
    - Loads all state variables via Dask/MPI
    - Splits grid points into two subsets based on threshold (Eq. 7)
        - _to_process.nc: grid points will be passed to the ML model.
        - _to_save.nc: grid points will receive a predicted value of 0 and be merged back later.
    - Skips time steps where both files already exist.

    """

    # ---------------Argument parsing--------------- #
    parser = argparse.ArgumentParser()
    # Runscript flags
    parser.add_argument("--timestep", type=str)
    parser.add_argument("--integration_mode", type=str)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--date", type=str)
    parser.add_argument("--domain", type=str)
    parser.add_argument("--process_rate", type=str)
    parser.add_argument("--icon_input_path", type=str)
    parser.add_argument("--data_path", type=str)
    parser.add_argument("--config", type=str)
    # Extra flags
    parser.add_argument("--current_process_rate", type=str)
    parser.add_argument("--process_rate_name", type=str)
    parser.add_argument("--num_outputs", type=int)
    parser.add_argument("--threshold", type=float)
    args = parser.parse_args()
    set_seed(args.seed)

    config_path = Path(args.config).resolve()
    with open(f"{config_path}/config.json", "r") as f:
        params = json.load(f)
    params = params[args.process_rate]
    if args.integration_mode == "acc":
        variables = params["input_variables"] + [
            f"{var}_prev" for var in params["variables_previous_timestep"]
        ]
    else:
        variables = params["input_variables"]

    time_interval = {
        "1min": 60, "5min": 300, "10min": 600, "30min": 1800, "60min": 3600
    }[args.timestep]

    duration = 12 * 3600 if args.domain == "mosaic" else 24 * 3600
    start = datetime.strptime(args.date + ("040000" if args.domain == "mosaic" else "000000"), "%Y%m%d_%H%M%S")
    list_of_times = [
        (
            start + timedelta(seconds=t)
        ).strftime("%Y%m%d_%H%M%S")
        for t in range(0, duration, time_interval)
    ]

    dom = "DOM02_" if args.domain == "icepop" else "DOM01_"
    if not all(
        [
            os.path.exists(
                f"{args.data_path}/{args.process_rate}_{args.integration_mode}_{args.timestep}_{time_step}"
                f"_to_process.nc"
            )
            for time_step in list_of_times
        ]
    ) and not all(
        [
            os.path.exists(
                f"{args.data_path}/{args.process_rate}_{args.integration_mode}_{args.timestep}_{time_step}"
                f"_to_save.nc"
            )
            for time_step in list_of_times
        ]
    ):
        data_X = xr.open_mfdataset(
            (
                f"{args.icon_input_path}/icon_run_{args.date}_{args.integration_mode}_{args.timestep}/"
                f"NWP_LAM_{dom}{args.date}*Z.nc"
            ),
            combine='by_coords',
            preprocess=lambda x: preprocess(
                x, selected_variables=params["input_variables"]
            ),
            data_vars='minimal',
            coords='minimal',
            compat='override',
            chunks='auto',
            parallel=True
        )
        if args.integration_mode == "acc":
            for var_previous_timestep in params["variables_previous_timestep"]:
                data_X[f"{var_previous_timestep}_prev"] = data_X[var_previous_timestep].shift(time=1)
            data_X = data_X.isel(time=slice(1, None))

        for time_point in data_X.time.values:
            if os.path.exists(
                (
                    f"{args.data_path}/{args.process_rate}_{args.integration_mode}_{args.timestep}"
                    f"_{pd.Timestamp(time_point).strftime('%Y%m%d_%H%M%S')}_to_process.nc"
                )
            ) and os.path.exists(
                (
                    f"{args.data_path}/{args.process_rate}_{args.integration_mode}_{args.timestep}"
                    f"_{pd.Timestamp(time_point).strftime('%Y%m%d_%H%M%S')}_to_save.nc"
                )
            ):
                print(
                    f"Data for {pd.Timestamp(time_point).strftime('%Y%m%d_%H%M%S')} already exists."
                )
                continue
            else:
                start = time.time()
                ds = data_X.sel(time=time_point)
                print(f"Selected time: {ds.time.values}")
                filename_output_data = (
                    f"{args.data_path}/{args.process_rate}_{args.integration_mode}_{args.timestep}"
                    f"_{pd.Timestamp(time_point).strftime('%Y%m%d_%H%M%S')}"
                )
                qx = [var for var in ["qc", "qr", "qi", "qs", "qg", "qh"] if var in variables]
                qx_prev = [
                    var for var in ["qc_prev", "qr_prev", "qi_prev", "qs_prev", "qg_prev", "qh_prev"]
                    if var in variables
                ]

                ds = ds.chunk({'ncells': -1}).unify_chunks()
                ds = ds.to_dask_dataframe(dim_order=["height", "ncells"])
                ds = ds[["ncells", "clon", "clat", "height"] + [f'{variable}' for variable in variables]]
                ds = ds.compute()

                condition = (
                    np.sum(np.abs(ds[[f"{var}" for var in qx]]), axis=1) > 1e-12
                ) | (
                    np.sum(np.abs(ds[[f"{var}" for var in qx_prev]]), axis=1) > 1e-12
                )
                ds[condition].to_xarray().to_netcdf(f"{filename_output_data}_to_process.nc")
                ds[~condition].to_xarray().to_netcdf(f"{filename_output_data}_to_save.nc")
                del ds
                print(f"Processing one timestep took {time.time() - start:.3f} seconds")

        data_X.close()


if __name__ == "__main__":
    # ---------------Initialize Dask--------------- #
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
