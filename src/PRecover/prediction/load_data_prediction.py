# PEP8
# Standard library imports
from datetime import datetime, timedelta
import json
import os
from os.path import join
from pathlib import Path
import sys
import time
# Related third party imports
import dask
from dask.distributed import Client
from dask_mpi import initialize
from mpi4py import MPI
import numpy as np
import pandas as pd
import xarray as xr
# Local application/library specific imports
from PRecover.utils import get_args, set_seed
comm = MPI.COMM_WORLD
rank = comm.Get_rank()


def _preprocess(x, selected_variables):
    return x[selected_variables]


def main():
    args = get_args()
    set_seed(args.seed)

    config_path = Path(args.config).resolve()
    with open(config_path, "r") as f:
        params = json.load(f)
    params = params[args.process_rate]
    if args.integration_mode == "acc":
        variables = params["input_variables"] + [f"{var}_prev" for var in params["variables_previous_timestep"]]
    else:
        variables = params["input_variables"]

    time_interval = {"1min": 60, "5min": 300, "10min": 600, "30min": 1800, "60min": 3600}[args.timestep]
    if args.domain == "mosaic":
        duration = 12*3600
        list_of_times = [
            (datetime.strptime(args.date + "040000", "%Y%m%d%H%M%S") + timedelta(seconds=t)).strftime("%Y%m%d_%H%M%S")
            for t in range(0, duration, time_interval)
        ]
    else:
        duration = 24*3600
        list_of_times = [
            (datetime.strptime(args.date + "000000", "%Y%m%d%H%M%S") + timedelta(seconds=t)).strftime("%Y%m%d_%H%M%S")
            for t in range(0, duration, time_interval)
        ]

    dom = "DOM02_" if args.domain == "icepop" else "DOM01_"
    if not all(
        [os.path.exists(f"{args.output_path}/{args.process_rate}_{args.integration_mode}_{args.timestep}_{time_step}_to_process.nc") for time_step in list_of_times]
        ) and not all(
            [os.path.exists(f"{args.output_path}/{args.process_rate}_{args.integration_mode}_{args.timestep}_{time_step}_to_save.nc") for time_step in list_of_times]
    ):
        data_X = xr.open_mfdataset(
            join(args.data_path + '/icon_run_' + args.date + '_' + args.integration_mode + '_' + args.timestep + '/' + 'NWP_LAM_' + dom + args.date + '*Z.nc'),
            combine='by_coords',
            preprocess=lambda x: _preprocess(x, selected_variables=params),
            data_vars='minimal',
            coords='minimal',  # see Xarray note: https://docs.xarray.dev/en/stable/user-guide/io.html#reading-multi-file-datasets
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
                f"{args.output_path}/{args.process_rate}_{args.integration_mode}_{args.timestep}_{pd.Timestamp(time_point).strftime('%Y%m%d_%H%M%S')}_to_process.nc") and os.path.exists(
                    f"{args.output_path}/{args.process_rate}_{args.integration_mode}_{args.timestep}_{pd.Timestamp(time_point).strftime('%Y%m%d_%H%M%S')}_to_save.nc"
            ):
                print(f"Data for {pd.Timestamp(time_point).strftime('%Y%m%d_%H%M%S')} already exists.")
            else:
                start = time.time()
                ds = data_X.sel(time=time_point)
                print(f"Selected time: {ds.time.values}")
                filename_output_data = f"{args.output_path}/{args.process_rate}_{args.integration_mode}_{args.timestep}_{pd.Timestamp(time_point).strftime('%Y%m%d_%H%M%S')}"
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
                end = time.time()
                print(f"Processing one timestep took {end - start:.3f} seconds")
        data_X.close()


if __name__ == "__main__":
    # ================================================================================
    # Initialize Dask
    # ================================================================================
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
