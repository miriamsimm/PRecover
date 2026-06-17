# PRecover: Process Rate Recovery with Machine Learning

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19114989.svg)](https://doi.org/10.5281/zenodo.19114989)

This repository contains the source code of PRecover, a machine learning based method
for the recovery of microphysical process rates in the Seifert and Beheng two-moment microphysics (Seifert and Beheng, 2006) scheme from ICON model output. The corresponding preprint *"PRecover 0.1: Process Rate Recovery with Machine Learning"* is available on arXiv and submitted to *Geoscientific Model Development*.

The exact version of the model used to produce the results used in this paper is archived on Zenodo under DOI <https://doi.org/10.5281/zenodo.19114989>, as are input data and scripts to run the model and produce the plots for all the simulations presented in this paper. The code is also publicly available in the GitHub repository <https://github.com/miriamsimm/MPR_recovery>. The source code of the ICON model is available under the BSD-3C open source license at <https://www.icon-model.org>.

<br />
<p align="center">
  <img src="fig01.png" alt="Recover Flowchart" style="width: 600px; height: auto;">
</p>
<p align="center">
  <em>Overview of PRecover. The ICON schematic is adapted from Prill et al. (2024, Fig. 3.1). </em>
</p>
<br />

## Citation

If you use this repository in your work, please cite:

> Simm, M. et al. (2026). *PRecover 1.0: Process Rate Recovery with Machine Learning* Preprint available at ...

> Simm, M. (2025). *PRecover* [Software]. Zenodo. <https://doi.org/10.5281/zenodo.19114989>

## Authors

Miriam Simm (miriam.simm@kit.edu)

## Project Structure

```
MPR_recovery/
│
├── configs/                   # Configuration files
│   ├── config.json            #   Per-process-rate settings and input variables
│   └── config_bounds.json     #   Time-selection bounds per training date
│
├── ConformalMPR/              # Sub-package: conformal prediction intervals (CQR / SCP)
│   │                          # based on ConformalMPR package (https://github.com/miriamsimm/ConformalMPR)
│   └── src/ConformalMPR/
│       ├── losses.py          #   Quantile loss function
│       ├── models.py          #   Quantile regression model wrappers
│       ├── plots.py           #   Interval diagnostic plots
│       ├── utils.py           #   Calibration utilities (PICP, NMPIW)
│       └── training/
│           └── training.py    #   CQR / SCP training
│
├── ICON_data/                 # ICON input / forcing data
│   ├── extpar/                #   External parameter files
│   ├── forcing_data/          #   Forcing data
│   ├── grids/                 #   Grid files
│   └── RADOLAN_data/          #   Radolan data for domain plot
│
├── ICON_runscripts/           # ICON runscripts
│
├── outputs/                   # Runtime outputs (not tracked in git)
│   ├── data/                  #   Intermediate analysis data
│   └── plots/                 #   Publication figures
│
├── plotting/                  # Plotting scripts for results
│   ├── plot_results.py        #   Bar charts, time-step plots, histograms, feature importances
│   ├── plot_domains.py        #   Domain maps of case studies (ICE-POP, MOSAiC)
│   └── plot_radolan.py        #   RADOLAN plot on ICON-D2 domain
│
├── scripts/                   # SLURM batch submission scripts
│   ├── run_training.sh        #   Script for training (data loading → pre-processing → tuning → training)
│   ├── run_evaluation.sh      #   Script for combined evaluation (including prediction intervals)
│   ├── run_prediction.sh      #   Script to run prediction on new ICON output
│   ├── run_recalculation.sh   #   Script to run recalculation baseline
│   ├── run_visualisation.sh   #   Script to generate vertical-profile and spatial-distribution plots
│   └── create_plots.sh        #   Script to generate publication figures (plot_results.py)
│
├── src/PRecover/              # Main package
│   ├── models.py              #   ML model classes (NN, RF, XGB, BaselineModel)
│   ├── utils.py               #   Shared utilities (pre-processing, evaluation, argument parsing)
│   ├── visualisation.py       #   Vertical profile & spatial distribution plots
│   ├── prediction/
│   │   ├── load_data_prediction.py   # MPI/Dask data pre-processing for inference
│   │   └── prediction.py             # Classification → regression prediction
│   └── training/
│       ├── combined_evaluation.py    # Combined classification-regression evaluation (including prediction intervals)
│       ├── hyperparameter_tuning.py  # Random-search hyperparameter tuning
│       ├── load_data_training.py     # MPI/Dask data pre-processing for training
│       ├── plot_training.py          # Training plots
│       ├── recalculation.py          # Recalculation baseline
│       └── training.py               # Model training
│
├── pyproject.toml
├── README.md
└── LICENSE
```

## Data and directory structure
Rwo workspaces are required, configured with the variables `ICON_INPUT_WS` and `OUTPUT_WS` in the run scripts: one workspace containing the ICON model output and a workspace where the output is written to. The structure of the output workspace is created automatically. The case study data can be located in a separate third workspace or inside the ICON model output workspace.

#### ICON model output workspace
```
<ICON_INPUT_PATH>/                                        # Workspace containing the ICON model output
├── icon_run_<DATE_<INTEGRATION_MODE>_<OUTPUT_TIMESTEP>/  # One directory per simulated day
│   ├── NWP_LAM_DOM01_<DATETIME>Z.nc                      #   ICON state variables (inputs)
│   ├── NWP_LAM_DOM01_<DATETIME>Z_rates.nc                #   ICON micropysical process rates (targets)
│   └── ICONCONST_icongrid_DOM01.nc                       #   Grid information
└── icon_init_<DATE>/                                     # Input data directory for each simulated day
```

#### Output workspace
All output is written to `<OUTPUT_PATH>/<INTEGRATION_MODE>_<OUTPUT_TIMESTEP>/`. Where applicable, each subdirectory is further divided into `classification/`, `regression/` and `recalculation/`.

```
<OUTPUT_PATH>/                              # Workspace for output
└── <INTEGRATION_MODE>_<OUTPUT_TIMESTEP>/   #   Directory for each simulated day
    ├── configs                             #     ML model hyperparameters (one .yml per process rate)
    ├── conformal_prediction                #     Conformal prediction output and results
    ├── datasets                            #     Generated datasets from ICON model output (.nc files)
    ├── hyperparameter_tuning               #     Log files and hyperparameter lists
    ├── plots                               #     Diagnostic plots generated during training
    ├── preprocessed_data                   #     Preprocessed data (.npz files)
    ├── results                             #     Evaluation results (.txt files) and histogram data (.csv files)
    ├── saved_models                        #     Trained model weights and checkpoints
    ├── slurm_files                         #     Slurm output files (.txt files)
    └── tmp                                 #     Temporary runscripts
```

## Installation
If you want to use the code, start with
```sh
$ git clone https://github.com/miriamsimm/MPR_recovery.git
$ cd MPR_recovery
$ pip install -e ./ConformalMPR
$ pip install -e .
```
Alternatively, install directly from GitHub
```sh
$ pip install "git+https://github.com/miriamsimm/MPR_recovery.git#subdirectory=ConformalMPR"
$ pip install git+https://github.com/miriamsimm/MPR_recovery.git
```

## Requirements
- Dask
- dask-mpi
- Cartopy
- cmcrameri
- ConformalMPR (included package, see installation above)
- Joblib
- mpi4py
- Matplotlib
- NumPy
- Pandas
- PyTorch
- PyYAML
- [Quantile-forest](https://github.com/zillow/quantile-forest)
- Scikit-Learn
- wradlib
- [Xarray](https://github.com/pydata/xarray)
- XGBoost


### HPC modules (KIT HoreKa)

The code was developed and run on the HoreKa HPC system at KIT. The PyTorch GPU build relies on the system-provided CUDA stack:

```bash
module load devel/cuda/12.4
module load compiler/intel/2025.1_llvm
module load mpi/openmpi/5.0
module load numlib/mkl/2025.1
module load jupyter/base/2025-01-14
```

## Usage

All main workflows are controlled by the shell scripts in `scripts/`. Each script submits SLURM jobs, waits for them, and chains dependent steps automatically.

**Before running:** open the script and set all required fields at the top of the file, e.g.:

```bash
EMAIL=<your-email>            # SLURM notification email
ACCOUNT=<your-slurm-account>  # SLURM billing account
ICON_INPUT_WS=<path>          # directory containing ICON output
OUTPUT_WS=<path>              # workspaces for all generated outputs
```

### Training pipeline

```bash
cd scripts
bash run_training.sh
```

Steps performed automatically:
1. **Data loading and pre-processing** — extracts and filters ICON data per process rate and date
2. **Hyperparameter tuning** — random search with resubmission on timeout and check for number of tested combinations
3. **Model training** — trains best model from tuning, evaluates on test set

### Evaluation 
Combined classification-regression for evaluation, option to include prediction intervals:

```bash
bash run_evaluation.sh
```

### Prediction on new ICON model output

```bash
bash run_prediction.sh   # set DATE and PROCESS_RATES at top of script
```


## Hardware & Resource Notes

- Training certain process rates (e.g. `d_qx_riming`, `d_qi_homhet`) requires
  ≥ 500 GB RAM on the `large` SLURM partition (HoreKa).
- Neural network training benefits significantly from a GPU; set `USE_GPU=True`
  in the shell scripts.

## References

1. Seifert, A. and Beheng, K. D.

   *A Two-Moment Cloud Microphysics Parameterization for Mixed-Phase Clouds. Part 1: Model Description*

   Meteorology and Atmospheric Physics, 2006

   https://doi.org/10.1007/s00703-005-0112-4

2. Simm, M., Hoose, C. and Beucler, T.

   *Calibrated Conformal Prediction Intervals for Microphysical Process Rates*

   https://github.com/miriamsimm/ConformalMPR (ConformalMPR package)

   https://doi.org/10.48550/arXiv.2603.27699 (arXiv preprint)


## License

This project is licensed under the MIT License. Please see [LICENSE](LICENSE) for further information.