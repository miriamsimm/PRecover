# Calibrated conformal prediction intervals for microphysical process rates

This repository contains the code for the arXiv preprint "Calibrated conformal prediction intervals for microphysical process rates"
submitted to *Climate Informatics 2026* and *Environmental Data Science*.

[comment]: <> (## Citation)
[comment]: <> (If you use this repository in your work, please cite our preprint)
[comment]: <> (```sh)
[comment]: <> (@online{simm2026,)
[comment]: <> (    title = {Calibrated conformal prediction intervals for microphysical process rates},)
[comment]: <> (    author = {Simm, Miriam and Hoose, Corinna and Beucler, Tom},)
[comment]: <> (    eprintclass =  {arXiv},)
[comment]: <> (    url = {https://arxiv.org/},)
[comment]: <> (})
[comment]: <> (```)

## Contact
In case of questions, comments or suggestions, please contact Miriam Simm (miriam.simm@kit.edu)

## Data
The output of the ICON model simulations (https://www.icon-model.org) used for training and evaluation as well as the trained models can be downloaded from **[Zenodo](https://doi.org/10.5281/zenodo.19114006)**.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19114006.svg)](https://doi.org/10.5281/zenodo.19114006)

## Installation
If you want to use the code, start with
```sh
$ git clone https://github.com/miriamsimm/ConformalMPR.git
$ cd conformal_prediction
$ pip install .
```
Alternatively, install directly from GitHub
```sh
$ pip install git+https://github.com/miriamsimm/ConformalMPR.git
```

## Requirements
- Matplotlib
- NumPy
- Pandas
- PyTorch
- [Quantile_forest](https://github.com/zillow/quantile-forest)
- Scikit-Learn
- [Xarray](https://github.com/pydata/xarray)
- XGBoost

## Repository structure
```sh
├── src/
│   └── ConformalMPR/
│       ├── __init__.py
│       ├── experiments.py
│       ├── losses.py
│       ├── models.py
│       ├── plots.py
│       ├── utils.py
│       └── training/
│           ├── __init__.py
│           ├── training_deterministic.py
│           └── training.py
│
├── scripts/
│   ├── run_experiments.sh
│   ├── run_training_deterministic.sh
│   └── run_training.sh
│
├── configs/
│   ├── configs.json
│   └── model_params.yaml
│
├── training_data/
│
├── pyproject.toml
└── README.md
```

## Usage
The code is executed via shell scripts located in ```scripts```. The scripts are designed to be executed on an HPC system. 
1. Configure the script<br>
Adjust the configuration parameters in the **settings** section at the beginning of the script. These include the HPC system settings, paths to the output directories and run-specific parameters.
2. Run the script<br>
Execute the script directly from ```scripts``` like ```./run_training.sh```.
    - ```run_training.sh``` script runs the model training (→ ```training.py```) for the quantile NN, RF and XGB models
    - ```run_training_deterministic.sh``` runs the training (→ ```training_deterministic.py```) for the deterministic NN, RF and XGB models 
    - ```run_experiments.sh``` generates the final results and figures shown in the paper (→ ```experiments.py```).

## License
This project is licensed under the MIT License. Please see [LICENSE](LICENSE) for further information.