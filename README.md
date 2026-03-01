# TODO: aktuell nur rauskopiert
# PRecover: Process Rate Recovery with Machine Learning
-> Overview of the project and the code

This repository contains the source code for the recovery of microphysiscal process rates related to the two-moment microphysics scheme from ICON model output. The data (source code, ICON related data, trained models) is also published on Zenodo (code: link, datasets: link).

-> One key figure


-> Authors

> Citation Preprint
> Citation Zenodo
>


**Need to include**
- License
- Readme
- Data (everythin, ICON, etc.)
- Link to Data access
- Zenodo connection
- Getting started
- Project structure (Tree) -> ClimSim Kaggle Competition
- Citation 
- References
- Requirements, troubleshooting, issues readme: RAM, Storage, etc. (describe partitions)
- DOI


```
├── dir_name/          # 
│   ├── sub_dir_name/             # 
│   ├── sub_dir_name/          # 
│   ├── /            # 
│   ├── /         # 
│   ├── /        # 
│   └── /                 # 
│       └── */       # 
│
├── /               # 
│   ├── /              # 
│   └── /               # 
│
├── /            # 
├── /        # 
│
├── .ipynb   # 
└── .ipynb   # 
```

### Data download / Data

The data is available at zenodo.org/... 

## Content

Directory strucutre, Tree

## How to use the code
-> Installation

Explain usage of shell scripts


The code was executed on an HPC system with the following modules:

module load cuda/12.4
module load intel/2025.1_llvm
module load openmpi/5.0
module load mkl/2025.1

The Python environment is defined in requirements.yml.
TensorFlow and PyTorch used HPC-provided CUDA, cuDNN, and compiler stacks.

HPC modules loaded:
```
  module load cuda/12.4
  module load intel/2025.1_llvm
  module load openmpi/5.0
  module load mkl/2025.1
```

Python environment: defined in requirements.yml
TensorFlow and PyTorch GPU builds rely on HPC-provided CUDA 12.4

```
conda env create -f requirements.yml
conda activate myproject
```



## Feedback / Contributing

## Contact



The GitHub Copilot Extension for Visual Studio Code (https://github.com/features/copilot, https://code.visualstudio.com/docs/copilot/overview) was used for code completions for repeated code.


- train.py needs a description of all the steps needed to train a model for a new process rate or dataset (diffrent time step, resolution, etc) from scatch
- predict.py needs a description of all the steps needed to create a prediction for a process rate
- utils.py contains necessary (helper) functions
- config.json contains configuration for classification and regression runs (inputs, output, hyperparameters, miscallaneous information)
- saved_models/ contains all pretrained models -> need description file on what it contains
- default config needs to contain default settings for all the process rates (e.g. default models -> should be the best ones)

Im Readme:
- List of Figures
- License
- Dependencies
- Installationsanleitung
- Data und Data access -> Zenodo
- Link zu Paper/preprint
- Content of Repository description

- externe Documentation (auf Gihub Webpage)


Furthermore, for the \ac{nn} models, we do not test a fixed number of hyperparameter combinations. Instead, we set a minimum of 20 hyperparameter combinations to be tested. Additional hyperparameter combinations are tested as long as less than 20 combinations result in scores $F_1 > 0$ \note{resp.} $R^2 > 0$ and the median validation $F_1$-/$R^2$ score, calculated for all combinations with positive $F_1$-/$R^2$ score, is $\overline{F_1} < 0.5$ \note{resp.} $\overline{R^2} < 0.5$.
Tuning the hyperparameters for the \ac{rf} and gradient boosting models requires significantly less computational resources, therefore we test a fixed number of 50 hyperparameter combinations for the \ac{rf} and 300 hyperparameter combinations for the gradient boosting models.


\appendixtables
\begin{table*}[t]
\centering
\caption{Hyperparameter combinations that were excluded from the possible combintations tested during hyperparameter tuning.}
\label{table:excluded_hyperparameter_combinations}
\begin{tabular}{l l}
\tophline
    {Model architecture} & {Excluded combination} \\
\middlehline
    {Random Forest} & {\texttt{n\_estimators} $\geq 400$, \texttt{max\_depth} $= 100$} \\
%\middlehline
    {Neural Network} & {\texttt{num\_nodes} $\geq 224$, \texttt{batch\_size} $< 128$} \\
    {} &  {\texttt{num\_nodes} $\geq 256$, \texttt{num\_layers} $\geq 4$, \texttt{batch\_size} $= 32$} \\
    {} &  {\texttt{num\_nodes} $= 512$, \texttt{num\_layers} $\geq 3$} \\
    {} &  {\texttt{num\_nodes} $\leq 64$, \texttt{num\_layers} $\leq 2$, \texttt{decay\_factor} $= 10^{-6}$} \\
\bottomhline
\end{tabular}
\end{table*}


/training
    /load_data.py
    - the directories with the icon output must be named "icon_run_DATE_INTEGRATION_MODE_TIMESTEP" and the individual files "NWP_LAM_DOM01_DATETTIME*Z/*_rates.nc", e.g.
    /hyperparameter_tuning.py
    - njobs can be adapted based on architecture (line 137, 587)
    /training.py and training_cqr.py
    - njobs (line 57, 56; 103)
    /combined_evaluation.py
    - njobs (line 40, 93)
    - Execution from run_combined_evaluation.sh
/tables
    /compute_mean_table.py
    - Program to create table with mean values for tables in paper (only with selected process rates) (saved to .txt)
    - Needs model task (cl., reg.), path to results dir (e.g. "/hkfs/work/workspace/scratch/pz4990-output_training/")
    - Optional: scaling (default "minmax"), num_samples (formatted, default "1f0e7"), transform_labels (default: "log")
    - Execution from get_results.sh
    /compute_mean_scores.py
    - Program to compute mean scores for all process rates (results from classification, regression, combined evaluation), prints them directly
    - Needs model task (cl., reg.), path to results dir (e.g. "/hkfs/work/workspace/scratch/pz4990-output_training/")
    - Optional: scaling (default "minmax"), num_samples (formatted, default "1f0e7"), transform_labels (default: "log")
    - Execution with python compute_mean_scores.py
    /get_results_table.py
    - Program to create table with results for all process rates and coverage (paper and Appendix) (saved to .txt)
    - Needs model task (cl., reg., eval.), path to results dir (e.g. "/hkfs/work/workspace/scratch/pz4990-output_training/") and time_step (only if model task is not "evaluation", options: "acc_1min", "acc_10min", "acc_30min", "inst_10min"), 
    - Optional: table_type (option "number"), scaling (default "minmax"), num_samples (formatted, default "1f0e7"), transform_labels (default: "log")
    - Execution from get_results.sh
/figures
    /feature_importances.py
    - Program to compute feature importances for RF models, used for comparison with wind fields (process rates are set accordingly, if other rates are of interest, this needs to be set in the program directly)
    - Needs: path_to_config (in training), results_dir, time_step
    - Execution from plot_all.sh
    /plot_domains.py
    - Program to plot domains for case studies (ICEPOP: acc. precip, MOSAiC: sea ice fraction)
    - Execution from plot_domains.sh
    - Needs: extpar_file, output_dir (only for ICEPOP domain) -> MÜSSEN MIT HOCHGELADEN WERDEN!
    /plot_bars.py
    - Needs: model_task (cl., reg.), results_dir, plot_type (options are "problematic", "wind", "all", "warmrain", "ice", "test", "selected")
    - Optional: scaling (default "minmax"), num_samples (formatted, default "1f0e7"), transform_labels (default: "log")
    - For the paper, only plot_types "selected" and "remaining" are used
    - Execution from plot_all.sh
    /plot_bars_evaluation.py
    - Execution from plot_all.sh
    - Needs: results_dir, plot_type
    - Optional: scaling (default "minmax"), num_samples (formatted, default "1f0e7"), transform_labels (default: "log")
    /plot_bars_comparison.py
    - Slightly unnecessary, could be merged with other plotting program
    - Needs: model_task (cl., rg.), results_dir, time_step, plot_type (options are "compare_wind", "compare_average", "compare_scaling", "compare_threshold")
    - Optional: scaling (default "minmax"), num_samples (formatted, default "1f0e7"), transform_labels (default: "log")
    /plot_time_steps.py
    - Needs: model_task (cl., rg.), results_dir, plot_type ("main" or "appendix")
    - Optional: scaling (default "minmax"), num_samples (formatted, default "1f0e7"), transform_labels (default: "log")
    /plot_histograms_prediction.py
    - Programm to create histograms of output vs. sampled dataset vs. ML prediction
    - Needs: config_path, data_path (path to histogram data), results_dir
    - Optional: integration_mode (default: "acc"), time_step (default: "10min"), scaling (default "minmax"), num_samples (formatted, default "1f0e7"), transform_labels (default: "log")
    /plot_histograms_combined_evaluation.py
    - Needs: config_path, results_dir, integration_mode, time_step
    - Optional: scaling (default "minmax"), num_samples (formatted, default "1f0e7"), transform_labels (default: "log")
/histograms
    /histogram_data.py
    - Needs: icon_data_path, histogram_data_path, time_step, data_variables
