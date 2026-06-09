#!/bin/bash

#=====================================================================================
# Before running this script: set the variables and settings marked with INSERT below.
# Alternative options are commented out. In some cases, we included our own settings 
# for reference. Please check if any other settings need to be modified for your case.
# All path must be adjusted for your HPC system. Please do not hesitate to ask in 
# case of problems or questions.
#=====================================================================================

set -e
echo $! 


#=====================================================================================
# Settings
#=====================================================================================
PLOT="results"  # INSERT: the type of plot to create. Options: "domains", "results", "radolan"
DOMAIN="icepop"  # INSERT: set the domain to plot: "icepop" for ICEPOP, "mosaic" for MOSAiC

PROJECTION="plate"  # INSERT (optional): set the map projection for the domain plots ("plate", "lambert")

# INSERT: set the modules required for your system, e.g. for HoreKa system at KIT:
module load jupyter/base/2025-01-14
source ${HOME}/Jupyter_Modules_2025/bin/activate


# INSERT: paths for ICON input data and output workspaces (adjust for your HPC system)
# If you want to use case study data, set the ICON_INPUT_PATH accordingly
# IMPORTANT: The scripts assume that inside the ICON_INPUT_PATH, the data is organized in subdirectories named "icon_run_DATE_INTEGRATION_MODE_TIMESTEP" (e.g. "icon_run_20230623_inst_10min") and "icon_init_DATE" (e.g. "icon_init_20230623"). Please make sure that your data is organized in this way.
if [[ $DOMAIN = "icepop" ]]; then
	ICON_INPUT_PATH="/hkfs/work/workspace/scratch/pz4990-PRecover_case_studies/icepop/icon_run_20180307_acc_10min"
    EXTPAR_PATH="/home/hk-project-aci/pz4990/extpar_dir_icepop/extpar_icon_grid_R19B07_DOM02_tiles.nc"
elif [[ $DOMAIN = "mosaic" ]]; then
    ICON_INPUT_PATH="/hkfs/work/workspace/scratch/pz4990-PRecover_case_studies/mosaic/icon_run_20200903_acc_10min"
    EXTPAR_PATH="/home/hk-project-aci/pz4990/extpar_dir_mosaic/extpar_iconR3B10_DOM01.nc"
else
	if [ "$TIMESTEP" = "1min" ] || [ "$TIMESTEP" = "2min" ]; then
		ICON_INPUT_PATH="${LSDF}/kit/imk-tro/projects/MOD/Gruppe_Hoose/pz4990/icon_output"
	else
		ICON_INPUT_PATH="/hkfs/work/workspace/scratch/pz4990-icon_output"
	fi
fi

OUTPUT_WS="/hkfs/work/workspace/scratch/pz4990-output_microphysical_analysis"
OUTPUT_PATH="${OUTPUT_WS}"
PLOT_PATH="../outputs/plots"
CONFIG="../configs/"

# INSERT: file of radolan data, example for 23.06.2023, 23:50 UTC:
RADOLAN_FILE="/lsdf/kit/imk-tro/projects/MOD/Gruppe_Hoose/pz4990/RADOLAN_data/raa01-sf_10000-2306232350-dwd---bin"

if [ "$PLOT" = "domains" ]; then
    python ../plotting/plot_domains.py \
        --domain $DOMAIN \
        --projection $PROJECTION \
        --extpar_path $EXTPAR_PATH \
        --icon_input_path $ICON_INPUT_PATH \
        --plot_path $PLOT_PATH
elif [ "$PLOT" = "results" ]; then
    python ../plotting/plot_results.py \
        --output_path $OUTPUT_PATH \
        --plot_path $PLOT_PATH \
        --config $CONFIG
elif [ "$PLOT" = "radolan" ]; then
    python ../plotting/plot_radolan.py \
        --radolan_file $RADOLAN_FILE \
        --plot_path $PLOT_PATH
else
    echo "Invalid plot type specified. Please choose 'domains', 'results', or 'radolan'."
    exit 1
fi

exit 0