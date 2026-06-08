#!/bin/bash

#=====================================================================================
# Before running this scipt: set the variables and settings marked with INSERT below.
# Alternative options are commented out. In some cases, we included our own settings 
# for reference. Please check if any other settings need to be modified for your case.
# All path must be adjusted for your HPC system. Please do not hesitate to ask in 
# case of problems or questions.
#=====================================================================================

set -e
echo $! 

module load jupyter/base/2025-01-14
source ${HOME}/Jupyter_Modules_2025/bin/activate

export OMPI_MCA_coll_hcoll_enable=0
export PYTHONUNBUFFERED=TRUE


DATA_PATH="/hkfs/work/workspace/scratch/pz4990-output_microphysical_analysis"
OUTPUT_PATH="/home/hk-project-aci/pz4990/MPR_recovery/outputs/plots"
CONFIG_PATH="/home/hk-project-aci/pz4990/MPR_recovery/configs/config.json"

python ../plotting/plot_results.py \
    --data_path $DATA_PATH \
    --output_path $OUTPUT_PATH \
    --config $CONFIG_PATH

# python ../plotting/plot_domains.py \
#     --data_path $DATA_PATH \
#     --output_path $OUTPUT_PATH \
#     --config $CONFIG_PATH
exit 0


