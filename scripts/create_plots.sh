#!/bin/bash
set -e
echo $! 

module load jupyter/base/2025-01-14
source ${HOME}/Jupyter_Modules_2025/bin/activate

export OMPI_MCA_coll_hcoll_enable=0
export PYTHONUNBUFFERED=TRUE


DATA_PATH="/hkfs/work/workspace/scratch/pz4990-output_microphysical_analysis"
OUTPUT_PATH="/home/hk-project-aci/pz4990/MPR_recovery/outputs/plots"
CONFIG_PATH="/home/hk-project-aci/pz4990/MPR_recovery/configs/config.json"

python ../plotting_todo/plot_results.py \
    --data_path $DATA_PATH \
    --output_path $OUTPUT_PATH \
    --config $CONFIG_PATH

# python ../plotting_todo/plot_domains.py \
#     --data_path $DATA_PATH \
#     --output_path $OUTPUT_PATH \
#     --config $CONFIG_PATH
exit 0


