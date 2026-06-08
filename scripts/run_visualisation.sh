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

#=====================================================================================
# Settings
#=====================================================================================
PLOT_TYPE="vertical_profiles" # "vertical_profiles", "spatial_distribution"
INTEGRATION_MODE="inst" # "acc"
TIMESTEP="10min" # "1min", "2min", "5min", "10min", "30min", "60min"

PROCESS_RATES="d_qr_ac d_qr_acc d_qr_evap d_qi_homhet d_qr_rf d_qr_melt d_qx_riming d_qi_dep"
DATE="20230623" # "20180307" for ICEPOP, "20200903" for MOSAiC
DOMAIN="icond2" # "mosaic" "icepop"

EMAIL=miriam.simm@kit.edu
NOTIFICATIONS="END,FAIL,REQUEUE,COMPLETED"
ACCOUNT=hk-project-test-p0027053
PARTITION=cpuonly
N_TASKS_PER_NODE=76
CPU_PER_TASK=1
SET_MEM=497500mb
BEGIN=now

USE_LSDF=True # only for HoreKa system at KIT

CUDA_VERSION="devel/cuda/12.4" # e.g. cuda/12.4
MODULES="compiler/intel/2025.1_llvm mpi/openmpi/5.0 numlib/mkl/2025.1 jupyter/base/2025-01-14" # e.g. intel/2025.1_llvm openmpi/5.0 numlib/mkl/2025.1 
VENV="${HOME}/Jupyter_Modules_2025/bin/activate" # Path to virtual environment with all required packages

RUNTIME="01:00:00"

#=====================================================================================
# Directories
#=====================================================================================
OUTPUT_WS="/hkfs/work/workspace/scratch/pz4990-output_microphysical_analysis" # Output workspace
OUTPUT_PATH="/home/hk-project-aci/pz4990/MPR_recovery/outputs"
CONFIG_PATH="/home/hk-project-aci/pz4990/MPR_recovery/configs/config.json"

if [[ $DOMAIN = "icepop" ]]; then
	ICON_INPUT_WS="/hkfs/work/workspace/scratch/pz4990-PRecover_case_studies/icepop"
    PREDICTION_PATH="${OUTPUT_WS}/prediction/${INTEGRATION_MODE}_${TIMESTEP}_${DOMAIN}_${DATE}"
elif [[ $DOMAIN = "mosaic" ]]; then
    ICON_INPUT_WS="/hkfs/work/workspace/scratch/pz4990-PRecover_case_studies/mosaic"
	PREDICTION_PATH="${OUTPUT_WS}/prediction/${INTEGRATION_MODE}_${TIMESTEP}_${DOMAIN}_${DATE}"
else
	if [ "$TIMESTEP" = "1min" ] || [ "$TIMESTEP" = "2min" ]; then
		ICON_INPUT_WS="${LSDF}/kit/imk-tro/projects/MOD/Gruppe_Hoose/pz4990/icon_output"
	else
		ICON_INPUT_WS="/hkfs/work/workspace/scratch/pz4990-icon_output"
	fi
    PREDICTION_PATH="${OUTPUT_WS}/prediction/${INTEGRATION_MODE}_${TIMESTEP}_${DOMAIN}_${DATE}"
fi

if [ "$USE_LSDF" = "True" ]; then # only for HoreKa system at KIT
	USE_LSDF="#SBATCH --constraint=LSDF"
else
	USE_LSDF=""
fi
if [[ "$USE_GPU" != "True" && "$USE_GPU" != "False" ]]; then
	echo "Error: USE_GPU must be set to 'True' or 'False'."
	exit 1
fi
if [ "$ASSIGN_ACCOUNT" = "True" ]; then
	ASSIGN_ACCOUNT="#SBATCH --account=${ACCOUNT}"
else
	ASSIGN_ACCOUNT=""
fi
if [ ! -d "$ICON_INPUT_WS" ]; then
	echo "Error: Workspace $ICON_INPUT_WS not found."
	exit 1
fi
if [ ! -d $PREDICTION_PATH ]; then
	if [ ! -d "$OUTPUT_WS" ]; then
		echo "Error: Output workspace not found."
		exit 1
	else
		mkdir -p $PREDICTION_PATH
	fi
fi

SLURM_PATH="${PREDICTION_PATH}/slurm_files" # Directory for slurm files
TMP_PATH="${PREDICTION_PATH}/tmp" # Directory for temporary files

if [ ! -d $SLURM_PATH ]; then
	mkdir -p $SLURM_PATH
fi
if [ ! -d $TMP_PATH ]; then
	mkdir -p $TMP_PATH
fi

#=====================================================================================
# Functions
#=====================================================================================
script_name=$(basename -- "$0")
cp "${script_name}" "$PREDICTION_PATH"
cp "configs/config.json" "$PREDICTION_PATH"

#=====================================================================================
# Run all tasks
#=====================================================================================
log_file="${SLURM_PATH}/log_${script_name%.*}.txt"

echo "Script started at $(date)" | tee "$log_file"
echo "Script name: $script_name" | tee -a "$log_file"
echo " " | tee -a "$log_file"
echo "Using workspace $ICON_INPUT_WS for ICON input data." | tee -a "$log_file"
echo "Using workspace $OUTPUT_PATH for output." | tee -a "$log_file"
echo " " | tee -a "$log_file"
echo "Settings:" | tee -a "$log_file"
echo "  MODEL_TASK: $MODEL_TASK" | tee -a "$log_file"
echo "  INTEGRATION_MODE: $INTEGRATION_MODE" | tee -a "$log_file"
echo "  TIMESTEP: $TIMESTEP" | tee -a "$log_file"
echo "  PROCESS_RATES: $PROCESS_RATES" | tee -a "$log_file"
echo " " | tee -a "$log_file"

run_scripts() {
local DATE=$1

echo "Creating plot for ${PROCESS_RATES}, ${DATE}..."
cat > "${DATE}_${PLOT_TYPE}_visualisation.sh" << EOF_plot
#!/bin/bash
#SBATCH --job-name="visualisation_${DATE}_${PLOT_TYPE}"
#SBATCH --time=${RUNTIME}
#SBATCH --begin=${BEGIN}
#SBATCH --nodes=1
#SBATCH --mem=239400mb
${ASSIGN_ACCOUNT}
#SBATCH --partition=${PARTITION}
${USE_LSDF}
#SBATCH --output=${SLURM_PATH}/%x_%j_out.txt
#SBATCH --mail-type=${NOTIFICATIONS}
#SBATCH --mail-user=${EMAIL}

module load ${CUDA_VERSION} ${MODULES}
source ${VENV}

export OMPI_MCA_coll_hcoll_enable=0
export PYTHONUNBUFFERED=TRUE

python -m PRecover.visualisation \
--plot_type="${PLOT_TYPE}" \
--data_path="${DATA_PATH}" \
--output_path="${OUTPUT_PATH}" \
--prediction_path="${PREDICTION_PATH}" \
--config="${CONFIG_PATH}" \
--domain="${DOMAIN}" \
--date="${DATE}" \
--integration_mode="${INTEGRATION_MODE}" \
--timestep="${TIMESTEP}"

EOF_plot

chmod +x "${DATE}_${PLOT_TYPE}_visualisation.sh"
job=$(sbatch --parsable "${DATE}_${PLOT_TYPE}_visualisation.sh")
echo "Submitted batch job $job."
rm "${DATE}_${PLOT_TYPE}_visualisation.sh"

}

export -f run_scripts

echo "Starting processing for process rates: $PROCESS_RATES" | tee -a "$log_file"
run_scripts "$DATE" > "$log_file" 2>&1 &
exit