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

# TODO: add results_path for results -> needed for prediction plots

#================================================================================
# Settings
#================================================================================
MODEL_TASK="analysis"
INTEGRATION_MODE="inst" # "acc"
TIMESTEP="10min" # "1min", "2min", "5min", "10min", "30min", "60min"
TRANSFORM="log"
SCALING_METHOD="minmax" # "z", "maxabs"
SEED=42
# PREDICTION_INTERVALS="False"

DATE="20230623" # "20180307" for ICEPOP, "20200903" for MOSAiC
DOMAIN="icond2" # "mosaic" "icepop"

EMAIL=miriam.simm@kit.edu
NOTIFICATIONS="END,FAIL,REQUEUE"
ACCOUNT=hk-project-test-p0027053
CPU_PARTITION=cpuonly
GPU_PARTITION=accelerated
LARGE_PARTITION=large
N_TASKS_PER_NODE=76
CPU_PER_TASK=1
SET_MEM=497500mb
BEGIN=now

USE_LSDF=True # only for HoreKa system at KIT
USE_GPU=False
ASSIGN_ACCOUNT=True

CUDA_VERSION="devel/cuda/12.4" # e.g. cuda/12.4
MODULES="compiler/intel/2025.1_llvm mpi/openmpi/5.0 numlib/mkl/2025.1 jupyter/base/2025-01-14" # e.g. intel/2025.1_llvm openmpi/5.0 numlib/mkl/2025.1 
VENV="${HOME}/Jupyter_Modules_2025/bin/activate" # Path to virtual environment with all required packages

RUNTIME="01:00:00"

#================================================================================
# Directories
#================================================================================
CONFIG="../configs/config.json"
OUTPUT_WS="/hkfs/work/workspace/scratch/pz4990-output_microphysical_analysis" # Output workspace
if [[ $DOMAIN = "icepop" ]]; then
	ICON_INPUT_WS="/hkfs/work/workspace/scratch/pz4990-PRecover_case_studies/icepop"
    OUTPUT_PATH="${OUTPUT_WS}/prediction/${INTEGRATION_MODE}_${TIMESTEP}_${DOMAIN}_${DATE}" # Directory where the results will be stored
elif [[ $DOMAIN = "mosaic" ]]; then
    ICON_INPUT_WS="/hkfs/work/workspace/scratch/pz4990-PRecover_case_studies/mosaic"
	OUTPUT_PATH="${OUTPUT_WS}/prediction/${INTEGRATION_MODE}_${TIMESTEP}_${DOMAIN}_${DATE}" # Directory where the results will be stored
else
	if [ "$TIMESTEP" = "1min" ] || [ "$TIMESTEP" = "2min" ]; then
		ICON_INPUT_WS="${LSDF}/kit/imk-tro/projects/MOD/Gruppe_Hoose/pz4990/icon_output"
	else
		ICON_INPUT_WS="/hkfs/work/workspace/scratch/pz4990-icon_output"
	fi
    OUTPUT_PATH="${OUTPUT_WS}/prediction/${INTEGRATION_MODE}_${TIMESTEP}_${DOMAIN}_${DATE}" # Directory where the results will be stored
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
if [ ! -d $OUTPUT_PATH ]; then
	if [ ! -d "$OUTPUT_WS" ]; then
		echo "Error: Output workspace not found."
		exit 1
	else
		mkdir -p $OUTPUT_PATH
	fi
fi

# TODO: check which of these are needed
DATA_PATH="${OUTPUT_PATH}/datasets" # Workspace for generated datasets
SLURM_PATH="${OUTPUT_PATH}/slurm_files" # Directory for slurm files
TMP_PATH="${OUTPUT_PATH}/tmp" # Directory for temporary files
PLOT_PATH="${OUTPUT_PATH}/plots" # Directory for plots
RESULTS_PATH="${OUTPUT_PATH}/results" # Directory for results

if [ ! -d $DATA_PATH ]; then
	mkdir -p $DATA_PATH
fi
if [ ! -d $SLURM_PATH ]; then
	mkdir -p $SLURM_PATH
fi
if [ ! -d $TMP_PATH ]; then
	mkdir -p $TMP_PATH
fi
if [ ! -d $PLOT_PATH ]; then
	mkdir -p $PLOT_PATH
fi
if [ ! -d $RESULTS_PATH ]; then
	mkdir -p $RESULTS_PATH
fi

#================================================================================
# Functions
#================================================================================
script_name=$(basename -- "$0")
cp "${script_name}" "$OUTPUT_PATH"
cp "$CONFIG" "$OUTPUT_PATH"

get_job_status() {
	local job="$1"
	sacct -j "$job" --format=JobIDRaw,State --noheader 2>/dev/null | awk -v job="$job" '$1 == job {print $2}'
}

wait_for_jobs() {
	local sleep_time="${1:-600}"
	local jobs=("${@:2}")
	
	local remaining_jobs=("${jobs[@]}")
	if [[ ${#remaining_jobs[@]} -eq 0 ]]; then
		echo "No jobs to wait for."
		return
	fi

    current_date_time=$(date '+%Y-%m-%d %H:%M:%S')
	while [[ ${#remaining_jobs[@]} -gt 0 ]]; do
		echo "Remaining jobs:" "${remaining_jobs[@]}"
		local updated_jobs=()
		for job in "${remaining_jobs[@]}"; do
			local status
			status=$(get_job_status "$job")
			if [[ -z "$status" ]]; then
				updated_jobs+=("$job")
				continue
			fi
			if [[ ! "$status" =~ ^(COMPLETED|FAILED|CANCELLED|TIMEOUT|NODE_FAIL|OUT_OF_MEMORY|UNKNOWN)(\+.*)?$ ]]; then
				updated_jobs+=("$job")
			else
				echo "   ➔ Job $job finished with status $status" 
				if [[ "$status" =~ ^(FAILED|CANCELLED|TIMEOUT|NODE_FAIL|OUT_OF_MEMORY|UNKNOWN)(\+.*)?$ ]]; then
					echo "Job $job failed with status $status."
					exit 1
				elif [[ "$status" == "COMPLETED" ]]; then
					echo "Job $job completed successfully."
				fi
			fi
		done
		remaining_jobs=("${updated_jobs[@]}")
		if [[ ${#remaining_jobs[@]} -gt 0 ]]; then
			echo "$current_date_time: ${#remaining_jobs[@]} job(s) still pending or running. Checking again in $sleep_time seconds."
			sleep "$sleep_time"
		fi
	done
	echo "$current_date_time: All jobs have finished."
}
#================================================================================
# Run all tasks
#================================================================================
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

#================================================================================
# Analysis
#================================================================================
declare -a all_jobs_analysis=()
if [ "$USE_GPU" = "True" ]; then
	PARTITION=$GPU_PARTITION
	GPU="#SBATCH --gres=gpu:1"
	MEM="#SBATCH --mem=${SET_MEM}"
else
	PARTITION=$CPU_PARTITION
	GPU=""
	MEM=""
fi
script_name="${DATE}_analysis.sh"
script_path="${TMP_PATH}/${script_name}"
echo "Running analysis for ${DATE}..."
cat > "$script_path" <<-EOF_analysis
#!/bin/bash
#SBATCH --job-name="analysis_${DATE}"
#SBATCH --time=${RUNTIME}
#SBATCH --nodes=1
${GPU}
#SBATCH --ntasks-per-node=${N_TASKS_PER_NODE}
#SBATCH --cpus-per-task=${CPU_PER_TASK}
${MEM}
#SBATCH --begin=${BEGIN}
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

python -m PRecover.systematic_analysis.systematic_analysis \
--seed="${SEED}" \
--domain="${DOMAIN}" \
--date="${DATE}" \
--data_path="${ICON_INPUT_WS}" \
--output_path="${OUTPUT_PATH}" \
--config="${CONFIG}" \
--model_task="${MODEL_TASK}" \
--integration_mode="${INTEGRATION_MODE}" \
--timestep="${TIMESTEP}" \
--transform="${TRANSFORM}" \
--scaling_method="${SCALING_METHOD}" \
	
EOF_analysis

chmod +x "$script_path"
job=$(sbatch --parsable "$script_path")
all_jobs_analysis+=("$job")
echo "Submitted batch job $job."

wait_for_jobs 60 "${all_jobs_analysis[@]}"
echo "End of analysis loop."
echo " "
}

export -f wait_for_jobs
export -f run_scripts

run_scripts "$DATE" > "$log_file" 2>&1 &
exit