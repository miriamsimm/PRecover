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
MODEL_TASK="evaluation"
TIMESTEP="10min"  # INSERT: set the ICON output time step ("1min", "10min", "30min")
INTEGRATION_MODE="inst"  # INSERT: set whether the models are trained for instantaneous or accumulated process rates
TRANSFORM="log"  # INSERT (optional): set the transformation applied to the process rates (only tested option is "log")
SCALING_METHOD="minmax"  # INSERT (optional): set the scaling method applied to the features ("minmax", "z", "maxabs")
SAMPLE_SIZE=1e7  # INSERT (optional): set the number of samples to use for training dataset
METHOD="cqr"  # INSERT: set the method for uncertainty quantification ("cqr", "scp")
CQR_MODEL="nn"  # INSERT (optional): set the model for conformalized quantile regression (only tested option is "nn")
SEED=42  # INSERT (optional): set the random seed for reproducibility

USE_OLD_MODELS="--use_old_models"  # TODO: remove later

#=====================================================================================
# The names of the process rates correspond to the names used in the manuscript in 
# lowercase with a prefix "d_". For process rates that can take positive and negative
# values (Table B5), we train two models predicting only the positive (negative)
# values. This is indicated by a suffix "_pos" ("_neg").
# Note that the heterogeneous ice nucleation rate (QI\_HET) is named "d_qi_homhet".
#=====================================================================================
PROCESS_RATES="d_qr_ac d_qr_acc d_qnc_sc d_qnr_sc d_qr_evap d_qi_homhet d_qr_rf d_qr_melt d_qx_riming d_qi_dep"

# Settings for HoreKa HPC system at KIT
EMAIL="miriam.simm@kit.edu"  # INSERT: set your email address for job notifications
NOTIFICATIONS="END,FAIL,REQUEUE"  # INSERT (optional): set notifications
ACCOUNT=hk-project-test-p0027053  # INSERT: set the account to which the compute time should be charged
CPU_PARTITION=cpuonly  # INSERT: set the CPU partition
LARGE_PARTITION=large  # INSERT: set the large partition for jobs that require more memory 
N_TASKS_PER_NODE=76  # INSERT: set the number of tasks per node (for HoreKa system with 2x38 cores per node)
CPU_PER_TASK=1  # INSERT: set the number of CPUs per task
BEGIN=now  # INSERT (optional): set when the job should begin

USE_LSDF=True  # specific setting for HoreKa system at KIT, set to False if not using LSDF storage
ASSIGN_ACCOUNT=True  # INSERT: set to True if the account should be assigned for job submission 

# INSERT: set the CUDA version and modules required for your system, e.g. for HoreKa system at KIT:
CUDA_VERSION="devel/cuda/12.4"
MODULES="compiler/intel/2025.1_llvm mpi/openmpi/5.0 numlib/mkl/2025.1 jupyter/base/2025-01-14"
VENV="${HOME}/Jupyter_Modules_2025/bin/activate"

# INSERT: set the job runtimes (adjust based on the expected runtime and available resources)
RUNTIME_EVALUATION="00:20:00"

OUTPUT_WS="/hkfs/work/workspace/scratch/pz4990-output_microphysical_analysis"  # INSERT: Output workspace

#=====================================================================================
# Directories
#=====================================================================================
OUTPUT_PATH="${OUTPUT_WS}/${INTEGRATION_MODE}_${TIMESTEP}" # Directory where the results will be stored

if [ "$USE_LSDF" = "True" ]; then # only for HoreKa system at KIT
	USE_LSDF="#SBATCH --constraint=LSDF"
else
	USE_LSDF=""
fi
if [ "$ASSIGN_ACCOUNT" = "True" ]; then
	ASSIGN_ACCOUNT="#SBATCH --account=${ACCOUNT}"
else
	ASSIGN_ACCOUNT=""
fi
if [ ! -d "$ICON_INPUT_PATH" ]; then
	echo "Error: Workspace $ICON_INPUT_PATH not found."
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

CONFIG="../configs"
CONFIG_PATH="${OUTPUT_PATH}/configs" # Directory for configuration files
DATA_PATH="${OUTPUT_PATH}/datasets/classification" # Workspace for generated datasets
MODEL_PATH="${OUTPUT_PATH}/saved_models/${MODEL_TASK}" # Directory for trained models
PLOT_PATH="${OUTPUT_PATH}/plots/${MODEL_TASK}" # Directory for plots # TODO: remove if not needed?
RESULTS_PATH="${OUTPUT_PATH}/results/${MODEL_TASK}" # Directory for results
SLURM_PATH="${OUTPUT_PATH}/slurm_files/${MODEL_TASK}" # Directory for slurm files
TMP_PATH="${OUTPUT_PATH}/tmp/${MODEL_TASK}" # Directory for temporary files

if [ ! -d $CONFIG_PATH ]; then
	mkdir -p $CONFIG_PATH
fi
if [ ! -d $MODEL_PATH ]; then
	mkdir -p $MODEL_PATH
fi
if [ ! -d $PLOT_PATH ]; then
	mkdir -p $PLOT_PATH
fi
if [ ! -d $RESULTS_PATH ]; then
	mkdir -p $RESULTS_PATH
fi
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
cp "${script_name}" $OUTPUT_PATH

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

#=====================================================================================
# Run all tasks
#=====================================================================================
log_file="${SLURM_PATH}/log_${script_name%.*}.txt"

echo "Running script: $0: Evaluation."
echo "Log file: $log_file"
echo " "
echo "Script started at $(date)" | tee "$log_file"
echo "Script name: $script_name" | tee -a "$log_file"
echo " " | tee -a "$log_file"
echo "Using ICON input path $ICON_INPUT_PATH for ICON input data." | tee -a "$log_file"
echo "Using data path $DATA_PATH for data." | tee -a "$log_file"
echo "Using output path $OUTPUT_PATH for output." | tee -a "$log_file"
echo " " | tee -a "$log_file"
echo "Settings:" | tee -a "$log_file"
echo "  MODEL_TASK: $MODEL_TASK" | tee -a "$log_file"
echo "  INTEGRATION_MODE: $INTEGRATION_MODE" | tee -a "$log_file"
echo "  TIMESTEP: $TIMESTEP" | tee -a "$log_file"
echo "  PROCESS_RATES: $PROCESS_RATES" | tee -a "$log_file"
echo " " | tee -a "$log_file"

run_scripts() {
local PROCESS_RATE=$1

#=====================================================================================
# Evaluation
#=====================================================================================
declare -a all_jobs_evaluation=()
if [[ ${PROCESS_RATE} = "d_qi_homhet" ]]; then
	PARTITION=$LARGE_PARTITION
else
	PARTITION=$CPU_PARTITION
fi

script_name="${PROCESS_RATE}_evaluation.sh"
script_path="${TMP_PATH}/${script_name}"

echo "Running models for ${PROCESS_RATE}..."
cat > "$script_path" <<-EOF_evaluation
#!/bin/bash
#SBATCH --job-name="evaluation_${PROCESS_RATE}"
#SBATCH --time=${RUNTIME_EVALUATION}
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=${N_TASKS_PER_NODE}
#SBATCH --cpus-per-task=${CPU_PER_TASK}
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

python -m PRecover.training.combined_evaluation \
--model_task="${MODEL_TASK}" \
--timestep="${TIMESTEP}" \
--integration_mode="${INTEGRATION_MODE}" \
--transform="${TRANSFORM}" \
--scaling_method="${SCALING_METHOD}" \
--sample_size="${SAMPLE_SIZE}" \
--method="${METHOD}" \
--cqr_model="${CQR_MODEL}" \
--seed="${SEED}" \
--process_rate="${PROCESS_RATE}" \
--config_path=${CONFIG_PATH} \
--data_path="${DATA_PATH}" \
--model_path="${MODEL_PATH}" \
--output_path="${OUTPUT_PATH}" \
--plot_path="${PLOT_PATH}" \
--results_path="${RESULTS_PATH}" \
--config=${CONFIG} \
${USE_OLD_MODELS}

EOF_evaluation

chmod +x "$script_path"
job=$(sbatch --parsable "$script_path")
all_jobs_evaluation+=("$job")
echo "Submitted batch job $job."

wait_for_jobs 60 "${all_jobs_evaluation[@]}"
echo "End of evaluation loop."
echo " "
}

export -f wait_for_jobs
export -f run_scripts

for PROCESS_RATE in $PROCESS_RATES; do (
	echo "Running process rate: $PROCESS_RATE" | tee -a "$log_file"
	local_log_file="${SLURM_PATH}/log_${script_name%.*}_${PROCESS_RATE}.txt"
	run_scripts "$PROCESS_RATE" > "$local_log_file" 2>&1 &
) &
done

wait 
exit