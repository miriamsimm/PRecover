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
MODEL_TASK="prediction"
TIMESTEP="10min"  # INSERT: set the ICON output time step ("1min", "2min", "5min", "10min", "30min", "60min")
INTEGRATION_MODE="inst"  # INSERT: set whether the models are trained for instantaneous or accumulated process rates
TRANSFORM="log"  # INSERT (optional): set the transformation applied to the process rates (only tested option is "log")
SCALING_METHOD="minmax"  # INSERT (optional): set the scaling method applied to the features ("minmax", "z", "maxabs")
PREDICTION_INTERVALS="False"  # INSERT (optional): set to "True" to enable prediction intervals
SEED=42  # INSERT (optional): set the random seed for reproducibility

#=====================================================================================
# The names of the process rates correspond to the names used in the manuscript in 
# lowercase with a prefix "d_". For process rates that can take positive and negative
# values (Table B5), we train two models predicting only the positive (negative)
# values. This is indicated by a suffix "_pos" ("_neg").
# Note that the heterogeneous ice nucleation rate (QI\_HET) is named "d_qi_homhet".
#=====================================================================================
DATE="20230623"  # INSERT: set the date of the ICON output you want to use for prediction.
# If you want to use case study data: "20180307" for ICEPOP, "20200903" for MOSAiC

PROCESS_RATES="d_qr_ac d_qr_acc d_qnc_sc d_qnr_sc d_qr_evap d_qi_homhet d_qr_rf d_qr_melt d_qx_riming d_qi_dep"
DOMAIN="icond2"  # INSERT: set the domain of the ICON output according to the data you want to use for prediction.
# If you want to use case study data: "icepop" for ICEPOP, "mosaic" for MOSAiC

# Option to skip parts of the workflow
SKIP_LOAD_DATA="True"
# Option to recreate the results
REFRESH_RESULTS="False"

# Settings for HoreKa HPC system at KIT
EMAIL="miriam.simm@kit.edu"  # INSERT: set your email address for job notifications
NOTIFICATIONS="END,FAIL,REQUEUE"  # INSERT (optional): set notifications
ACCOUNT=hk-project-test-p0027053  # INSERT: set the account to which the compute time should be charged
CPU_PARTITION=large  # INSERT: set the CPU partition
GPU_PARTITION=accelerated  # INSERT: set the GPU partition
N_TASKS_PER_NODE=76  # INSERT: set the number of tasks per node (for HoreKa system with 2x38 cores per node)
CPU_PER_TASK=1  # INSERT: set the number of CPUs per task
SET_MEM=497500mb  # INSERT: set the memory per node (for HoreKa system with 512 GB per node, adjust for other systems)
BEGIN=now  # INSERT (optional): set when the job should begin

USE_LSDF=True  # specific setting for HoreKa system at KIT, set to False if not using LSDF storage
USE_GPU=True  # INSERT: set to True if GPU should be used for training (only for NNs)
ASSIGN_ACCOUNT=True  # INSERT: set to True if the account should be assigned for job submission 

# INSERT: set the CUDA version and modules required for your system, e.g. for HoreKa system at KIT:
CUDA_VERSION="devel/cuda/12.4"
MODULES="compiler/intel/2025.1_llvm mpi/openmpi/5.0 numlib/mkl/2025.1 jupyter/base/2025-01-14"
VENV="${HOME}/Jupyter_Modules_2025/bin/activate"

# INSERT: set the job runtimes (adjust based on the expected runtime and available resources)
RUNTIME_LOAD_DATA="12:00:00"
RUNTIME_PREDICTION="04:00:00"

# INSERT: paths for ICON input data and output workspaces (adjust for your HPC system)
# If you want to use case study data, set the ICON_INPUT_PATH accordingly
# IMPORTANT: The scripts assume that inside the ICON_INPUT_PATH, the data is organized in subdirectories named "icon_run_DATE_INTEGRATION_MODE_TIMESTEP" (e.g. "icon_run_20230623_inst_10min") and "icon_init_DATE" (e.g. "icon_init_20230623"). Please make sure that your data is organized in this way.
if [[ $DOMAIN = "icepop" ]]; then
	ICON_INPUT_PATH="/hkfs/work/workspace/scratch/pz4990-PRecover_case_studies/icepop"
elif [[ $DOMAIN = "mosaic" ]]; then
    ICON_INPUT_PATH="/hkfs/work/workspace/scratch/pz4990-PRecover_case_studies/mosaic"
else
	if [ "$TIMESTEP" = "1min" ] || [ "$TIMESTEP" = "2min" ]; then
		ICON_INPUT_PATH="${LSDF}/kit/imk-tro/projects/MOD/Gruppe_Hoose/pz4990/icon_output"
	else
		ICON_INPUT_PATH="/hkfs/work/workspace/scratch/pz4990-icon_output"
	fi
fi

OUTPUT_WS="/hkfs/work/workspace/scratch/pz4990-output_microphysical_analysis"  # INSERT: Output workspace

#=====================================================================================
# Directories
#=====================================================================================
OUTPUT_PATH="${OUTPUT_WS}/prediction/${INTEGRATION_MODE}_${TIMESTEP}_${DOMAIN}_${DATE}" # Directory where the results will be stored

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

TRAINING_PATH="${OUTPUT_WS}/${INTEGRATION_MODE}_${TIMESTEP}" # Directory with training results


CONFIG="../configs"
CONFIG_PATH="${TRAINING_PATH}/configs" # Directory for configuration files
DATA_PATH="${OUTPUT_PATH}/data" # Directory for generated datasets
PLOT_PATH="${OUTPUT_PATH}/plots" # Directory for plots
PREDICTION_PATH="${OUTPUT_PATH}/prediction" # Directory for results
SLURM_PATH="${OUTPUT_PATH}/slurm_files" # Directory for slurm files
TMP_PATH="${OUTPUT_PATH}/tmp" # Directory for temporary files

if [ ! -d $CONFIG_PATH ]; then
	mkdir -p $CONFIG_PATH
fi
if [ ! -d $DATA_PATH ]; then
	mkdir -p $DATA_PATH
fi
if [ ! -d $PLOT_PATH ]; then
	mkdir -p $PLOT_PATH
fi
if [ ! -d $PREDICTION_PATH ]; then
	mkdir -p $PREDICTION_PATH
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
cp "${script_name}" "$OUTPUT_PATH"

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

echo "Running script: $0: Prediction."
echo "Log file: $log_file"
echo " "
echo "Script started at $(date)" | tee "$log_file"
echo "Script name: $script_name" | tee -a "$log_file"
echo " " | tee -a "$log_file"
echo "Using ICON input path $ICON_INPUT_PATH for ICON input data." | tee -a "$log_file"
echo "Using output path $OUTPUT_PATH for output." | tee -a "$log_file"
echo " " | tee -a "$log_file"
echo "Settings:" | tee -a "$log_file"
echo "  MODEL_TASK: $MODEL_TASK" | tee -a "$log_file"
echo "  INTEGRATION_MODE: $INTEGRATION_MODE" | tee -a "$log_file"
echo "  TIMESTEP: $TIMESTEP" | tee -a "$log_file"
echo "  PROCESS_RATES: $PROCESS_RATES" | tee -a "$log_file"
echo " " | tee -a "$log_file"

run_scripts() {
local DATE=$1
echo "Running scripts for date: $DATE"

#=====================================================================================
# Preprocessing
#=====================================================================================
declare -a all_jobs_load_data=()
if [ "$SKIP_LOAD_DATA" != "True" ]; then
	for PROCESS_RATE in $PROCESS_RATES; do
		script_name="${PROCESS_RATE}_${DATE}_load_data.sh"
		script_path="${TMP_PATH}/${script_name}"

		echo "Generating data for ${PROCESS_RATE}, ${DATE} ..."
		cat > "$script_path" <<-EOF_load_data
		#!/bin/bash
		#SBATCH --job-name=load_data_prediction_${PROCESS_RATE}_${DATE}
		#SBATCH --time=${RUNTIME_LOAD_DATA}
		#SBATCH --nodes=1
		#SBATCH --ntasks-per-node=${N_TASKS_PER_NODE}
		#SBATCH --cpus-per-task=${CPU_PER_TASK}
		#SBATCH --begin=${BEGIN}
		${ASSIGN_ACCOUNT}
		#SBATCH --partition=${CPU_PARTITION}
		${USE_LSDF}
		#SBATCH --output=${SLURM_PATH}/%x_out.txt
		#SBATCH --mail-type=${NOTIFICATIONS}
		#SBATCH --mail-user=${EMAIL}

		module load ${CUDA_VERSION} ${MODULES}
		source ${VENV}

		export OMPI_MCA_coll_hcoll_enable=0
		export PYTHONUNBUFFERED=TRUE

		mpirun -np ${N_TASKS_PER_NODE} -report-bindings python -m PRecover.prediction.load_data_prediction \
		--timestep="${TIMESTEP}" \
		--integration_mode="${INTEGRATION_MODE}" \
		--seed="${SEED}" \
		--date="${DATE}" \
        --domain="${DOMAIN}" \
        --process_rate="${PROCESS_RATE}" \
        --icon_input_path="${ICON_INPUT_PATH}" \
		--data_path="${DATA_PATH}" \
		--config="${CONFIG}" \

		EOF_load_data

		chmod +x "$script_path"
		job=$(sbatch --parsable "$script_path")
		all_jobs_load_data+=("$job")
		echo "Submitted batch job $job."
	done
fi

wait_for_jobs 60 "${all_jobs_load_data[@]}"
echo "End of data generation loop."
echo " "

#=====================================================================================
# Prediction
#=====================================================================================
declare -a all_jobs_prediction=()
if [ "$USE_GPU" = "True" ]; then
	PARTITION=$GPU_PARTITION
	GPU="#SBATCH --gres=gpu:1"
	MEM="#SBATCH --mem=${SET_MEM}"
else
	PARTITION=$CPU_PARTITION
	GPU=""
	MEM=""
fi
for PROCESS_RATE in $PROCESS_RATES; do
	script_name="${PROCESS_RATE}_${DATE}_prediction.sh"
	script_path="${TMP_PATH}/${script_name}"

	echo "Running models for ${PROCESS_RATE}, ${DATE}..."
	cat > "$script_path" <<-EOF_prediction
	#!/bin/bash
	#SBATCH --job-name="prediction_${PROCESS_RATE}_${DATE}"
	#SBATCH --time=${RUNTIME_PREDICTION}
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

	python -m PRecover.prediction.prediction \
	--model_task="${MODEL_TASK}" \
    --timestep="${TIMESTEP}" \
	--integration_mode="${INTEGRATION_MODE}" \
    --transform="${TRANSFORM}" \
	--scaling_method="${SCALING_METHOD}" \
    --seed="${SEED}" \
    --date="${DATE}" \
    --domain="${DOMAIN}" \
    --process_rate="${PROCESS_RATE}" \
	--prediction_intervals="${PREDICTION_INTERVALS}" \
	--config_path="${CONFIG_PATH}" \
    --data_path="${DATA_PATH}" \
	--output_path="${OUTPUT_PATH}" \
	--prediction_path="${PREDICTION_PATH}" \
	--training_path="${TRAINING_PATH}" \
    --config="${CONFIG}" \
    --refresh_results="${REFRESH_RESULTS}"

	EOF_prediction

	chmod +x "$script_path"
	job=$(sbatch --parsable "$script_path")
	all_jobs_prediction+=("$job")
	echo "Submitted batch job $job."
done

wait_for_jobs 60 "${all_jobs_prediction[@]}"
echo "End of prediction loop."
echo " "
}

export -f wait_for_jobs
export -f run_scripts

echo "Starting processing for process rates: $PROCESS_RATES" | tee -a "$log_file"
run_scripts "$DATE" > "$log_file" 2>&1 &
exit