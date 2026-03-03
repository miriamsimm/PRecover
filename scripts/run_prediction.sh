#!/bin/bash
set -e
echo $! 

# TODO: add results_path for results -> needed for prediction plots

#================================================================================
# Settings
#================================================================================
MODEL_TASK="prediction"
INTEGRATION_MODE="inst" # "acc"
TIMESTEP="10min" # "1min", "2min", "5min", "10min", "30min", "60min"
TRANSFORM="log"
# TODO: do  I need the scaling method?
SCALING_METHOD="minmax" # "z", "maxabs"
SEED=42
# PREDICTION_INTERVALS="False"

PROCESS_RATES="d_qr_ac d_qr_acc d_qr_evap d_qi_homhet d_qr_rf d_qr_melt d_qx_riming d_qi_dep"
DATE="20230623" # "20180307" for ICEPOP, "20200903" for MOSAiC
DOMAIN="icond2" # "mosaic" "icepop"

# Option to skip parts of the workflow
SKIP_LOAD_DATA="False" # TODO: add option later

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

RUNTIME_LOAD_DATA="01:00:00"
RUNTIME_PREDICTION="02:00:00"

#================================================================================
# Directories
#================================================================================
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
cp "configs/config.json" "$OUTPUT_PATH" # TODO: decide where to put config file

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
# Preprocessing
#================================================================================
declare -a all_jobs_load_data=()
if [ "$SKIP_LOAD_DATA" != "True" ]; then
	for PROCESS_RATE in $PROCESS_RATES; do
		script_name="${PROCESS_RATE}_${DATE}_load_data.sh"
		script_path="${TMP_DIR}/${script_name}"

		echo "Load data for ${PROCESS_RATE}, ${DATE} ..."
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
		#SBATCH --output=${SLURM_DIR}/%x_out.txt
		#SBATCH --mail-type=${NOTIFICATIONS}
		#SBATCH --mail-user=${EMAIL}

		module load ${CUDA_VERSION} ${MODULES}
		source ${VENV}

		export OMPI_MCA_coll_hcoll_enable=0
		export PYTHONUNBUFFERED=TRUE

		mpirun -np ${N_TASKS_PER_NODE} -report-bindings python -m PRecover.prediction.load_data_prediction \
        --seed="${SEED}" \
        --process_rate="${PROCESS_RATE}" \
        --domain="${DOMAIN}" \
		--date="${DATE}" \
        --data_path="${ICON_INPUT_WS}" \
		--output_path="${DATA_PATH}" \
		--config=configs/config.json \
		--integration_mode="${INTEGRATION_MODE}" \
		--timestep="${TIMESTEP}" \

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

#================================================================================
# Prediction
#================================================================================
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

	python -m PRecover.prediction.predict \
    --seed="${SEED}" \
    --process_rate="${PROCESS_RATE}" \
    --domain="${DOMAIN}" \
    --date="${DATE}" \
    --data_path="${DATA_PATH}" \
	--output_path="${OUTPUT_PATH}" \
    --config=configs/config.json \
	--model_task="${MODEL_TASK}" \
	--integration_mode="${INTEGRATION_MODE}" \
    --timestep="${TIMESTEP}" \
    --sample_size="${SAMPLE_SIZE}" \
    --transform="${TRANSFORM}" \
	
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