#!/bin/bash
set -e
echo $! 

#================================================================================
# Settings
#================================================================================
MODEL_TASK="evaluation"
TIMESTEP="10min" # "1min", "2min", "5min", "10min", "30min", "60min"
INTEGRATION_MODE="inst" # "inst"
TRANSFORM="log"
SCALING_METHOD="minmax" # "z", "maxabs"
SAMPLE_SIZE=1e7
PREDICTION_INTERVALS="True"
METHOD="cqr" # "cqr", "scp"
CQR_MODEL="nn"
SEED=42

USE_OLD_MODELS="--use_old_models"  # TODO: remove later

PROCESS_RATES="d_qr_ac" #  d_qr_acc d_qnc_sc d_qnr_sc d_qr_evap d_qsgh_evap d_qc_melt d_qr_melt d_qi_hom d_qi_homhet d_qr_rf d_qi_rf d_qg_rf d_qh_rf d_qc_rime_i d_qc_rime_s d_qc_rime_gh d_qr_rime_i d_qr_rime_s d_qr_rime_gh d_qx_riming d_qi_dep d_qs_dep d_qg_dep d_qh_dep"
DOMAIN="icond2" # "mosaic" "icepop"

# TODO: remove settings everywhere before publishing
EMAIL=miriam.simm@kit.edu
ACCOUNT=hk-project-test-p0027053
CPU_PARTITION=cpuonly
GPU_PARTITION=accelerated
LARGE_PARTITION=large
N_TASKS_PER_NODE=76
CPU_PER_TASK=1
SET_MEM=497500mb
BEGIN=now

USE_LSDF=True # only for HoreKa system at KIT
USE_GPU=True
ASSIGN_ACCOUNT=True

CUDA_VERSION="devel/cuda/12.4" # e.g. cuda/12.4
MODULES="compiler/intel/2025.1_llvm mpi/openmpi/5.0 numlib/mkl/2025.1 jupyter/base/2025-01-14" # e.g. intel/2025.1_llvm openmpi/5.0 numlib/mkl/2025.1 
VENV="${HOME}/Jupyter_Modules_2025/bin/activate" # Path to virtual environment with all required packages

RUNTIME_LOAD_DATA="00:20:00" 
RUNTIME_EVALUATION="00:20:00"

#================================================================================
# Directories
#================================================================================
CONFIG="../configs/config.json"
OUTPUT_WS="/hkfs/work/workspace/scratch/pz4990-output_microphysical_analysis" # Output workspace
if [[ $DOMAIN = "icepop" ]]; then
    DATES="20180307"
	ICON_INPUT_WS="/hkfs/work/workspace/scratch/pz4990-PRecover_case_studies/icepop"
    OUTPUT_PATH="${OUTPUT_WS}/${INTEGRATION_MODE}_${TIMESTEP}_${DOMAIN}" # Directory where the results will be stored
elif [[ $DOMAIN = "mosaic" ]]; then
	DATES="20200903"
    ICON_INPUT_WS="/hkfs/work/workspace/scratch/pz4990-PRecover_case_studies/mosaic"
	OUTPUT_PATH="${OUTPUT_WS}/${INTEGRATION_MODE}_${TIMESTEP}_${DOMAIN}" # Directory where the results will be stored
else
    DATES="20230121 20230223 20230325 20230423 20230522 20230623 20230723"
	if [ "$TIMESTEP" = "1min" ] || [ "$TIMESTEP" = "2min" ]; then
		ICON_INPUT_WS="${LSDF}/kit/imk-tro/projects/MOD/Gruppe_Hoose/pz4990/icon_output"
	else
		ICON_INPUT_WS="/hkfs/work/workspace/scratch/pz4990-icon_output"
	fi
    OUTPUT_PATH="${OUTPUT_WS}/${INTEGRATION_MODE}_${TIMESTEP}" # Directory where the results will be stored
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

DATA_PATH="${OUTPUT_PATH}/datasets/$MODEL_TASK" # Workspace for generated datasets
SLURM_PATH="${OUTPUT_PATH}/slurm_files/${MODEL_TASK}" # Directory for slurm files
TMP_PATH="${OUTPUT_PATH}/tmp/${MODEL_TASK}" # Directory for temporary files
PLOT_PATH="${OUTPUT_PATH}/plots/${MODEL_TASK}" # Directory for plots # TODO: remove if not needed?
RESULTS_PATH="${OUTPUT_PATH}/results/${MODEL_TASK}" # Directory for results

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
cp "${script_name}" $OUTPUT_PATH
cp "${CONFIG}" $OUTPUT_PATH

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
local PROCESS_RATE=$1

#================================================================================
# Data generation
#================================================================================
echo "Running scripts for process rate: $PROCESS_RATE"
declare -a all_jobs_load_data=()
for DATE in $DATES; do
	if [ ! -e "${DATA_PATH}/${PROCESS_RATE}_${DATE}_${INTEGRATION_MODE}_${TIMESTEP}.nc" ]; then
        if [[ ${PROCESS_RATE} = "d_qi_homhet" ]] || [[ ${PROCESS_RATE} = "d_qr_melt" ]] || [[ ${PROCESS_RATE} = "d_qx_riming" ]] || [[ ${PROCESS_RATE} = "d_qc_rime_s" ]] || [[ ${PROCESS_RATE} = "d_qr_rime_s" ]]; then
			PARTITION=$LARGE_PARTITION
		else 
			PARTITION=$CPU_PARTITION
		fi
		script_name="${MODEL_TASK}_${PROCESS_RATE}_${DATE}_load_data.sh"
		script_path="${TMP_PATH}/${script_name}"

		echo "Generating data for ${PROCESS_RATE}, ${DATE}..."
		cat > "$script_path" <<-EOF_data
		#!/bin/bash 
		#SBATCH --job-name="${INTEGRATION_MODE}_${TIMESTEP}_load_data_${PROCESS_RATE}_${DATE}_${MODEL_TASK}"
		#SBATCH --time=${RUNTIME_LOAD_DATA}
		#SBATCH --nodes=1
		#SBATCH --ntasks-per-node=${N_TASKS_PER_NODE}
		#SBATCH --cpus-per-task=${CPU_PER_TASK}
		#SBATCH --begin=${BEGIN}
		${ASSIGN_ACCOUNT}
		#SBATCH --partition=${PARTITION}
		${USE_LSDF}
		#SBATCH --output=${SLURM_PATH}/%x_out.txt
		#SBATCH --mail-type=FAIL
		#SBATCH --mail-user=${EMAIL}

		module load ${CUDA_VERSION} ${MODULES}
		source ${VENV}

		export OMPI_MCA_coll_hcoll_enable=0
		export PYTHONUNBUFFERED=TRUE

		mpirun -np ${N_TASKS_PER_NODE} -report-bindings python -m PRecover.training.load_data_training \
        --seed="${SEED}" \
        --process_rate="${PROCESS_RATE}" \
        --domain="${DOMAIN}" \
        --date="${DATE}" \
        --data_path="${ICON_INPUT_WS}" \
		--output_path="${DATA_PATH}" \
		--config="${CONFIG}" \
		--model_task="classification" \
		--integration_mode="${INTEGRATION_MODE}" \
		--timestep="${TIMESTEP}" \
		--sample_fraction="0.8"

		EOF_data

		chmod +x "$script_path"
		job=$(sbatch --parsable "$script_path")
		all_jobs_load_data+=("$job")
		echo "Submitted batch job $job for date ${DATE}."
	else
		echo "Data for ${PROCESS_RATE}, ${DATE} already exists. Skipping data generation."
	fi
done

wait_for_jobs 60 "${all_jobs_load_data[@]}"
echo "End of data generation loop."
echo " "

#================================================================================
# Evaluation
#================================================================================
declare -a all_jobs_evaluation=()
echo "Using GPU: $USE_GPU" | tee -a "$log_file"
if [ "$USE_GPU" = "True" ]; then
	PARTITION=$GPU_PARTITION
	GPU="#SBATCH --gres=gpu:1"
	MEM="#SBATCH --mem=${SET_MEM}"
else
	PARTITION=$CPU_PARTITION
	GPU=""
	MEM=""
fi
# TODO: check if this is still needed
if [[ ${PROCESS_RATE} = "d_qi_homhet" ]]; then
	PARTITION=$LARGE_PARTITION
fi
script_name="${PROCESS_RATE}_evaluation.sh"
script_path="${TMP_PATH}/${script_name}"

echo "Running models for ${PROCESS_RATE}..."
cat > "$script_path" <<-EOF_evaluation
#!/bin/bash
#SBATCH --job-name="evaluation_${PROCESS_RATE}"
#SBATCH --time=${RUNTIME_EVALUATION}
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
#SBATCH --mail-type="END,FAIL,REQUEUE,COMPLETED"
#SBATCH --mail-user=${EMAIL}

module load ${CUDA_VERSION} ${MODULES}
source ${VENV}

export OMPI_MCA_coll_hcoll_enable=0
export PYTHONUNBUFFERED=TRUE

python -m PRecover.training.combined_evaluation \
--seed="${SEED}" \
--process_rate="${PROCESS_RATE}" \
--domain="${DOMAIN}" \
--data_path="${OUTPUT_PATH}/datasets" \
--output_path="${OUTPUT_PATH}" \
--config="${CONFIG}" \
--model_task="${MODEL_TASK}" \
--integration_mode="${INTEGRATION_MODE}" \
--timestep="${TIMESTEP}" \
--scaling_method="${SCALING_METHOD}" \
--sample_size="${SAMPLE_SIZE}" \
--transform="${TRANSFORM}" \
--prediction_intervals="${PREDICTION_INTERVALS}" \
--method="${METHOD}" \
--cqr_model="${CQR_MODEL}" \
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